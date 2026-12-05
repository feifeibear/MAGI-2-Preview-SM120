"""Stream immutable, rank-local routed FP8 expert banks through two device slots."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock, local

import torch
from torch import nn

WEIGHTS = ("W_gate", "W_up", "W_down")
SCALES = tuple(f"{name}_scale" for name in WEIGHTS)


class ExpertPrefetch:
    def __init__(self, banks):
        self.banks = banks
        self.guard = Lock()
        self.calls = local()

    def start(self, _block, args):
        stack = getattr(self.calls, "stack", None)
        if stack is None:
            stack = self.calls.stack = []
        stack.append(self.guard.acquire(blocking=False))
        if not stack[-1]:
            raise RuntimeError("A routed expert prefetch forward is already active on this model")
        self.slots = []
        self.pending = {}
        self.pool = None
        try:
            self.device = args[0].device
            if self.device.type != "cuda":
                raise ValueError("The expert prefetch mode requires CUDA activations")
            self.copy_stream = torch.cuda.Stream(device=self.device)
            # One CPU bank is retained per layer. Only these two GPU slots can be live.
            self.slots = [
                tuple(torch.empty_like(t, device=self.device) for t in self.banks[0]) for _ in range(2)
            ]
            self.last_use = [None, None]
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            for slot in self.slots:
                for value in slot:
                    value.record_stream(self.copy_stream)
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-expert-h2d")
            self.enqueue(0)
        except BaseException:
            self._reset()
            stack[-1] = False
            raise

    def _copy(self, index, free):
        with torch.inference_mode(), torch.cuda.device(self.device), torch.cuda.stream(self.copy_stream):
            if free is not None:
                self.copy_stream.wait_event(free)
            # Pageable host storage bounds application-owned pinned RAM at zero.
            # The worker lets host-side driver staging overlap the model's submissions.
            for dest, source in zip(self.slots[index % 2], self.banks[index]):
                dest.copy_(source, non_blocking=True)
            return self.copy_stream.record_event()

    def enqueue(self, index):
        if index < len(self.banks) and index not in self.pending:
            self.pending[index] = self.pool.submit(self._copy, index, self.last_use[index % 2])

    def weights(self, index):
        # May be called more than once by token-chunked EP.
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(self.pending[index].result())
        for t in self.slots[index % 2]:
            t.record_stream(stream)
        return self.slots[index % 2]

    def release(self, index):
        self.last_use[index % 2] = torch.cuda.current_stream(self.device).record_event()
        self.pending.pop(index, None)

    def finish(self, _block, _args, _result):
        stack = getattr(self.calls, "stack", None)
        if stack and stack.pop():
            self._reset()

    def _reset(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        # Copy and consumer streams were recorded on each slot. PyTorch can safely
        # recycle the allocations even if the final CUDA kernels are still in flight.
        self.slots = []
        self.pending = {}
        self.guard.release()


@torch.no_grad()
def trim_padding(model):
    for layer in model.block.layers:
        moe = getattr(layer.mlp, "moe_mlp", None)
        if moe is None or moe.has_real_moe_heads:
            continue
        for name in WEIGHTS:
            original = getattr(moe, name)
            zero = torch.zeros(1, dtype=original.dtype, device="cpu")
            setattr(moe, name, nn.Parameter(zero.expand(original.shape), requires_grad=False))
        moe._host_expert_names = WEIGHTS


@torch.no_grad()
def prepare(model, device):
    from inference.flash_mh_moe.triton.mh_moe_fwd import pack_expert_weights

    banks, layers = [], []
    for layer in model.block.layers:
        moe = getattr(layer.mlp, "moe_mlp", None)
        if moe is None or not moe.has_real_moe_heads:
            continue
        # Safetensors has already selected the local EP/TP shard on CPU. Quantize
        # one matrix at a time using the resident path's exact CUDA quantizer.
        for name in WEIGHTS:
            original = getattr(moe, name)
            weights, scales = pack_expert_weights([original.detach().to(device)])
            setattr(moe, name, nn.Parameter(weights[0].cpu(), requires_grad=False))
            moe.register_buffer(f"{name}_scale", scales[0].cpu(), persistent=False)
            del weights, scales
        moe._host_expert_names = WEIGHTS + SCALES
        banks.append(tuple(getattr(moe, name).detach() for name in moe._host_expert_names))
        layers.append((layer, moe))
    if not banks:
        return
    manager = ExpertPrefetch(banks)
    model.block.register_forward_pre_hook(manager.start, prepend=True)
    model.block.register_forward_hook(manager.finish, always_call=True)
    for index, (layer, moe) in enumerate(layers):
        moe._prefetch_experts = (manager, index)
        layer.register_forward_pre_hook(lambda _layer, _args, i=index: manager.enqueue(i + 1))
        layer.register_forward_hook(lambda _layer, _args, _out, i=index: manager.release(i))
