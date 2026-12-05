"""Compare single-GPU TurboVAE convolution layouts on the official decoder window."""
import json
import os
import argparse
import time
from pathlib import Path

import torch
from inference.model.turbo_vaed import get_turbo_vaed


def measure(model, z, mode, timed, first_window):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = model.decoder(z, is_first_chunk=first_window)
    end.record()
    end.synchronize()
    seconds = start.elapsed_time(end) / 1000
    print('VAE_ROW', json.dumps({'mode': mode, 'timed': timed, 'seconds': seconds, 'output_shape': list(result.shape)}), flush=True)
    return result


def compare(x, y):
    sums = torch.zeros(4, device=x.device, dtype=torch.float64)
    for i in range(x.shape[2]):
        a, b = x[:, :, i].float(), y[:, :, i].float()
        d = a-b
        sums[0] += a.square().sum(dtype=torch.float64)
        sums[1] += d.square().sum(dtype=torch.float64)
        sums[2] += d.abs().sum(dtype=torch.float64)
        sums[3] = torch.maximum(sums[3], d.abs().amax())
    energy, error, absolute, maxerr = sums.tolist()
    return {'relative_l2': (error/energy)**0.5, 'mae': absolute/x.numel(), 'max_abs': maxerr, 'elements': x.numel()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window', choices=('first','middle'), default='first')
    args = parser.parse_args()
    first_window = args.window == 'first'
    root = Path(os.environ['MAGI2_CKPT_ROOT']) / 'turbo_vae'
    config = root / 'TurboV3-Wan22-TinyShallow_7_7.json'
    model = get_turbo_vaed(config, root/'checkpoint.ckpt', 'cuda', torch.bfloat16)
    torch.manual_seed(42)
    frames = model.first_chunk_size + 1 if first_window else model.step_size + 2
    z = torch.randn((1, 48, frames, 68, 120), dtype=torch.bfloat16, device='cuda')
    z = (z / model.scale[1].view(1,-1,1,1,1) + model.scale[0].view(1,-1,1,1,1)).to(z.dtype)
    print('VAE_CONFIG', json.dumps({'window': list(z.shape), 'first': model.first_chunk_size, 'step': model.step_size, 'torch': torch.__version__, 'cudnn': torch.backends.cudnn.version()}), flush=True)
    for mode in ('upstream', 'channels_last'):
        if mode == 'channels_last':
            torch.nn.utils.convert_conv3d_weight_memory_format(model.decoder, torch.channels_last_3d)
            torch.nn.utils.convert_conv2d_weight_memory_format(model.decoder, torch.channels_last)
            z = z.contiguous(memory_format=torch.channels_last_3d)
        for i in range(3):
            y = measure(model, z, mode, i>0, first_window)
            if i < 2:
                del y
        if mode == 'upstream':
            reference = y
        else:
            print('VAE_COMPARE', json.dumps(compare(reference,y)), flush=True)


if __name__ == '__main__':
    main()
