"""Add rank-0 stage timings and whole-request synchronized wall time at the public entry."""
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import sys
import time
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path.cwd()))
from inference.pipeline import entry
from preview_mfu import main

raw_init = entry._init_distributed


def apply_stage_hooks(config):
    raw_init(config)
    from inference.pipeline.pipeline import Magi2Pipeline, Magi2Evaluator
    from inference.pipeline.sampler import Magi2PreviewSampler
    from inference.pipeline.inference_engine import Magi2InferenceEngine
    log = Path('/out/stages.jsonl')
    def record(stage, event, **values):
        if dist.get_rank() == 0:
            with log.open('a') as fp:
                fp.write(json.dumps({'stage':stage, 'event':event, 'utc':datetime.now(timezone.utc).isoformat(), **values})+'\n')
    def install(owner, name, stage, synchronize_ranks=False):
        method=getattr(owner,name)
        @wraps(method)
        def measured(*args,**kwargs):
            if synchronize_ranks:
                dist.barrier()
            if dist.get_rank()==0:
                torch.cuda.synchronize()
                record(stage,'started')
                start=time.perf_counter()
            result=method(*args,**kwargs)
            if synchronize_ranks:
                torch.cuda.synchronize()
                dist.barrier()
            if dist.get_rank()==0:
                torch.cuda.synchronize()
                record(stage,'finished',seconds=time.perf_counter()-start)
            return result
        setattr(owner,name,measured)
    def install_component_method(owner,name,stage):
        # These methods return CPU-side results. Keep GPU synchronization identical across arms.
        from inspect import getattr_static
        descriptor=getattr_static(owner,name)
        method=getattr(owner,name)
        @wraps(method)
        def profile_component(*args,**kwargs):
            if dist.get_rank()!=0:
                return method(*args,**kwargs)
            start=time.perf_counter()
            result=method(*args,**kwargs)
            record(stage,'finished',seconds=time.perf_counter()-start)
            return result
        setattr(owner,name,staticmethod(profile_component) if isinstance(descriptor,staticmethod) else profile_component)
    install_component_method(Magi2InferenceEngine,'decode_video','decode_video_host_rank0')
    install_component_method(Magi2InferenceEngine,'decode_audio','decode_audio_host_rank0')
    install_component_method(Magi2Evaluator,'_save_video','encode_video_host_rank0')
    install_component_method(Magi2Evaluator,'_mux_audio','mux_audio_host_rank0')
    install(Magi2Pipeline,'run_offline','request_after_model_initialization',True)
    install(Magi2PreviewSampler,'sample','preview_sampler_rank0')
    install(Magi2InferenceEngine,'evaluate_magi2_refiner_with_latent','refiner_stage_rank0')
    install(Magi2InferenceEngine,'post_process','vae_decode_rank0')
    install(Magi2InferenceEngine,'_forward_magi2_refiner','refiner_forward_rank0')


entry._init_distributed = apply_stage_hooks
main()
