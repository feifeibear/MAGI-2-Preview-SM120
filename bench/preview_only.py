"""Three real-checkpoint DiT denoising steps, with synthetic text conditioning."""
from dataclasses import fields
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
import torch.distributed as dist
from inference.pipeline import entry
from preview_mfu import capture


def preview_main():
    from inference.common.magi2_config import load_config
    cfg=load_config('configs/magi2_preview.json')
    entry._init_distributed(cfg)
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model
    from inference.pipeline.preview_data_proxy import CFGConfig, Magi2DataProxy, SamplerInput
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler, Magi2PreviewSampler
    model=load_magi2_model(cfg).eval()
    ev=cfg.evaluation_config
    dev=torch.device('cuda',torch.cuda.current_device())
    profile_capacity = os.getenv("MAGI2_DIAG_ROUNDTRIP") == "1"
    if profile_capacity:
        from inference.common import OffloadMode, OffloadUtils
        OffloadUtils.setup(model, OffloadMode.ROUNDTRIP, dev)
        OffloadUtils.maybe_load(model, OffloadMode.ROUNDTRIP, dev)
    sampler=Magi2PreviewSampler(model,Magi2DataProxy(ev.data_proxy_config),str(dev),torch.bfloat16)
    if os.getenv("MAGI2_CALIBRATE_PROJECTIONS") == "1":
        from attention_calibration import install as install_calibration
        install_calibration(model, "/out")
    with torch.inference_mode():
        g=torch.Generator(device=dev).manual_seed(42)
        latent=torch.randn((1,48,32,32,56),device=dev,generator=g)
        audio=torch.randn((1,250,64),device=dev,generator=g)
        cond=torch.randn((1,2014,5120),device=dev,dtype=torch.bfloat16,generator=g)
        uncond=torch.randn((1,429,5120),device=dev,dtype=torch.bfloat16,generator=g)
        schedulers=[FlowUniPCMultistepScheduler() for _ in range(2)]
        for scheduler in schedulers: scheduler.set_timesteps(3,device=dev,shift=ev.shift)
        cfg_guidance=CFGConfig(**{field.name:getattr(ev,field.name) for field in fields(CFGConfig)})
        inp=SamplerInput(video_t_list=schedulers[0].timesteps,audio_t_list=schedulers[1].timesteps,latent=latent,
                         audio_latent=audio,txt_feat=cond,null_txt_feat=uncond,ref_audio_feat=audio[:,:0],
                         ref_video_feat=None,video_scheduler=schedulers[0],audio_scheduler=schedulers[1],cfg_config=cfg_guidance)
        profile_fourth = os.getenv("MAGI2_PROFILE_FOURTH") == "1"
        if profile_fourth:
            from preview_sections import install
            install(sampler,'/out/sections.json',4)
            unprofiled_forward = sampler.forward
            input_counter = {"calls":0, "last":None}
            def remember_third(data):
                input_counter["calls"]+=1
                if input_counter["calls"]==3:
                    input_counter["last"]=data
                return unprofiled_forward(data)
            sampler.forward=remember_third
        if profile_capacity:
            torch.cuda.synchronize()
            load_peak = torch.cuda.max_memory_allocated(dev)
            before_denoising = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        video,audio=sampler.sample(inp)
        if profile_fourth:
            sampler.forward=unprofiled_forward
            sampler._mfu_skip_forward=True
            unprofiled_forward(input_counter["last"])
            sampler._mfu_skip_forward=False
            del input_counter

        peaks = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)],
                             device=dev, dtype=torch.int64)
        if profile_capacity:
            local_peak, local_reserved = peaks.tolist()
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        if profile_capacity:
            OffloadUtils.maybe_offload(model, OffloadMode.ROUNDTRIP)
            by_rank = [None] * dist.get_world_size()
            dist.all_gather_object(by_rank, dict(rank=dist.get_rank(), loading_peak_bytes=load_peak,
                                   before_denoising_bytes=before_denoising, after_offload_bytes=torch.cuda.memory_allocated(dev),
                                   denoising_peak_bytes=local_peak, denoising_reserved_peak_bytes=local_reserved))
            if dist.get_rank() == 0:
                Path("/out/capacity.json").write_text(json.dumps(by_rank, indent=2))
        if dist.get_rank()==0:
            # Both variants retain sampled final latents only inside this isolated project output.
            sample=torch.cat([video.reshape(-1)[::127],audio.reshape(-1)[::7]]).float().cpu()
            torch.save(sample,'/out/checkpoint-sampled-latents.pt')
            if os.getenv('MAGI2_SAVE_FULL_DIAGNOSTIC')=='1':
                torch.save({'video':video.cpu(),'audio':audio.cpu()},'/out/complete-latents.pt')
            Path('/out/diagnostic.json').write_text(json.dumps({'real_weights':True,'synthetic_embeddings':True,
                'qwen_encoder_executed':False,'refiner_executed':False,'steps':3,
                'peak_pytorch_allocated_bytes':int(peaks[0]),'peak_pytorch_reserved_bytes':int(peaks[1]),'frame_token_grid':[32,32,56],
                'finite_final_sample':bool(sample.isfinite().all()),'latent_rms':float(sample.square().mean().sqrt())}))
            print('PREVIEW_DIAGNOSTIC_COMPLETED',flush=True)
    dist.barrier()
    dist.destroy_process_group()


entry.main=preview_main
capture(Path('/out/preview.jsonl'),[])
