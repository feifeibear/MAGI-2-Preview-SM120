"""Evaluate the tiled decoder on an actual saved MAGI-2 post-refiner latent."""
from pathlib import Path
import os
import subprocess
import time
import json

import numpy as np
import torch

from inference.model.turbo_vaed import get_turbo_vaed
from inference.pipeline.pipeline import Magi2Evaluator


@torch.inference_mode()
def run():
    ckpt=Path(os.environ['MAGI2_CKPT_ROOT'])/'turbo_vae'
    model=get_turbo_vaed(ckpt/'TurboV3-Wan22-TinyShallow_7_7.json',ckpt/'checkpoint.ckpt','cuda',torch.bfloat16)
    latent=torch.load('/data/decoder-input-bf16.pt',weights_only=True,map_location='cuda')
    assert latent.dtype == torch.bfloat16 and tuple(latent.shape)==(1,48,63,68,120)
    torch.cuda.synchronize()
    start=time.perf_counter()
    decoded=model.decode(latent)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    assert decoded.shape==(1,3,249,1088,1920)
    assert all(part.isfinite().all().item() for part in decoded.split(8,dim=2))
    rgb=decoded.float().mul(0.5).add(0.5).clamp(0,1)
    video=rgb.cpu().permute(0,2,3,4,1).mul(255).numpy().astype(np.uint8)[0]
    prefix='/out/tiled'
    Magi2Evaluator._save_video(video,prefix,10,25.)
    subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',prefix+'.mp4','-i','/data/reference.mp4','-map','0:v:0','-map','1:a:0','-c','copy','/out/tiled-av.mp4'],check=True)
    print('REPLAY',json.dumps({'decoder_seconds':elapsed, 'finite':True,'frames':249,'seed':42,'input_dtype':'bfloat16','preserved_original_audio_stream':True}),flush=True)


if __name__=='__main__':
    run()
