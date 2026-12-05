"""Time both single-GPU decoders on the same 63-frame post-refiner-sized latent."""
import os
import time
import json
from pathlib import Path

import torch
from inference.model.turbo_vaed import get_turbo_vaed
from vae_layout_bench import compare


@torch.inference_mode()
def main():
    root = Path(os.environ['MAGI2_CKPT_ROOT'])/'turbo_vae'
    cfg = root/'TurboV3-Wan22-TinyShallow_7_7.json'
    model = get_turbo_vaed(cfg,root/'checkpoint.ckpt','cuda',torch.bfloat16)
    torch.manual_seed(42)
    z = torch.randn((1,48,63,68,120),device='cuda',dtype=torch.bfloat16)
    for flag in ('native','chunked'):
        os.environ['MAGI2_SM120_VAE']=flag
        torch.cuda.synchronize()
        start=time.perf_counter()
        y=model.decode(z)
        torch.cuda.synchronize()
        print('VAE_ROW',json.dumps({'mode':flag,'seconds':time.perf_counter()-start,'output_shape':list(y.shape)}),flush=True)
        if flag=='native':
            reference=y
    print('VAE_COMPARE',json.dumps(compare(reference,y)),flush=True)


if __name__=='__main__':
    main()
