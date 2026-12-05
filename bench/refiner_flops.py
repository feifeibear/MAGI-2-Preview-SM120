"""Forward matrix count for the published 1080p block-grid BF16 refiner, batch one."""
import argparse
import json
from math import prod


def local_pairs_one_axis(size, block, radius):
    sizes=[min(block,size-start) for start in range(0,size,block)]
    return sum(n*sum(sizes[max(0,i-radius):i+radius+1]) for i,n in enumerate(sizes))


def forward_flops(t,h,w,audio,text):
    sizes=(t,h,w)
    blocks=(8,4,4)
    radius=2
    if any(x<=0 for x in sizes) or min(audio,text)<0: raise ValueError('Invalid shape')
    video=prod(sizes)
    tail=audio+text
    tokens=video+tail
    video_pairs=prod(local_pairs_one_axis(s,b,radius) for s,b in zip(sizes,blocks))
    pairs=video_pairs+2*video*tail+tail*tail
    d,q_heads,kv_heads,head_dim,layers,mid=4096,32,8,128,30,10920
    flops={
        'attn_qkv_out_gate_bf16':layers*2*tokens*d*((q_heads+2*kv_heads)*head_dim+q_heads*head_dim+q_heads),
        'attn_qk_av_bf16':layers*4*q_heads*head_dim*pairs,
        'dense_swiglu_bf16':layers*6*tokens*d*mid,
        'adapters_fp32_operands':2*d*(5120*text+2*(48*video+64*audio)),
    }
    return {'tokens':tokens,'video':video,'audio':audio,'text':text,'pairs':pairs,'flops_by_term':flops,'useful_matrix_flops':sum(flops.values())}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text',type=int,nargs=2,required=True,metavar=('POS','NEG'))
    p.add_argument('--audio',type=int,default=250)
    p.add_argument('--grid',type=int,nargs=3,default=(63,68,120))
    p.add_argument('--steps',type=int,default=5)
    a=p.parse_args()
    passes=[forward_flops(*a.grid,a.audio,n) for n in a.text]
    print(json.dumps({'branches':passes,'steps':a.steps,
                      'refiner_useful_matrix_flops':sum(x['useful_matrix_flops'] for x in passes)*a.steps},indent=2))
