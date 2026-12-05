"""Compare two MAGI-2 outputs locally by decoding their video and audio streams."""
import argparse
import json
import math
import re
import subprocess
from pathlib import Path


def probe(path):
    proc = subprocess.run(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,r_frame_rate,nb_frames,sample_rate,channels,duration","-of","json",str(path)],capture_output=True,check=True)
    return json.loads(proc.stdout)["streams"]


def compare(base, variant):
    from array import array
    import sys
    a, b = probe(base), probe(variant)
    va = next(r for r in a if r["codec_type"]=="video")
    vb = next(r for r in b if r["codec_type"]=="video")
    if any(va.get(k)!=vb.get(k) for k in ("width","height","nb_frames","r_frame_rate")):
        raise ValueError("Decoded video stream geometry, frame count or rate differs")
    input_args = ["ffmpeg","-hide_banner","-nostdin","-i",str(base),"-i",str(variant)]
    stats={}
    for filt,expr in [("ssim",r" All:([0-9.]+)"),("psnr",r" average:([0-9.]+|inf)")]:
        p=subprocess.run(input_args+["-lavfi",f"[0:v][1:v]{filt}","-an","-f","null","-"],capture_output=True,text=True,check=True)
        metric=re.findall(expr,p.stderr)
        if not metric:raise ValueError("Missing decoded video metric")
        stats[filt] = float(metric[-1]) if metric[-1]!="inf" else "inf"
    def sound(path):
        cmd=["ffmpeg","-nostdin","-v","error","-i",str(path),"-map","0:a:0","-f","f32le","-c:a","pcm_f32le","-"]
        samples = array("f")
        samples.frombytes(subprocess.check_output(cmd))
        if sys.byteorder != "little":
            samples.byteswap()
        return samples
    aa,ab = (next(r for r in streams if r["codec_type"]=="audio") for streams in (a,b))
    if (aa["channels"],aa["sample_rate"]) != (ab["channels"],ab["sample_rate"]):
        raise ValueError("Audio stream sample geometry differs")
    xa,xb=sound(base),sound(variant)
    if len(xa)!=len(xb):raise ValueError("Audio decoded sample count differs")
    energy_a = math.fsum(s*s for s in xa)
    energy_b = math.fsum(s*s for s in xb)
    error = math.fsum((a-b)**2 for a,b in zip(xa,xb))
    dot = math.fsum(a*b for a,b in zip(xa,xb))
    return {"video":va, "audio":aa, "video_metrics":stats,"pcm_relative_l2":math.sqrt(error/energy_a) if energy_a else None,
        "pcm_cosine":dot/math.sqrt(energy_a*energy_b) if energy_a and energy_b else None,
        "audio_frames":len(xa)//int(aa["channels"])}
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline",type=Path)
    ap.add_argument("optimized",type=Path)
    args=ap.parse_args()
    print(json.dumps(compare(args.baseline,args.optimized),ensure_ascii=False))
