"""Write one row of frame-aligned thumbnails per input video, in argument order."""
import argparse
import subprocess
from pathlib import Path


def sheet(inputs, output):
    cmd=["ffmpeg","-y","-v","error","-nostdin"]
    filters=[]
    for n,path in enumerate(inputs):
        cmd += ["-i",str(path)]
        times="0 62 124 186 248".split()
        select="+".join(f"eq(n\\,{frame})" for frame in times)
        filters.append(f"[{n}:v]select='{select}',scale=320:-2,tile=5x1:padding=3:color=white[row{n}]")
    filters.append("".join(f"[row{n}]" for n in range(len(inputs)))+f"vstack=inputs={len(inputs)}[all]")
    subprocess.run(cmd+["-filter_complex",";".join(filters),"-map","[all]","-frames:v","1","-q:v","3",str(output)],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("videos",nargs="+",type=Path)
    args=parser.parse_args()
    sheet(args.videos,args.output)
