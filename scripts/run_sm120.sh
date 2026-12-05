#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_sm120.sh {baseline|latency|mfu|usp-ep4-bf16|balanced|mixed4} [--prompt TEXT | --prompt-file FILE] [--output DIR]

Run one offline T2V request on eight local SM120 GPUs. The default prompt is
assets/sample_000.txt. The result is output/<preset>/sample_000.mp4 under the
repository. Custom paths are relative to the directory where you run the command.
Set MAGI2_CKPT_ROOT for weights outside the repository's ckpt directory.
MASTER_PORT overrides the local rendezvous port (29654).

Optional overrides (all apply to preview unless specified):
  --moe                 compat | bf16 | fp8 | nvfp4
  --attn-proj           bf16 | int8-row | int8-group128 | int8-smooth (requires calibration)
  --attention           fa2 | sage-int8-fp8 | int8-qk-pv | int8-qk-pv-smooth
  --ulysses             1 | 2 | 4 | 8  (ring size = 8 / Ulysses size)
  --ring-layout         ring | cfg
  --ep                  active | replica4 | ep4-tp2
  --ep-chunks           1 | 2 | 4
  --expert-offload      resident | trim-padding | prefetch (FP8 routed experts)
  --shared-overlap      0 | 1
  --fixed-combine       0 | 1  (NVFP4 always uses fixed order)
  --fused-qkv-exchange  0 | 1  (applies to FP8 wire format)
  --text-encoder        cpu | roundtrip
  --stage-weights       0 | 1  (group GPU Qwen reads before loading the preview)
  --refiner-schedule    original | longest-first
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    baseline|latency|mfu|usp-ep4-bf16|mfu-parallel|balanced|mixed4) preset=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
caller_path() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}

prompt_option=--prompt-file
prompt_value="$repo_dir/assets/sample_000.txt"
prompt_supplied=false
if [[ "$preset" == mfu-parallel ]]; then preset=usp-ep4-bf16; fi
output_dir="$repo_dir/output/$preset"
overrides=()
while (($#)); do
    case "$1" in
        --prompt|--prompt-file)
            if [[ "$prompt_supplied" == true || -z "${2:-}" ]]; then
                usage >&2; exit 2
            fi
            prompt_supplied=true
            prompt_option=$1
            prompt_value=$2
            if [[ "$1" == --prompt-file ]]; then prompt_value=$(caller_path "$2"); fi
            ;;
        --moe|--attn-proj|--attention|--ulysses|--ring-layout|--ep|--ep-chunks|--expert-offload|--shared-overlap|--fixed-combine|--fused-qkv-exchange|--text-encoder|--stage-weights|--refiner-schedule)
            case "$1=${2:-}" in
                --moe=compat|--moe=bf16|--moe=fp8|--moe=nvfp4) var=MAGI2_SM120_MOE ;;
                --attn-proj=bf16|--attn-proj=int8-row|--attn-proj=int8-group128|--attn-proj=int8-smooth) var=MAGI2_SM120_ATTN_PROJ ;;
                --attention=fa2|--attention=sage-int8-fp8|--attention=int8-qk-pv|--attention=int8-qk-pv-smooth) var=MAGI2_SM120_PREVIEW_ATTN ;;
                --ulysses=[1248]) var=MAGI2_SM120_ULYSSES ;;
                --ring-layout=ring|--ring-layout=cfg) var=MAGI2_SM120_RING_LAYOUT ;;
                --ep=active|--ep=replica4|--ep=ep4-tp2) var=MAGI2_SM120_EP ;;
                --expert-offload=resident|--expert-offload=trim-padding|--expert-offload=prefetch) var=MAGI2_SM120_EXPERT_OFFLOAD ;;
                --ep-chunks=[124]) var=MAGI2_SM120_EP_CHUNKS ;;
                --fixed-combine=[01]) var=MAGI2_SM120_FIXED_COMBINE ;;
                --shared-overlap=[01]) var=MAGI2_SM120_SHARED_OVERLAP ;;
                --fused-qkv-exchange=[01]) var=MAGI2_SM120_FUSE_QKV_EXCHANGE ;;
                --stage-weights=[01]) var=MAGI2_SM120_STAGE_WEIGHTS ;;
                --text-encoder=cpu|--text-encoder=roundtrip) var=MAGI2_TEXT_ENC_OFFLOAD_MODE ;;
                --refiner-schedule=original|--refiner-schedule=longest-first) var=MAGI2_SM120_REFINER_LONGEST_FIRST ;;
                *) usage >&2; exit 2 ;;
            esac
            value=$2
            if [[ "$var" == MAGI2_SM120_REFINER_LONGEST_FIRST ]]; then
                if [[ "$value" == longest-first ]]; then value=1; else value=0; fi
            fi
            overrides+=("$var=$value")
            ;;
        --output)
            if [[ -z "${2:-}" ]]; then usage >&2; exit 2; fi
            output_dir=$(caller_path "$2")
            ;;
        *) usage >&2; exit 2 ;;
    esac
    shift 2
done
if [[ "$prompt_option" == --prompt-file && ! -r "$prompt_value" ]]; then
    printf 'Cannot read prompt file: %s\n' "$prompt_value" >&2
    exit 2
fi
MAGI2_CKPT_ROOT=$(caller_path "${MAGI2_CKPT_ROOT:-$repo_dir/ckpt}")
export MAGI2_CKPT_ROOT
cd "$repo_dir"

# Reconstruct each measured environment even when launching from a tuning shell.
unset MAGI2_SM120_EXCHANGE MAGI2_SM120_EP MAGI2_SM120_DENSE MAGI2_SM120_POINTWISE
unset MAGI2_SM120_MHC MAGI2_SM120_VAE MAGI2_SM120_FIXED_COMBINE MAGI2_SM120_SHARED_OVERLAP
unset MAGI2_SM120_ATTN_PROJ MAGI2_SM120_ULYSSES MAGI2_SM120_RING_LAYOUT MAGI2_SM120_EP_CHUNKS
unset MAGI2_SM120_EXPERT_OFFLOAD MAGI2_SM120_STAGE_WEIGHTS MAGI2_SM120_FUSE_QKV_EXCHANGE MAGI2_SM120_REFINER_LONGEST_FIRST
unset MAGI2_DETERMINISTIC MAGI_ATTENTION_DETERMINISTIC_MODE SKIP_LOAD_MODEL NEGATIVE_PROMPT
unset MAGI2_MHC_BACKEND MAGI2_ROUTER_BIAS_SOURCE MAGI2_SAVE_LATENT_PATH
unset MAGI2_PREVIEW_OFFLOAD_MODE MAGI2_REFINER_OFFLOAD_MODE MAGI2_VAE_OFFLOAD_MODE
export MAGI2_TEXT_ENC_OFFLOAD_MODE=cpu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_COMPILE_DISABLE=1 MAGI_COMPILE_COMPILE_MODE=NONE
export NCCL_ALGO='^NVLS' OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MAGI2_SM120_REFINER_ATTN=triton-ranges
export MAGI2_SM120_PREVIEW_ATTN=fa2 MAGI2_SM120_MOE=compat

if [[ "$preset" != baseline ]]; then
    export MAGI2_SM120_MOE=fp8 MAGI2_SM120_EXCHANGE=fp8 MAGI2_SM120_EP=active
    export MAGI2_SM120_POINTWISE=1 MAGI2_SM120_VAE=chunked
fi
if [[ "$preset" == latency || "$preset" == balanced || "$preset" == mixed4 ]]; then
    export MAGI2_SM120_PREVIEW_ATTN=sage-int8-fp8
    export MAGI2_SM120_DENSE=fp8 MAGI2_SM120_MHC=bf16x2
fi

if [[ "$preset" == balanced || "$preset" == mixed4 || "$preset" == usp-ep4-bf16 ]]; then
    export MAGI2_TEXT_ENC_OFFLOAD_MODE=roundtrip
    export MAGI2_SM120_ULYSSES=4 MAGI2_SM120_RING_LAYOUT=cfg MAGI2_SM120_EP=replica4
    export MAGI2_SM120_STAGE_WEIGHTS=1 MAGI2_SM120_SHARED_OVERLAP=1 MAGI2_SM120_FUSE_QKV_EXCHANGE=1 MAGI2_SM120_REFINER_LONGEST_FIRST=1
fi
if [[ "$preset" == usp-ep4-bf16 ]]; then
    export MAGI2_SM120_FIXED_COMBINE=1
fi
if [[ "$preset" == mixed4 ]]; then
    export MAGI2_SM120_MOE=nvfp4 MAGI2_SM120_ATTN_PROJ=int8-row
fi
if ((${#overrides[@]})); then
    export "${overrides[@]}"
fi

exec torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
    --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29654}" \
    inference/pipeline/entry.py --resolution 1080p --seconds 10 --seed 42 \
    --num-inference-steps 100 --refiner-num-inference-steps 5 \
    "$prompt_option" "$prompt_value" --output "$output_dir"
