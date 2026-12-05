#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_sm120.sh {baseline|latency|mfu} [--prompt TEXT | --prompt-file FILE] [--output DIR]

Run one offline T2V request on eight local SM120 GPUs. The default prompt is
assets/sample_000.txt. The result is output/<preset>/sample_000.mp4 under the
repository. Custom paths are relative to the directory where you run the command.
Set MAGI2_CKPT_ROOT for weights outside the repository's ckpt directory.
MASTER_PORT overrides the local rendezvous port (29654).
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    baseline|latency|mfu) preset=$1; shift ;;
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
output_dir="$repo_dir/output/$preset"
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
if [[ "$preset" == latency ]]; then
    export MAGI2_SM120_PREVIEW_ATTN=sage-int8-fp8
    export MAGI2_SM120_DENSE=fp8 MAGI2_SM120_MHC=bf16x2
fi

exec torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 \
    --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29654}" \
    inference/pipeline/entry.py --resolution 1080p --seconds 10 --seed 42 \
    --num-inference-steps 100 --refiner-num-inference-steps 5 \
    "$prompt_option" "$prompt_value" --output "$output_dir"
