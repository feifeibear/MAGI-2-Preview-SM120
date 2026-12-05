#!/usr/bin/env bash
# Build the optional SM120 grouped GEMM against NVIDIA CUTLASS v4.1.0.
set -euo pipefail
if (($# != 2)); then
    echo "Usage: bash build_nvfp4.sh CUTLASS_ROOT OUTPUT.so" >&2
    exit 2
fi
cutlass_root=$1
output=$2
source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
"${NVCC:-nvcc}" -std=c++17 --shared -Xcompiler=-fPIC -O3 --expt-relaxed-constexpr \
    -arch=sm_120a -I"$cutlass_root/include" -I"$cutlass_root/tools/util/include" \
    "$source_dir/nvfp4_grouped.cu" -o "$output"
