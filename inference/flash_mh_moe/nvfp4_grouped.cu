/***************************************************************************************************
 * Copyright (c) 2025 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// Grouped GEMM configuration adapted from NVIDIA CUTLASS v4.1.0 example 79d.
// Native SM120 grouped W4A4 GEMM. Build against NVIDIA CUTLASS v4.1.0.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"

namespace magi_nvfp4 {
using namespace cute;
using Scalar = cutlass::float_e2m1_t;
using Input = cutlass::nv_float4_t<Scalar>;
using Output = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm120;
using Op = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using Problem = cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, Output, Row*, 8, Output, Row*, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, Input, Row*, 32, Input, Col*, 32, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Problem, Mainloop, Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using SA = Kernel::InternalStrideA;
using SB = Kernel::InternalStrideB;
using SD = Kernel::InternalStrideD;
using LA = Mainloop::InternalLayoutSFA;
using LB = Mainloop::InternalLayoutSFB;
using SF = Mainloop::ElementSF;
using Shape3 = Shape<int,int,int>;

struct Groups {
    Shape3* shapes;
    Scalar const** a;
    Scalar const** b;
    SF const** as;
    SF const** bs;
    Output const** c;
    Output** d;
    SA* sa;
    SB* sb;
    SD* sd;
    LA* la;
    LB* lb;
    float const** alpha;
    float* alpha_values;
};

// Each structure-of-arrays field starts at a 16-byte-aligned address.
template<class T> void reserve(uint8_t* base, size_t& cursor, T*& p, int count) {
    cursor = (cursor + 15) & ~size_t(15);
    p = base ? reinterpret_cast<T*>(base + cursor) : nullptr;
    cursor += sizeof(T) * count;
}
size_t storage(uint8_t* base, int count, Groups& g) {
    size_t n = 0;
    reserve(base,n,g.shapes,count);
    reserve(base,n,g.a,count); reserve(base,n,g.b,count);
    reserve(base,n,g.as,count); reserve(base,n,g.bs,count);
    reserve(base,n,g.c,count); reserve(base,n,g.d,count);
    reserve(base,n,g.sa,count); reserve(base,n,g.sb,count);
    reserve(base,n,g.sd,count); reserve(base,n,g.la,count); reserve(base,n,g.lb,count);
    reserve(base,n,g.alpha,count); reserve(base,n,g.alpha_values,count);
    return (n + 255) & ~size_t(255);
}
__global__ void setup(Groups g, int count, int n, int k, int64_t const* offsets,
                      uint8_t const* a, uint8_t const* b, SF const* as, SF const* bs,
                      float const* a_global, float const* b_global, Output* d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int64_t row = offsets[i];
    int m = int(offsets[i+1] - row);
    auto shape = make_shape(m,n,k,1);
    auto sf_row = (row + 127 * i) / 128 * 128;
    g.shapes[i] = make_shape(m,n,k);
    g.a[i] = reinterpret_cast<Scalar const*>(a + row * (k / 2));
    g.b[i] = reinterpret_cast<Scalar const*>(b + int64_t(i) * n * (k / 2));
    g.as[i] = as + sf_row * (k / 16);
    g.bs[i] = bs + int64_t(i) * ((n + 127) / 128 * 128) * (k / 16);
    g.d[i] = d + row * n;
    g.c[i] = g.d[i];  // beta=0 disables the C load
    g.sa[i] = cutlass::make_cute_packed_stride(SA{}, {m,k,1});
    g.sb[i] = cutlass::make_cute_packed_stride(SB{}, {n,k,1});
    g.sd[i] = cutlass::make_cute_packed_stride(SD{}, {m,n,1});
    g.la[i] = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(shape);
    g.lb[i] = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(shape);
    g.alpha_values[i] = *a_global * b_global[i];
    g.alpha[i] = g.alpha_values + i;
}
Gemm::Arguments arguments(Groups g, int count, int device, int sms) {
    cutlass::KernelHardwareInfo hw{};
    hw.device_id = device;
    hw.sm_count = sms;
    decltype(Gemm::Arguments{}.epilogue.thread) fusion{};
    fusion.alpha_ptr_array = g.alpha;
    fusion.dAlpha = {_0{}, _0{}, 1};
    fusion.beta = 0;
    return {cutlass::gemm::GemmUniversalMode::kGrouped, {count,g.shapes,nullptr},
            {g.a,g.sa,g.b,g.sb,g.as,g.la,g.bs,g.lb},
            {fusion,g.c,g.sd,g.d,g.sd}, hw};
}
}  // namespace magi_nvfp4
using namespace magi_nvfp4;

extern "C" size_t magi_nvfp4_workspace(int groups, int device, int sms) {
    Groups g{};
    auto meta = storage(nullptr, groups, g);
    return meta + Gemm::get_workspace_size(arguments(g,groups,device,sms));
}

extern "C" const char* magi_nvfp4_gemm(int groups, int n, int k, int device, int sms,
    int64_t const* offsets, uint8_t const* a, uint8_t const* b, SF const* as, SF const* bs,
    float const* a_global, float const* b_global, Output* d, uint8_t* workspace,
    cudaStream_t stream) {
    Groups g{};
    size_t meta = storage(workspace, groups, g);
    setup<<<(groups+127)/128,128,0,stream>>>(g,groups,n,k,offsets,a,b,as,bs,a_global,b_global,d);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return cudaGetErrorString(error);
    Gemm gemm;
    auto status = gemm.run(arguments(g,groups,device,sms), workspace+meta,stream);
    return status == cutlass::Status::kSuccess ? nullptr : cutlassGetStatusString(status);
}
