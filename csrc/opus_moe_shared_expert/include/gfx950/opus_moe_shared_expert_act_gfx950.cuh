// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// gfx950 MoE shared expert: the SiLU-and-mul of the SwiGLU MLP and its backward. One workgroup per token row,
// thread i moves the 16-byte chunks i, i + 256, ... of the row
// (make_layout_row). bf16 in, fp32 math, one rounding to bf16.
#include "opus/opus.hpp"
#include "opus_moe_shared_expert.h"
#include <hip/hip_runtime.h>

namespace opus_moe_shared_expert {

struct act_traits {
    using D_ROW = opus::bf16_t;
    using D_ACC = opus::fp32_t;
    static constexpr int BLOCK_SIZE = OPUS_MOE_SHARED_EXPERT_THREADS;
    static constexpr int VEC = OPUS_MOE_SHARED_EXPERT_VEC;
    static constexpr int CPOL_SYSTEM = 17;   // sc0 sc1: the stores go past the L2 the loads stream through
};
constexpr int THREADS = act_traits::BLOCK_SIZE;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
// View of `elems` elements of row `row` of a [rows, pitch] bf16 buffer starting at element `first`: 64-bit base
// (the buffer can pass 4 GiB), 32-bit offsets inside.
__device__ inline auto row_view(const char* rows, size_t row, int pitch, int first, int elems) {
    return opus::make_gmem(reinterpret_cast<const act_traits::D_ROW*>(rows) + row * pitch + first,
                           static_cast<unsigned>(elems) * static_cast<unsigned>(sizeof(act_traits::D_ROW)));
}

// One pass of a workgroup over a row half: [THREADS][VEC] bf16, thread `tid` owns the 16-byte chunk `tid`
// (p), its VEC elements contiguous (y). A wider row takes further passes, THREADS chunks apart.
__device__ inline auto make_layout_row(int tid) {
    using T = act_traits;
    constexpr auto shape = opus::make_tuple(
        opus::number<T::BLOCK_SIZE>{},   // chunk of the pass (p: thread)
        opus::number<T::VEC>{});         // element           (y, contiguous)
    constexpr auto dim = opus::make_tuple(
        opus::make_tuple(opus::p_dim{}),
        opus::make_tuple(opus::y_dim{}));
    return opus::make_layout(
        shape,
        opus::unfold_x_stride(dim, shape, opus::make_tuple(
            opus::number<T::VEC>{},
            opus::number<1>{})),
        opus::unfold_p_coord(dim, opus::make_tuple(tid)));
}
constexpr int PASS_ELEMS = act_traits::BLOCK_SIZE * act_traits::VEC;   // elements of a row half per pass

// sigmoid(g) of every lane of the chunk
__device__ inline opus::vector_t<float, act_traits::VEC> sigmoid(const opus::vector_t<float, act_traits::VEC>& g) {
    opus::vector_t<float, act_traits::VEC> s;
    opus::static_for<act_traits::VEC>([&](auto e) { s[e.value] = 1.0f / (1.0f + __builtin_expf(-g[e.value])); });
    return s;
}

__device__ __forceinline__ void act_fwd_body(const opus_moe_shared_expert_act_kargs& k) {
    using T = act_traits;
    const int tid = opus::thread_id_x();
    const size_t row = static_cast<unsigned>(opus::block_id_x());
    const int inter = k.chunks * T::VEC;
    auto g_gate = row_view(k.h, row, 2 * inter, 0, inter);
    auto g_up = row_view(k.h, row, 2 * inter, inter, inter);
    auto g_a = row_view(k.out, row, inter, 0, inter);
    auto u_row = make_layout_row(tid);
    for (int chunk = tid; chunk < k.chunks; chunk += T::BLOCK_SIZE, u_row += PASS_ELEMS) {
        const opus::vector_t<float, T::VEC> gate = opus::cast<T::D_ACC>(opus::load<T::VEC>(g_gate, u_row));
        const opus::vector_t<float, T::VEC> up = opus::cast<T::D_ACC>(opus::load<T::VEC>(g_up, u_row));
        const opus::vector_t<float, T::VEC> a = gate * sigmoid(gate) * up;
        opus::store<T::VEC>(g_a, opus::cast<T::D_ROW>(a), u_row, 0, opus::number<T::CPOL_SYSTEM>{});
    }
}

__device__ __forceinline__ void act_bwd_body(const opus_moe_shared_expert_act_kargs& k) {
    using T = act_traits;
    const int tid = opus::thread_id_x();
    const size_t row = static_cast<unsigned>(opus::block_id_x());
    const int inter = k.chunks * T::VEC;
    auto g_gate = row_view(k.h, row, 2 * inter, 0, inter);
    auto g_up = row_view(k.h, row, 2 * inter, inter, inter);
    auto g_da = row_view(k.da, row, inter, 0, inter);
    auto g_dgate = row_view(k.out, row, 2 * inter, 0, inter);
    auto g_dup = row_view(k.out, row, 2 * inter, inter, inter);
    auto u_row = make_layout_row(tid);
    for (int chunk = tid; chunk < k.chunks; chunk += T::BLOCK_SIZE, u_row += PASS_ELEMS) {
        const opus::vector_t<float, T::VEC> gate = opus::cast<T::D_ACC>(opus::load<T::VEC>(g_gate, u_row));
        const opus::vector_t<float, T::VEC> up = opus::cast<T::D_ACC>(opus::load<T::VEC>(g_up, u_row));
        const opus::vector_t<float, T::VEC> da = opus::cast<T::D_ACC>(opus::load<T::VEC>(g_da, u_row));
        const opus::vector_t<float, T::VEC> s = sigmoid(gate);
        // silu(g) = g s, silu'(g) = s (1 + g (1 - s))
        const opus::vector_t<float, T::VEC> dgate = da * up * (s * (1.0f + gate * (1.0f - s)));
        const opus::vector_t<float, T::VEC> dup = da * (gate * s);
        opus::store<T::VEC>(g_dgate, opus::cast<T::D_ROW>(dgate), u_row, 0, opus::number<T::CPOL_SYSTEM>{});
        opus::store<T::VEC>(g_dup, opus::cast<T::D_ROW>(dup), u_row, 0, opus::number<T::CPOL_SYSTEM>{});
    }
}
#endif

__global__ void __launch_bounds__(act_traits::BLOCK_SIZE) moe_shared_expert_act_fwd(opus_moe_shared_expert_act_kargs k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    act_fwd_body(k);
#endif
}

__global__ void __launch_bounds__(act_traits::BLOCK_SIZE) moe_shared_expert_act_bwd(opus_moe_shared_expert_act_kargs k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    act_bwd_body(k);
#endif
}

} // namespace opus_moe_shared_expert
