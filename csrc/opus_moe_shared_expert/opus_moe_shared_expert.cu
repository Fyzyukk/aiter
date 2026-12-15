// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// gfx950 MoE shared expert: host checks and launches of the SiLU-and-mul kernels
// (include/gfx950/opus_moe_shared_expert_act_gfx950.cuh).

#include "opus_moe_shared_expert.h"

#include "gfx950/opus_moe_shared_expert_act_gfx950.cuh"

#include "aiter_hip_common.h"
#include "aiter_stream.h"

#include <climits>

namespace {

using namespace opus_moe_shared_expert;

constexpr int64_t VEC = OPUS_MOE_SHARED_EXPERT_VEC;

bool is_rows(const aiter_tensor_t& t, int64_t columns) {
    return t.dim() == 2 && t.dtype() == AITER_DTYPE_bf16 && t.is_contiguous() && t.size(1) == columns &&
           t.size(0) <= INT_MAX;
}

void launch_act(aiter_tensor_t& h, aiter_tensor_t* da, aiter_tensor_t& out, int64_t inter) {
    HipDeviceGuard device_guard(h.device_id);
    opus_moe_shared_expert_act_kargs k{};
    k.h = static_cast<const char*>(h.data_ptr());
    k.da = da ? static_cast<const char*>(da->data_ptr()) : nullptr;
    k.out = static_cast<char*>(out.data_ptr());
    k.chunks = static_cast<int>(inter / VEC);
    if (h.size(0) == 0)
        return;
    const dim3 grid(static_cast<uint32_t>(h.size(0)));
    if (da)
        hipLaunchKernelGGL(moe_shared_expert_act_bwd, grid, dim3(THREADS), 0, aiter::getCurrentHIPStream(), k);
    else
        hipLaunchKernelGGL(moe_shared_expert_act_fwd, grid, dim3(THREADS), 0, aiter::getCurrentHIPStream(), k);
}

} // namespace

void opus_moe_shared_expert_act(aiter_tensor_t& h, aiter_tensor_t& a) {
    const int64_t inter = a.dim() == 2 ? a.size(1) : 0;
    AITER_CHECK(inter > 0 && inter % VEC == 0 && is_rows(h, 2 * inter) && is_rows(a, inter) && a.size(0) == h.size(0),
                "moe_shared_expert act: h [T, 2 I] and a [T, I] must be contiguous bf16, I a multiple of 8");
    AITER_CHECK(h.device_id == a.device_id, "moe_shared_expert act: one device");
    launch_act(h, nullptr, a, inter);
}

void opus_moe_shared_expert_act_bwd(aiter_tensor_t& da, aiter_tensor_t& h, aiter_tensor_t& dh) {
    const int64_t inter = da.dim() == 2 ? da.size(1) : 0;
    AITER_CHECK(inter > 0 && inter % VEC == 0 && is_rows(da, inter) && is_rows(h, 2 * inter) && is_rows(dh, 2 * inter) &&
                    da.size(0) == h.size(0) && dh.size(0) == h.size(0),
                "moe_shared_expert act backward: da [T, I], h / dh [T, 2 I] must be contiguous bf16, I a multiple of 8");
    AITER_CHECK(h.device_id == da.device_id && dh.device_id == da.device_id, "moe_shared_expert act backward: one device");
    launch_act(h, &da, dh, inter);
}
