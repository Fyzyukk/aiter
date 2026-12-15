// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// gfx950 MoE shared expert (dense SwiGLU MLP) for training: the SiLU-and-mul of the layer and its backward.
// Entries (opus_moe_shared_expert.cu) and the kernel arguments (host launcher and device code); aiter_tensor_t
// keeps this header torch-free. The GEMMs of the layer are the a16w16 layout GEMMs (aiter.ops.opus
// gemm_a16w16_layout_opus); shapes and the call order: aiter/ops/opus/moe_shared_expert.py.
//
//     y = (silu(x @ gate.T) * (x @ up.T)) @ w_down.T        x [T, H], w_gate_up = cat(gate, up) [2 I, H], w_down [H, I]
#include "aiter_tensor.h"

// Threads of a workgroup.
#define OPUS_MOE_SHARED_EXPERT_THREADS 256
// bf16 elements of a 16-byte chunk (one load / store per lane).
#define OPUS_MOE_SHARED_EXPERT_VEC 8

// ---- kernel arguments -----------------------------------------------------------

// One workgroup per token row.
//   forward : a [T][I] = silu(h[:, :I]) * h[:, I:]                             h [T][2 I]
//   backward: dh [T][2 I] = (da * up * silu'(gate), da * silu(gate))           da [T][I], gate / up = h[:, :I] / h[:, I:]
struct opus_moe_shared_expert_act_kargs {
    const char* h;     // [T][2 I] bf16
    const char* da;    // [T][I] bf16 (backward), else nullptr
    char* out;         // forward: a [T][I]; backward: dh [T][2 I]
    int chunks;        // I / OPUS_MOE_SHARED_EXPERT_VEC
};

// ---- entries --------------------------------------------------------------------

// a [T, I] = silu(h[:, :I]) * h[:, I:], h [T, 2 I]; contiguous bf16, I a multiple of 8. fp32 math, one rounding.
void opus_moe_shared_expert_act(aiter_tensor_t& h, aiter_tensor_t& a);

// dh [T, 2 I] from da [T, I] and the h [T, 2 I] of the forward: dh[:, :I] = da * up * silu'(gate),
// dh[:, I:] = da * silu(gate). fp32 math, one rounding.
void opus_moe_shared_expert_act_bwd(aiter_tensor_t& da, aiter_tensor_t& h, aiter_tensor_t& dh);
