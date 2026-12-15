# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE shared expert (dense SwiGLU MLP) for training (gfx950 OPUS), forward and backward.

    y = moe_shared_expert(x, w_gate_up, w_down)

    x          [T, H]      bf16   tokens
    w_gate_up  [2 I, H]    bf16   rows 0 .. I - 1: gate, rows I .. 2 I - 1: up
    w_down     [H, I]      bf16
    y          [T, H]      bf16   (silu(x @ gate.T) * (x @ up.T)) @ w_down.T

Differentiable (torch.autograd.Function). The two forward GEMMs (NT) are the tuned ``gemm_a16w16_opus``; the
three backward ones are ``gemm_a16w16_layout_opus`` on the operands as they are stored (NN dgrad, TN wgrad;
no transposed copy, the kernel is picked by shape); the activation and its backward are the two kernels of
csrc/opus_moe_shared_expert.

    forward    h  = x @ w_gate_up.T          NT   K = H
               a  = silu(h[:, :I]) * h[:, I:]
               y  = a @ w_down.T             NT   K = I
    backward   da = dy @ w_down              NN   K = H
               d_w_down    = dy.T @ a        TN   K = T
               dh = (da * up * silu'(gate), da * silu(gate))
               dx = dh @ w_gate_up           NN   K = 2 I
               d_w_gate_up = dh.T @ x        TN   K = T

Weight gradients: bf16, as autograd's are for bf16 leaves (default). With ``main_grads=(g_gate_up, g_down)``, two
fp32 buffers of the weights' shapes, the two wgrad GEMMs add their fp32 sums into them in place
(``main_grad +=`` in the kernel, no rounding to bf16) and the weights get no ``.grad``.

Shapes: every contraction length (H, I, 2 I and, for the weight gradients, T) is a multiple of 64 and at
least 128; H and I are multiples of 8 (the layout GEMMs' limits).

Numerics: a GEMM element is an fp32 sum of exact bf16 products, rounded once to bf16 (nearest even); the
activation and its backward are computed in fp32 from the bf16 values and rounded once.
"""

import torch

from ...jit.core import compile_ops
from ...jit.utils.chip_info import get_gfx_runtime

SUPPORTED_GFX = ("gfx950",)
K_TILE = 64  # contraction tile of the layout GEMMs; at least two per GEMM

# ---- kernel entries (csrc/opus_moe_shared_expert/opus_moe_shared_expert.cu) ------------------


# a [T, I] = silu(h[:, :I]) * h[:, I:]
@compile_ops(
    "module_moe_shared_expert_opus", fc_name="opus_moe_shared_expert_act", develop=True
)
def _act_launch(h: torch.Tensor, a: torch.Tensor) -> None: ...


# dh [T, 2 I] from da [T, I] and h [T, 2 I]
@compile_ops(
    "module_moe_shared_expert_opus",
    fc_name="opus_moe_shared_expert_act_bwd",
    develop=True,
)
def _act_bwd_launch(da: torch.Tensor, h: torch.Tensor, dh: torch.Tensor) -> None: ...


# ---- public API ------------------------------------------------------------


def _gemm_nt(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [M, K] @ b [N, K].T, both stored as given (NT, the forward): the tuned a16w16 path."""
    from .gemm_op_a16w16 import gemm_a16w16_opus

    return gemm_a16w16_opus(a, b)


def _gemm(
    a: torch.Tensor, b: torch.Tensor, main_grad: torch.Tensor | None = None
) -> torch.Tensor | None:
    """a [M, K] @ b [N, K].T on the stored operands (a / b: transposed views; the strides say NN / TN),
    the kernel picked by shape. Returned in bf16, or (``main_grad``, fp32 [M, N], TN) the kernel adds its
    fp32 sums into ``main_grad`` in place and nothing is returned."""
    from .gemm_op_a16w16 import gemm_a16w16_layout_opus

    if main_grad is None:
        return gemm_a16w16_layout_opus(a, b)
    gemm_a16w16_layout_opus(a, b, dtype=torch.float32, out=main_grad, accumulate=True)
    return None


class _MoESharedExpert(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gate_up, w_down, main_grads):
        inter = w_down.shape[1]
        with torch.cuda.device(x.device):
            h = _gemm_nt(x, w_gate_up)
            a = x.new_empty((x.shape[0], inter))
            _act_launch(h, a)
            y = _gemm_nt(a, w_down)
        ctx.save_for_backward(x, w_gate_up, w_down, h, a)
        ctx.main_grads = main_grads
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w_gate_up, w_down, h, a = ctx.saved_tensors
        need_x, need_gate_up, need_down, _ = ctx.needs_input_grad
        g_gate_up, g_down = ctx.main_grads or (None, None)
        dy = dy.contiguous()
        dx = d_gate_up = d_down = None
        with torch.cuda.device(dy.device):
            if need_down:
                d_down = _gemm(dy.t(), a.t(), g_down)
            if need_x or need_gate_up:
                da = _gemm(dy, w_down.t())
                dh = torch.empty_like(h)
                _act_bwd_launch(da, h, dh)
                if need_gate_up:
                    d_gate_up = _gemm(dh.t(), x.t(), g_gate_up)
                if need_x:
                    dx = _gemm(dh, w_gate_up.t())
        return dx, d_gate_up, d_down, None


def _check_k(name: str, k: int):
    if k % K_TILE or k < 2 * K_TILE:
        raise ValueError(
            f"moe_shared_expert: {name} ({k}) must be a multiple of {K_TILE}, at least {2 * K_TILE}"
        )


def moe_shared_expert(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    main_grads: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """y [T, H] = (silu(x @ gate.T) * (x @ up.T)) @ w_down.T with w_gate_up = cat(gate, up) [2 I, H],
    w_down [H, I]; all bf16 and contiguous. Gradients for x, w_gate_up and w_down.
    main_grads: (fp32 [2 I, H], fp32 [H, I]), contiguous; the backward adds the weight gradients into them
    (fp32, in place) instead of returning bf16 gradients.
    The weight gradients contract over the tokens: T must then be a multiple of 64, at least 128.
    """
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        raise NotImplementedError(f"moe_shared_expert: {gfx} is not supported")
    for name, t in (("x", x), ("w_gate_up", w_gate_up), ("w_down", w_down)):
        if t.dim() != 2 or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(
                f"moe_shared_expert: {name} must be contiguous bf16 [rows, columns]"
            )
    (tokens, hidden), inter = x.shape, w_down.shape[1]
    if tuple(w_gate_up.shape) != (2 * inter, hidden) or w_down.shape[0] != hidden:
        raise ValueError(
            f"moe_shared_expert: x [T, H] = {tuple(x.shape)} needs w_gate_up [2 I, H] and w_down [H, I]; got "
            f"{tuple(w_gate_up.shape)} and {tuple(w_down.shape)}"
        )
    if x.device != w_gate_up.device or x.device != w_down.device:
        raise ValueError("moe_shared_expert: one device")
    _check_k("H", hidden)
    _check_k("I", inter)
    if main_grads is not None:
        g_gate_up, g_down = main_grads
        for name, g, w in (
            ("main_grads[0]", g_gate_up, w_gate_up),
            ("main_grads[1]", g_down, w_down),
        ):
            if (
                g.dtype != torch.float32
                or g.shape != w.shape
                or not g.is_contiguous()
                or g.device != w.device
            ):
                raise ValueError(
                    f"moe_shared_expert: {name} must be contiguous fp32 {tuple(w.shape)} on the weights' device"
                )
        main_grads = (g_gate_up, g_down)
    if torch.is_grad_enabled() and (w_gate_up.requires_grad or w_down.requires_grad):
        _check_k("T (the weight gradients contract over the tokens)", tokens)
    return _MoESharedExpert.apply(x, w_gate_up, w_down, main_grads)
