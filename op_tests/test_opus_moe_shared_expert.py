# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE shared expert (dense SwiGLU MLP) for training on gfx950: forward and backward.

``aiter.ops.opus.moe_shared_expert`` (two tuned NT GEMMs forward, three layout GEMMs on the operands as stored, NN / TN, backward, and
the two activation kernels of csrc/opus_moe_shared_expert) against torch autograd on the same bf16 tensors,
both graded by an fp32 autograd reference: y, dx and the two weight gradients. A second table covers
``main_grads``: the weight gradients added in fp32 into two buffers.

Shapes (tokens, hidden, intermediate): GLM-5.3 shared expert gate/up [2048, 6144], down [6144, 2048]
(Lumen #37); Kimi-K3 shared expert gate/up [6144, 7168], down [7168, 6144] (Lumen #35).

Usage:
    python3 op_tests/test_opus_moe_shared_expert.py
    python3 op_tests/test_opus_moe_shared_expert.py -s 8192,6144,2048
"""

import argparse

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus.moe_shared_expert import moe_shared_expert
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
OUTPUTS = ("y", "dx", "d_w_gate_up", "d_w_down")


def run_torch(x, w_gate_up, w_down, dy, dtype=dtypes.fp32):
    """(y, dx, d_w_gate_up, d_w_down) by torch autograd in ``dtype``. fp32: the reference (not
    timed); bf16: what a caller has without the op (the "torch" candidate)."""
    x, w_gate_up, w_down = (
        t.detach().to(dtype).requires_grad_() for t in (x, w_gate_up, w_down)
    )
    inter = w_down.shape[1]
    h = F.linear(x, w_gate_up)
    y = F.linear(F.silu(h[:, :inter]) * h[:, inter:], w_down)
    y.backward(dy.to(dtype))
    return y.detach(), x.grad, w_gate_up.grad, w_down.grad


def run_opus(x, w_gate_up, w_down, dy):
    x, w_gate_up, w_down = (t.detach().requires_grad_() for t in (x, w_gate_up, w_down))
    y = moe_shared_expert(x, w_gate_up, w_down)
    y.backward(dy)
    return y.detach(), x.grad, w_gate_up.grad, w_down.grad


def run_opus_main_grads(x, w_gate_up, w_down, dy, main_grads):
    """The weight gradients added into ``main_grads`` (fp32, in place): (y, dx, the two buffers)."""
    x, w_gate_up, w_down = (t.detach().requires_grad_() for t in (x, w_gate_up, w_down))
    y = moe_shared_expert(x, w_gate_up, w_down, main_grads=main_grads)
    y.backward(dy)
    assert w_gate_up.grad is None and w_down.grad is None
    return y.detach(), x.grad, main_grads[0], main_grads[1]


def row_scaled_error(got, ref):
    """max |got - ref| / (largest |ref| of the row): a wrong or unwritten row shows as an error of
    order 1 whatever the other rows hold."""
    scale = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    return float(((got.to(dtypes.fp32) - ref).abs() / scale).max())


def make_inputs(tokens, hidden, inter):
    x = torch.randn((tokens, hidden), dtype=dtypes.bf16)
    # gate and up rows differ (and so do their scales): swapped halves do not pass
    w_gate_up = torch.randn((2 * inter, hidden), dtype=dtypes.fp32) / hidden**0.5
    w_gate_up[inter:] *= 0.5
    w_gate_up = w_gate_up.to(dtypes.bf16)
    w_down = (torch.randn((hidden, inter), dtype=dtypes.fp32) / inter**0.5).to(
        dtypes.bf16
    )
    dy = torch.randn((tokens, hidden), dtype=dtypes.bf16)
    return x, w_gate_up, w_down, dy


def layer_work(tokens, hidden, inter):
    # forward: h (2 I x H per token) and y (H x I per token); backward: da, d_w_down (H x I each),
    # dx, d_w_gate_up (2 I x H each): 6 + 12 = 18 T H I multiply-adds.
    flops = 18 * tokens * hidden * inter
    # operands read and results written by the five GEMMs and the two activation passes (bf16)
    nbytes = 2 * (
        tokens * (6 * hidden + 12 * inter) + 3 * (2 * inter * hidden + hidden * inter)
    )
    return flops, nbytes


@benchmark()
def test_moe_shared_expert(tokens, hidden, inter):
    x, w_gate_up, w_down, dy = make_inputs(tokens, hidden, inter)
    ref = run_torch(x, w_gate_up, w_down, dy)

    candidates = {
        "opus": lambda: run_opus(x, w_gate_up, w_down, dy),
        # bf16 torch autograd on the same tensors: a kernel under test, not the reference
        "torch": lambda: run_torch(x, w_gate_up, w_down, dy, dtypes.bf16),
    }
    flops, nbytes = layer_work(tokens, hidden, inter)

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        outs, us = run_perftest(fn, num_iters=21)
        err = 0.0
        for what, got, want in zip(OUTPUTS, outs, ref):
            scale = float(want.abs().max())
            checkAllclose(
                want,
                got.to(dtypes.fp32),
                rtol=2e-2,
                atol=2e-2 * scale,
                msg=f"{name}: moe_shared_expert {what}",
            )
            err = max(err, row_scaled_error(got, want))
        # bf16 operands, sums of thousands of products rounded once to bf16 at each stage
        assert err < 3e-2, f"{name}: row-scaled error {err:.3g}"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_moe_shared_expert_main_grads(tokens, hidden, inter):
    """main_grads: the two weight-gradient GEMMs add their fp32 sums into the buffers in place. Against the bf16 gradients of the default path, which are the same sums rounded: from
    zero buffers every element is within the bf16 rounding of them and carries more than bf16 precision;
    from previous values every element is previous + the sum."""
    x, w_gate_up, w_down, dy = make_inputs(tokens, hidden, inter)
    y, dx, d_gate_up, d_down = run_opus(x, w_gate_up, w_down, dy)

    def fresh(prev):
        return tuple(
            (
                torch.randn_like(w, dtype=dtypes.fp32)
                if prev
                else torch.zeros_like(w, dtype=dtypes.fp32)
            )
            for w in (w_gate_up, w_down)
        )

    zero = fresh(False)
    got = run_opus_main_grads(x, w_gate_up, w_down, dy, zero)
    assert torch.equal(got[0], y) and torch.equal(got[1], dx)
    for name, acc, bf16 in (
        ("d_w_gate_up", zero[0], d_gate_up),
        ("d_w_down", zero[1], d_down),
    ):
        # half a bf16 ulp is 2^-9 of the value; the two paths may sum in a different order
        off = (acc - bf16.to(dtypes.fp32)).abs() > acc.abs() * 2**-8 + 1e-30
        assert not off.any(), f"main_grads {name}: not the sums of the bf16 path"
        unrounded = (acc != acc.to(dtypes.bf16).to(dtypes.fp32)).float().mean()
        assert unrounded > 0.9, f"main_grads {name}: rounded to bf16"
    prev = fresh(True)
    before = tuple(p.clone() for p in prev)
    run_opus_main_grads(x, w_gate_up, w_down, dy, prev)

    flops, nbytes = layer_work(tokens, hidden, inter)
    nbytes += 2 * 3 * hidden * inter * 4  # the two fp32 buffers, read and written
    ret = {"gfx": get_gfx_runtime()}
    err = 0.0
    for name, acc, p, z in (
        ("d_w_gate_up", prev[0], before[0], zero[0]),
        ("d_w_down", prev[1], before[1], zero[1]),
    ):
        # one fp32 addition per element: half an ulp of the result
        err = max(
            err,
            checkAllclose(p + z, acc, rtol=1e-6, atol=0, msg=f"main_grads += {name}"),
        )
    assert err == 0, f"main_grads +=: {err:.2%} of elements differ"
    _, us = run_perftest(
        lambda: run_opus_main_grads(x, w_gate_up, w_down, dy, prev), num_iters=21
    )
    ret["opus_main_grads us"] = us
    ret["opus_main_grads TFLOPS"] = flops / us / 1e6
    ret["opus_main_grads TB/s"] = nbytes / us / 1e6
    ret["opus_main_grads err"] = err
    return ret


def test_rejects_bad_inputs():
    x = torch.randn((256, 512), dtype=dtypes.bf16)
    w1 = torch.randn((512, 512), dtype=dtypes.bf16)
    w2 = torch.randn((512, 256), dtype=dtypes.bf16)
    moe_shared_expert(x, w1, w2)
    g1, g2 = torch.zeros((512, 512)), torch.zeros((512, 256))
    for args, kwargs in (
        ((x.to(dtypes.fp32), w1, w2), {}),  # dtype
        ((x, w1[:, :256].contiguous(), w2), {}),  # H of w_gate_up
        ((x, w1, w2[:, :128].contiguous()), {}),  # I of w_down against w_gate_up
        ((x.t(), w1, w2), {}),  # not contiguous
        ((x, w1, w2), {"main_grads": (g1.to(dtypes.bf16), g2)}),  # main_grads dtype
        ((x, w1, w2), {"main_grads": (g2, g1)}),  # main_grads shapes
        # the weight gradients contract over the tokens: 200 is not a multiple of 64
        ((x[:200].contiguous(), w1.requires_grad_(), w2), {}),
    ):
        try:
            moe_shared_expert(*args, **kwargs)
        except ValueError:
            continue
        raise AssertionError("moe_shared_expert accepted a bad input")
    w1.requires_grad_(False)
    # without weight gradients any token count runs
    moe_shared_expert(x[:200].contiguous(), w1, w2)


def test_partial_tiles():
    """Shapes that are multiples of the K tile (64) but not of the 256 tile (masked last tile row / column) and a
    token count below one tile, through the public API against the fp32 reference."""
    for tokens, hidden, inter in ((192, 320, 320), (704, 1088, 448), (1024, 2048, 960)):
        x, w_gate_up, w_down, dy = make_inputs(tokens, hidden, inter)
        ref = run_torch(x, w_gate_up, w_down, dy)
        for what, got, want in zip(OUTPUTS, run_opus(x, w_gate_up, w_down, dy), ref):
            err = row_scaled_error(got, want)
            assert (
                err < 3e-2
            ), f"({tokens}, {hidden}, {inter}) {what}: row-scaled error {err:.3g}"


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "moe_shared_expert unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (2048, 6144, 2048),  # GLM-5.3 smoke
            (
                17408,
                6144,
                1024,
            ),  # GLM-5.3 TP2 rank-local weights (I / 2), CP4 rank-local tokens
            (8192, 6144, 2048),
            (17408, 6144, 2048),  # GLM-5.3 TP2 / CP4 rank-local tokens
            (69632, 6144, 2048),  # GLM-5.3 full pack
            (8192, 7168, 6144),  # Kimi-K3
            (32768, 7168, 6144),
        ],
        help="""(tokens, hidden, intermediate) of the shared expert.
        e.g.: -s 8192,6144,2048""",
    )
    args = parser.parse_args()

    test_rejects_bad_inputs()
    test_partial_tiles()
    df = [test_moe_shared_expert(t, h, i) for t, h, i in args.shape]
    aiter.logger.info(
        "opus moe_shared_expert summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )
    df = [test_moe_shared_expert_main_grads(t, h, i) for t, h, i in args.shape]
    aiter.logger.info(
        "opus moe_shared_expert, main_grads summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
