"""Triton epilogues for freshly computed contiguous CUDA logits only."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _visible(
    v,
    a,
    out,
    seed,
    total,
    N: tl.constexpr,
    PITCH: tl.constexpr,
    SAMPLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = idx % PITCH
    mask = (idx < total) & (col < N)
    z = tl.load(v + idx, mask, 0.0) + tl.load(a + col, mask, 0.0)
    if SAMPLE:
        u = tl.rand(tl.load(seed), idx)
        tl.store(out + idx, u < tl.sigmoid(z), mask)
    else:
        tl.store(v + idx, tl.div_rn(1.0, 1.0 + libdevice.exp(-z)), mask)


def visible(v, a, out=None, seed=None):
    if not v.is_cuda or v.device != a.device or not (v.is_contiguous() and a.is_contiguous()):
        raise ValueError("Expected contiguous logits and bias on same GPU")
    if v.numel() >= 2**31 or a.ndim != 1 or a.numel() > v.size(-1):
        raise ValueError("Unsupported dimensions")
    if out is not None:
        if not (
            out.is_contiguous()
            and out.shape == v.shape
            and out.device == v.device
            and seed is not None
            and seed.numel()
            and seed.device == v.device
        ):
            raise ValueError("Need matching sample buffer and seed")
    elif a.numel() != v.size(-1):
        raise ValueError("Bias and logit dimensions differ")
    _visible[(triton.cdiv(v.numel(), 1024),)](
        v, a, out, seed, v.numel(), a.numel(), v.size(-1), out is not None, 1024
    )


@torch.no_grad()
def chain(x, w, b, a, k, engine):
    tensor = engine == "fast"
    batch, steps, nv = x.shape
    n = batch * steps
    if tensor:
        if not (w.abs().amax() <= torch.finfo(torch.float16).max):
            raise FloatingPointError("fast CD weight outside FP16 range")
        pitch = (nv + 15) // 16 * 16
        weight = w.new_zeros((w.size(0), pitch), dtype=torch.float16)
        weight[:, :nv].copy_(w)
        draws = w.new_zeros((n, pitch), dtype=torch.float16)
        draws[:, :nv].copy_(x.reshape(n, nv))
        seeds = torch.randint(0, 2**62, (k,), device=x.device, dtype=torch.int64)
    else:
        draws = x
    for step in range(k):
        if tensor:
            logits = torch.mm(draws, weight.T, out_dtype=torch.float32).view_as(b)
            h = torch.bernoulli((logits + b).sigmoid())
            v = torch.mm(h.reshape(n, -1).half(), weight, out_dtype=torch.float32)
            visible(v, a, draws, seeds[step:])
        else:
            h = torch.bernoulli((draws @ w.T + b).sigmoid())
            v = h @ w
            visible(v, a)
            draws = torch.bernoulli(v)
    if tensor:
        return draws[:, :nv].float().reshape_as(x)
    return draws
