"""Fused INT2 dequantisation kernel (Triton) for the decode path.

One launch replaces the ~5 PyTorch kernels of unpack + scale + zero + cast that
dominate the prototype's per-token cost.

    out[t, h, d] = code(packed[t, h, d // 4], d % 4) * step[t, h, d // G]
                   + zero[t, h, d // G]

All tensors are contiguous slices produced by the pool's gather; `out` is bf16.
Falls back to a pure-PyTorch path when Triton is unavailable.
"""
from __future__ import annotations

import torch

try:                                        # pragma: no cover - import guard
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                           # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _deq_kernel(pack, step, zero, out, n,
                    D: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        d = offs % D
        hd = offs // D                      # t * H + h
        ng: tl.constexpr = D // G
        sidx = hd * ng + d // G
        byte = tl.load(pack + hd * (D // 4) + d // 4, mask=mask, other=0)
        code = (byte.to(tl.int32) >> ((d % 4) * 2)) & 3
        s = tl.load(step + sidx, mask=mask, other=0.0)
        z = tl.load(zero + sidx, mask=mask, other=0.0)
        tl.store(out + offs, (code.to(tl.float32) * s + z).to(tl.bfloat16), mask=mask)


def dequant_into(packed: torch.Tensor, step: torch.Tensor, zero: torch.Tensor,
                 out: torch.Tensor, group: int) -> bool:
    """Dequantise `packed` [n,H,D/4] into `out` [n,H,D] (bf16). Returns True on success."""
    if not HAVE_TRITON:
        return False
    n, H, Dq = packed.shape
    D = Dq * 4
    if out.dtype != torch.bfloat16 or not packed.is_cuda:
        return False
    if step.shape != (n, H, D // group) or zero.shape != step.shape:
        return False
    step = step.float() if step.dtype != torch.float32 else step
    zero = zero.float() if zero.dtype != torch.float32 else zero
    if D % group or D // 4 % 1:
        return False
    flat_out = out.view(-1)
    total = flat_out.numel()
    BLOCK = 1024
    grid = (triton.cdiv(total, BLOCK),)
    try:
        _deq_kernel[grid](packed.contiguous(), step.contiguous(), zero.contiguous(),
                          flat_out, total, D=D, G=group, BLOCK=BLOCK)
        return True
    except Exception:                       # pragma: no cover - runtime guard
        return False


def torch_dequant(packed: torch.Tensor, step: torch.Tensor, zero: torch.Tensor,
                  group: int, dtype=torch.bfloat16) -> torch.Tensor:
    """Fallback: LUT unpack + broadcast addcmul."""
    lut = torch.tensor([[(b >> 0) & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3]
                        for b in range(256)], dtype=torch.float32, device=packed.device)
    n, H, Dq = packed.shape
    D = Dq * 4
    c4 = lut[packed.to(torch.int64)].view(n, H, D // group, group)
    s = step.unsqueeze(-1)
    z = zero.unsqueeze(-1)
    return torch.addcmul(z, c4, s).reshape(n, H, D).to(dtype)
