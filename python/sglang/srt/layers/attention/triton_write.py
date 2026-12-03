"""Single-launch write of one decode token into the bf16 K/V mirrors.

Two `index_put_` calls cost ~60-70 us of CPU dispatch per layer; one small Triton
kernel costs one launch.  The mirrors are token-major, so the destination is a
contiguous slice of `HKV * D` elements.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                   # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _write_kv_kernel(k_src, v_src, k_dst, v_dst, base,
                         HKV: tl.constexpr, GRP: tl.constexpr,
                         D: tl.constexpr, BLOCK: tl.constexpr):
        """Copy one token, replicating each KV head GRP times (GQA layout)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        N: tl.constexpr = HKV * D
        mask = offs < N
        h = offs // D
        d = offs % D
        k = tl.load(k_src + offs, mask=mask)
        v = tl.load(v_src + offs, mask=mask)
        for g in tl.static_range(0, GRP):
            dst = base + ((h * GRP + g) * D + d)
            tl.store(k_dst + dst, k, mask=mask)
            tl.store(v_dst + dst, v, mask=mask)


def write_kv_token(k: torch.Tensor, v: torch.Tensor, k_mirror: torch.Tensor,
                   v_mirror: torch.Tensor, pos: int, grp: int = 1) -> bool:
    """k, v are [HKV, D]; mirrors are [cap, HKV*grp, D]."""
    if not HAVE_TRITON or not k.is_cuda:
        return False
    HKV, D = k.shape
    base = pos * HKV * grp * D
    grid = (triton.cdiv(HKV * D, 256),)
    _write_kv_kernel[grid](k.reshape(-1), v.reshape(-1),
                           k_mirror.reshape(-1), v_mirror.reshape(-1),
                           base, HKV=HKV, GRP=grp, D=D, BLOCK=256)
    return True


if HAVE_TRITON:
    @triton.jit
    def _mask_kernel(mask_ptr, seq_lens_ptr, cap: tl.constexpr, BLOCK: tl.constexpr):
        """mask[0, :n) = 0, mask[n:] = -inf, with n read from the device tensor."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        n = tl.load(seq_lens_ptr).to(tl.int32)
        val = tl.where(offs < n, 0.0, float("-inf"))
        tl.store(mask_ptr + offs, val.to(tl.bfloat16), mask=offs < cap)

    @triton.jit
    def _write_kv_pos_kernel(k_src, v_src, k_dst, v_dst, seq_lens_ptr,
                             HKV: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        """Copy one token to position seq_lens-1, read from the device tensor."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        n: tl.constexpr = HKV * D
        mask = offs < n
        pos = tl.load(seq_lens_ptr).to(tl.int32) - 1
        base = pos * n
        k = tl.load(k_src + offs, mask=mask)
        v = tl.load(v_src + offs, mask=mask)
        tl.store(k_dst + base + offs, k, mask=mask)
        tl.store(v_dst + base + offs, v, mask=mask)


def update_mask(mask: torch.Tensor, seq_lens: torch.Tensor, cap: int) -> bool:
    if not HAVE_TRITON:
        return False
    grid = (triton.cdiv(cap, 1024),)
    _mask_kernel[grid](mask, seq_lens, cap=cap, BLOCK=1024)
    return True


def write_kv_device_pos(k: torch.Tensor, v: torch.Tensor, k_mirror: torch.Tensor,
                        v_mirror: torch.Tensor, seq_lens: torch.Tensor) -> bool:
    if not HAVE_TRITON or not k.is_cuda:
        return False
    HKV, D = k.shape
    grid = (triton.cdiv(HKV * D, 256),)
    _write_kv_pos_kernel[grid](k.reshape(-1), v.reshape(-1),
                               k_mirror.reshape(-1), v_mirror.reshape(-1),
                               seq_lens, HKV=HKV, D=D, BLOCK=256)
    return True


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _pack_kernel(codes_ptr, out_ptr, n_elem, D: tl.constexpr, BLK: tl.constexpr):
        pid = tl.program_id(0)
        off = pid * BLK + tl.arange(0, BLK)
        mask = off < n_elem
        c = tl.load(codes_ptr + off, mask=mask, other=0).to(tl.int32)
        tl.store(out_ptr + off, c.to(tl.uint8), mask=mask)

    @triton.jit
    def _pack4_kernel(codes_ptr, out_ptr, n_tok, D4: tl.constexpr, BLK: tl.constexpr):
        """codes [n, D] int8 -> packed [n, D/4] uint8, four codes per byte."""
        pid = tl.program_id(0)
        row = pid // D4
        col = pid % D4
        base = row * (D4 * 4) + col * 4
        c0 = tl.load(codes_ptr + base + 0).to(tl.int32)
        c1 = tl.load(codes_ptr + base + 1).to(tl.int32)
        c2 = tl.load(codes_ptr + base + 2).to(tl.int32)
        c3 = tl.load(codes_ptr + base + 3).to(tl.int32)
        tl.store(out_ptr + row * D4 + col,
                 (c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)).to(tl.uint8))

    def pack_codes_fast(codes: torch.Tensor, out: torch.Tensor) -> bool:
        """Write codes into a preallocated packed buffer with one launch."""
        if not codes.is_cuda or codes.dim() != 3:
            return False
        n, H, D = codes.shape
        if D % 4:
            return False
        flat = codes.reshape(n * H, D).contiguous()
        n_tok = n * H
        grid = (n_tok * (D // 4),)
        try:
            _pack4_kernel[grid](flat, out.reshape(n_tok, D // 4), n_tok,
                                D4=D // 4, BLK=1, num_warps=1)
            return True
        except Exception:
            return False
except Exception:                                        # pragma: no cover
    def pack_codes_fast(codes, out):
        return False
