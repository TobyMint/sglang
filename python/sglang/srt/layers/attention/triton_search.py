"""Triton kernel for the single-code greedy step of the write-time search.

The PyTorch version launches ~15 kernels per compression block; the search is
launch-bound rather than arithmetic-bound (three independent experiments in
NOTES confirm this), so the whole per-channel greedy is fused here into one
program per (head, channel).

Each program owns one channel (h, d), so it can update r[:, d] in place without
any cross-program communication, which is exactly what the algorithm needs: the
candidates of a channel are scored against the channel's own residual vector and
the single best strictly-decreasing move is applied.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _greedy_kernel(A_c, R, DV, AB2, ACC, H, NQ, N, D, NEG_TOL,
                       BLOCK_Q: tl.constexpr):
        pid = tl.program_id(0)
        h = pid // D
        d = pid % D
        q = tl.arange(0, BLOCK_Q)
        qmask = q < NQ
        base_A = A_c + h * NQ * N
        base_R = R + h * NQ * D
        base_DV = DV + h * N * D
        for _ in range(1):
            best = 0.0
            best_c = -1
            best_delta = 0.0
            for c in range(0, N):
                a = tl.load(base_A + q * N + c, mask=qmask, other=0.0)
                rr = tl.load(base_R + q * D + d, mask=qmask, other=0.0)
                g = tl.sum(a * rr, axis=0)
                dv = tl.load(base_DV + c * D + d)
                ab2 = tl.load(AB2 + h * N + c)
                dl = 2.0 * dv * g + dv * dv * ab2
                take = dl < best
                best = tl.where(take, dl, best)
                best_c = tl.where(take, c, best_c)
                best_delta = tl.where(take, dv, best_delta)
            if best_c >= 0:
                a_best = tl.load(base_A + q * N + best_c, mask=qmask, other=0.0)
                cur = tl.load(base_R + q * D + d, mask=qmask, other=0.0)
                tl.store(base_R + q * D + d, cur + a_best * best_delta, mask=qmask)
            tl.store(ACC + pid, best_c)


def greedy_singles_inplace(A_c: torch.Tensor, r: torch.Tensor, dv: torch.Tensor,
                           ab2: torch.Tensor, acc_c: torch.Tensor) -> bool:
    """Fused single-code greedy.  Updates r in place and fills `acc_c` [H,D] with
    the accepted candidate index per channel (-1 when nothing was accepted)."""
    if not HAVE_TRITON or not r.is_cuda:
        return False
    H, nq, n = A_c.shape
    D = r.shape[2]
    if dv.shape != (H, n, D) or ab2.shape != (H, n) or acc_c.shape != (H, D):
        return False
    nq_pow2 = 1 << (nq - 1).bit_length()
    if nq_pow2 > 1024:
        return False
    grid = (H * D,)
    try:
        _greedy_kernel[grid](A_c.contiguous(), r, dv.contiguous(), ab2.contiguous(),
                             acc_c, H, nq, n, D, 0.0, BLOCK_Q=nq_pow2, num_warps=4)
        return True
    except Exception:  # pragma: no cover
        return False


if HAVE_TRITON:
    @triton.jit
    def _quant_kernel(V, CODES, STEP, VHAT, ALT, H, N, D, NG, EPS, SH, T0, TV,
                      G: tl.constexpr, BITS_MAX: tl.constexpr):
        pid = tl.program_id(0)
        g = pid % NG
        t = (pid // NG) % N
        h = pid // (NG * N)
        off = tl.arange(0, G)
        # V is a compact [H, n, D] block; the outputs live in the full state
        v = tl.load(V + (h * N + t) * D + g * G + off)
        base = h * SH + (T0 + t) * D + g * G
        mn = tl.min(v, axis=0) - EPS
        mx = tl.max(v, axis=0) + EPS
        scale = BITS_MAX / (mx - mn)
        # match the PyTorch path: scale and zero are rounded to fp16
        scale = scale.to(tl.float16).to(tl.float32)
        mn = mn.to(tl.float16).to(tl.float32)
        q = tl.extra.cuda.libdevice.round((v - mn) * scale)
        q = tl.minimum(tl.maximum(q, 0.0), BITS_MAX)
        step = 1.0 / scale
        vhat = q * step + mn
        diff = v - vhat
        alt = q + tl.where(diff > 0, 1.0, tl.where(diff < 0, -1.0, 0.0))
        alt = tl.minimum(tl.maximum(alt, 0.0), BITS_MAX)
        tl.store(CODES + base + off, q.to(tl.int8))
        tl.store(STEP + base + off, step)
        tl.store(VHAT + base + off, vhat)
        tl.store(ALT + base + off, alt.to(tl.int8))


def quantize_block_inplace(v: torch.Tensor, st, group: int, bits: int, t0: int = 0) -> bool:
    """Vectorised KIVI quantiser: writes codes/step/vhat/alt of `st` in place.

    v: [H, n, D] of the block; st holds the same-shaped slices to fill.
    """
    if not HAVE_TRITON or not v.is_cuda:
        return False
    H, n, D = v.shape
    ng = D // group
    if D % group or not (bits == 2):
        return False
    grid = (H * n * ng,)
    if st.codes.stride(0) != st.codes.stride(1) * st.codes.shape[1]:
        return False
    sh = st.codes.stride(0)
    try:
        _quant_kernel[grid](v.contiguous(), st.codes, st.step, st.vhat, st.alt,
                            H, n, D, ng, 1e-6, sh, t0, st.codes.shape[1],
                            G=group, BITS_MAX=float(2 ** bits - 1), num_warps=1)
        return True
    except Exception:  # pragma: no cover
        return False


def quantize_block_inplace_arrays(v: torch.Tensor, codes: torch.Tensor,
                                  step: torch.Tensor, vhat: torch.Tensor,
                                  alt: torch.Tensor, group: int, bits: int) -> bool:
    """Quantise a compact [n, H, D] block into the given buffers (one launch)."""
    if not HAVE_TRITON or not v.is_cuda or bits != 2:
        return False
    n, H, D = v.shape
    ng = D // group
    if D % group or codes.shape != v.shape or step.shape != v.shape:
        return False
    grid = (n * H * ng,)
    try:
        _quant_kernel[grid](v.contiguous(), codes, step, vhat, alt,
                            n, H, D, ng, 1e-6, H * D, 0, D,
                            G=group, BITS_MAX=3.0, num_warps=1)
        return True
    except Exception:  # pragma: no cover
        return False
