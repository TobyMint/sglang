"""Split-K decode attention that reads the 2-bit value codes directly.

Why this exists: the first kernel used one program per query head (32 programs
for 82 SMs) and each program re-read the whole K/V of its head, so four heads
sharing a KV head read the same 2 MB four times.  At 4k a layer moves 8.4 MB of
K through 6 MB of L2, so those re-reads go to DRAM: 33.6 MB per layer instead of
8.4.

This kernel instead launches one program per (chunk, KV head) -- 10 x 8 = 80
programs on a 3090 -- and keeps the four query heads of the GQA group in the
same program, so every byte of K and V is read once.  Partials are combined by
a second tiny kernel.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                    # pragma: no cover
    HAVE_TRITON = False


if HAVE_TRITON:
    @triton.jit
    def _int2_split_kernel(q_ptr, kbuf_ptr, packed_ptr, step_ptr, zero_ptr,
                           stage_ptr, locs_ptr, stg_ptr,
                           acc_ptr, ml_ptr,
                           kn_ptr, vn_ptr,
                           n_old, comp, per_chunk,
                           HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                           G: tl.constexpr, GQ: tl.constexpr,
                           SCALE: tl.constexpr, BT: tl.constexpr,
                           NSPLIT: tl.constexpr, PAD: tl.constexpr):
        chunk = tl.program_id(0)
        kv = tl.program_id(1)
        g = tl.arange(0, PAD)                       # padded query-head axis
        gp = g < GQ
        d = tl.arange(0, D)
        d4 = tl.arange(0, D // 4)
        dg = tl.arange(0, D // G)

        # this program's query heads: hq = kv*GQ + g
        # exp2-based softmax: fold log2(e) * scale into q, so the temperature matches
        q = tl.load(q_ptr + (kv * GQ + g)[:, None] * D + d[None, :],
                    mask=gp[:, None], other=0.0).to(tl.float16) * (SCALE * 1.4426950408889634)

        t_lo = chunk * per_chunk
        t_hi = tl.minimum(t_lo + per_chunk, n_old)

        m = tl.full((PAD,), -1e30, tl.float32)
        l = tl.zeros((PAD,), tl.float32)
        acc = tl.zeros((PAD, D), tl.float32)

        for t0 in range(t_lo, t_hi, BT):
            t = t0 + tl.arange(0, BT)
            mask = t < t_hi
            loc = tl.load(locs_ptr + t, mask=mask, other=0)

            koff = (loc[:, None] * HKV + kv) * D + d[None, :]
            k = tl.load(kbuf_ptr + koff, mask=mask[:, None], other=0.0).to(tl.float16)
            s = tl.dot(q, tl.trans(k))                   # [PAD, BT], already scaled
            s = tl.where(mask[None, :], s, -1e30)

            is_code = (t < comp) & mask
            boff = (loc[:, None] * HKV + kv) * (D // 4) + d4[None, :]
            byte = tl.load(packed_ptr + boff, mask=is_code[:, None], other=0).to(tl.int32)
            code = (byte[:, :, None] >> (2 * tl.arange(0, 4))[None, None, :]) & 3
            code = tl.reshape(code, (BT, D)).to(tl.float16)
            soff = (loc[:, None] * HKV + kv) * (D // G) + dg[None, :]
            st = tl.load(step_ptr + soff, mask=is_code[:, None], other=0.0)
            ze = tl.load(zero_ptr + soff, mask=is_code[:, None], other=0.0)
            st = tl.reshape(tl.broadcast_to(st[:, :, None], (BT, D // G, G)), (BT, D))
            ze = tl.reshape(tl.broadcast_to(ze[:, :, None], (BT, D // G, G)), (BT, D))
            v_code = code * st + ze

            slot = tl.load(stg_ptr + (t - comp), mask=mask & (~is_code), other=0)
            voff = (slot[:, None] * HKV + kv) * D + d[None, :]
            v_win = tl.load(stage_ptr + voff, mask=(mask & (~is_code))[:, None],
                            other=0.0).to(tl.float16)
            v = tl.where(is_code[:, None], v_code, v_win)

            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee")
            m = m_new

        if chunk == NSPLIT - 1:                     # the token being generated
            kn = tl.load(kn_ptr + kv * D + d).to(tl.float16)
            vn = tl.load(vn_ptr + kv * D + d).to(tl.float16).to(tl.float32)
            s1 = tl.sum(q * kn[None, :], axis=1)    # [PAD] in log2 units
            m_new = tl.maximum(m, s1)
            alpha = tl.exp2(m - m_new)
            p1 = tl.exp2(s1 - m_new)
            l = l * alpha + p1
            acc = acc * alpha[:, None] + p1[:, None] * vn[None, :]
            m = m_new

        base = (chunk * HKV + kv) * PAD
        tl.store(acc_ptr + (base + g)[:, None] * D + d[None, :], acc, mask=gp[:, None])
        tl.store(ml_ptr + (base + g) * 2 + 0, m, mask=gp)
        tl.store(ml_ptr + (base + g) * 2 + 1, l, mask=gp)

    @triton.jit
    def _int2_combine_kernel(acc_ptr, ml_ptr, out_ptr, n_old,
                             HKV: tl.constexpr, D: tl.constexpr, GQ: tl.constexpr,
                             NSPLIT: tl.constexpr, PAD: tl.constexpr):
        kv = tl.program_id(0)
        i = tl.program_id(1)                        # index inside the GQA group
        g = tl.arange(0, PAD)
        d = tl.arange(0, D)

        m = tl.full((PAD,), -1e30, tl.float32)
        for c in range(NSPLIT):
            base = (c * HKV + kv) * PAD
            mm = tl.load(ml_ptr + (base + g) * 2 + 0)
            m = tl.maximum(m, mm)
        l = tl.zeros((PAD,), tl.float32)
        acc = tl.zeros((PAD, D), tl.float32)
        for c in range(NSPLIT):
            base = (c * HKV + kv) * PAD
            mm = tl.load(ml_ptr + (base + g) * 2 + 0)
            ll = tl.load(ml_ptr + (base + g) * 2 + 1)
            w = tl.exp2(mm - m)
            a = tl.load(acc_ptr + (base + g)[:, None] * D + d[None, :])
            acc += a * w[:, None]
            l += ll * w
        o = acc / l[:, None]
        row = tl.sum(tl.where((g == i)[:, None], o, 0.0), axis=0)   # [D]
        tl.store(out_ptr + (kv * GQ + i) * D + d, row)


def fused_decode_int2_split(q, k_buffer, packed, step, zero, stage_v, locs,
                            stage_slots, k_new, v_new, out, n_old, comp,
                            group, scale, block_t=64, splits=10, num_warps=8,
                            scratch=None):
    """q [HQ,D]; returns out [HQ,D].  One program per (chunk, KV head)."""
    HQ, D = q.shape
    HKV = k_buffer.shape[1]
    GQ = HQ // HKV
    PAD = 16 if GQ <= 16 else GQ
    if scratch is None:
        scratch = {}
    key = (splits, HKV, D, PAD, q.device)
    buf = scratch.get(key)
    if buf is None:
        buf = (torch.empty(splits * HKV * PAD, D, device=q.device, dtype=torch.float32),
               torch.empty(splits * HKV * PAD * 2, device=q.device, dtype=torch.float32))
        scratch[key] = buf
    acc_buf, ml_buf = buf
    per_chunk = (n_old + splits - 1) // splits
    _int2_split_kernel[(splits, HKV)](
        q, k_buffer, packed, step, zero, stage_v,
        locs.to(torch.int32), stage_slots.to(torch.int32),
        acc_buf, ml_buf, k_new, v_new, int(n_old), int(comp), int(per_chunk),
        HQ=HQ, HKV=HKV, D=D, G=group, GQ=GQ, SCALE=scale,
        BT=block_t, NSPLIT=splits, PAD=PAD, num_warps=num_warps)
    total = acc_buf.size(0)
    _int2_combine_kernel[(HKV, GQ)](
        acc_buf, ml_buf, out, int(n_old),
        HKV=HKV, D=D, GQ=GQ, NSPLIT=splits, PAD=PAD, num_warps=4)
    return out, scratch
