"""One-launch decode: store the new token, read the cache, attend, rotate, combine.

Round 1 showed the decode step at batch 1 is bound by the number of launches,
not by arithmetic: 36 layers x (rotate in, write kv, kernel, rotate out) is four
dispatches per layer, and the attention body itself is only 2.4 ms of a 30 ms
token.  This kernel puts the whole layer in one launch:

  * chunk 0 of each KV head stores the new token's K and (rotated) V;
  * every (chunk, KV head) program scans its slice of the cache;
  * the last program of each KV head (atomic counter) reduces the partials,
    rotates the output back and writes it.

The split-K combine therefore costs one atomic and no extra launch.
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
    def _int2_fused_kernel(q_ptr, kbuf_ptr, packed_ptr, step_ptr, zero_ptr,
                           stage_ptr, locs_ptr, stg_ptr,
                           knew_ptr, vnew_ptr, h_ptr, ring_new_ptr,
                           acc_ptr, ml_ptr, done_ptr, out_ptr,
                           n_old, comp, per_chunk,
                           HKV: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
                           GQ: tl.constexpr, SCALE: tl.constexpr,
                           BT: tl.constexpr, NSPLIT: tl.constexpr,
                           PAD: tl.constexpr, ROT: tl.constexpr):
        chunk = tl.program_id(0)
        kv = tl.program_id(1)
        g = tl.arange(0, PAD)
        gp = g < GQ
        d = tl.arange(0, D)
        d4 = tl.arange(0, D // 4)
        dg = tl.arange(0, D // G)

        # ---- store the new token (its K, and its V after rotation) ----
        if chunk == 0:
            kn = tl.load(knew_ptr + kv * D + d)
            vn = tl.load(vnew_ptr + kv * D + d).to(tl.float32)
            if ROT:
                h = tl.load(h_ptr + d[:, None] * D + d[None, :]).to(tl.float32)
                vn = tl.sum(vn[None, :] * h, axis=1)
            slot_k = tl.load(locs_ptr + n_old)
            tl.store(kbuf_ptr + (slot_k * HKV + kv) * D + d, kn)
            slot_v = tl.load(ring_new_ptr)                        # ring slot for this token
            tl.store(stage_ptr + (slot_v * HKV + kv) * D + d, vn.to(tl.bfloat16))

        # exp2 softmax: fold log2(e) * scale into q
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
            s = tl.dot(q, tl.trans(k))
            s = tl.where(mask[None, :], s, -1e30)

            is_code = (t < comp) & mask
            boff = (loc[:, None] * HKV + kv) * (D // 4) + d4[None, :]
            byte = tl.load(packed_ptr + boff, mask=is_code[:, None], other=0).to(tl.int32)
            code = (byte[:, :, None] >> (2 * tl.arange(0, 4))[None, None, :]) & 3
            code = tl.reshape(code, (BT, D)).to(tl.float32)
            soff = (loc[:, None] * HKV + kv) * (D // G) + dg[None, :]
            st = tl.load(step_ptr + soff, mask=is_code[:, None], other=0.0)
            ze = tl.load(zero_ptr + soff, mask=is_code[:, None], other=0.0)
            st = tl.reshape(tl.broadcast_to(st[:, :, None], (BT, D // G, G)), (BT, D))
            ze = tl.reshape(tl.broadcast_to(ze[:, :, None], (BT, D // G, G)), (BT, D))
            v_code = code * st + ze

            slot = tl.load(stg_ptr + (t - comp), mask=mask & (~is_code), other=0)
            voff = (slot[:, None] * HKV + kv) * D + d[None, :]
            v_win = tl.load(stage_ptr + voff, mask=(mask & (~is_code))[:, None],
                            other=0.0).to(tl.float32)
            v = tl.where(is_code[:, None], v_code, v_win)

            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.exp2(m - m_new)
            p = tl.exp2(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v)
            m = m_new

        if chunk == NSPLIT - 1:                       # the token being generated
            kn2 = tl.load(knew_ptr + kv * D + d).to(tl.float16)
            vn2 = tl.load(vnew_ptr + kv * D + d).to(tl.float32)
            if ROT:
                h2 = tl.load(h_ptr + d[:, None] * D + d[None, :]).to(tl.float32)
                vn2 = tl.sum(vn2[None, :] * h2, axis=1)
            s1 = tl.sum(q * kn2[None, :], axis=1)
            m_new = tl.maximum(m, s1)
            alpha = tl.exp2(m - m_new)
            p1 = tl.exp2(s1 - m_new)
            l = l * alpha + p1
            acc = acc * alpha[:, None] + p1[:, None] * vn2[None, :]
            m = m_new

        base = (chunk * HKV + kv) * PAD
        tl.store(acc_ptr + (base + g)[:, None] * D + d[None, :], acc, mask=gp[:, None])
        tl.store(ml_ptr + (base + g) * 2 + 0, m, mask=gp)
        tl.store(ml_ptr + (base + g) * 2 + 1, l, mask=gp)

        # ---- the last program of this KV head reduces and writes the output ----
        prev = tl.atomic_add(done_ptr + kv, 1)
        if prev == NSPLIT - 1:
            tl.store(done_ptr + kv, 0)
            mm = tl.full((PAD,), -1e30, tl.float32)
            for c in range(NSPLIT):
                b2 = (c * HKV + kv) * PAD
                mm = tl.maximum(mm, tl.load(ml_ptr + (b2 + g) * 2 + 0))
            ll = tl.zeros((PAD,), tl.float32)
            aa = tl.zeros((PAD, D), tl.float32)
            for c in range(NSPLIT):
                b2 = (c * HKV + kv) * PAD
                m2 = tl.load(ml_ptr + (b2 + g) * 2 + 0)
                l2 = tl.load(ml_ptr + (b2 + g) * 2 + 1)
                w = tl.exp2(m2 - mm)
                a2 = tl.load(acc_ptr + (b2 + g)[:, None] * D + d[None, :])
                aa += a2 * w[:, None]
                ll += l2 * w
            o = aa / ll[:, None]
            if ROT:
                h3 = tl.load(h_ptr + d[:, None] * D + d[None, :]).to(tl.float16)
                o = tl.dot(o.to(tl.float16), h3).to(tl.float32)
            for i in tl.static_range(0, 16):
                if i < GQ:
                    row = tl.sum(tl.where((g == i)[:, None], o, 0.0), axis=0)
                    tl.store(out_ptr + (kv * GQ + i) * D + d, row.to(tl.bfloat16))


def fused_decode_int2_oneday(q, k_buffer, packed, step, zero, stage_v, locs,
                             stage_slots, k_new, v_new, out, n_old, comp,
                             group, scale, hadamard=None, block_t=32, splits=10,
                             num_warps=4, scratch=None, ring_new_slot=None):
    """q [HQ,D]; locs/stage_slots are int32 [sl]; returns (out, scratch)."""
    HQ, D = q.shape
    HKV = k_buffer.shape[1]
    GQ = HQ // HKV
    PAD = 16
    key = (splits, HKV, D, PAD, q.device)
    buf = scratch if scratch is not None else {}
    slot = buf.get(key)
    if slot is None:
        slot = (torch.empty(splits * HKV * PAD, D, device=q.device, dtype=torch.float32),
                torch.empty(splits * HKV * PAD * 2, device=q.device, dtype=torch.float32),
                torch.zeros(HKV, device=q.device, dtype=torch.int32))
        buf[key] = slot
    acc_buf, ml_buf, done_buf = slot
    per_chunk = (n_old + splits - 1) // splits
    h = hadamard if hadamard is not None else q.new_zeros(1)
    if ring_new_slot is None:
        ring_new_slot = stage_slots[n_old:n_old + 1]
    _int2_fused_kernel[(splits, HKV)](
        q, k_buffer, packed, step, zero, stage_v,
        locs.to(torch.int32), stage_slots.to(torch.int32),
        k_new, v_new, h, ring_new_slot,
        acc_buf, ml_buf, done_buf, out,
        int(n_old), int(comp), int(per_chunk),
        HKV=HKV, D=D, G=group, GQ=GQ, SCALE=scale,
        BT=block_t, NSPLIT=splits, PAD=PAD,
        ROT=(hadamard is not None), num_warps=num_warps)
    return out, buf
