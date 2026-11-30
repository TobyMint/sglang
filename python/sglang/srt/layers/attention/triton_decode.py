"""Fused single-request decode kernel for the INT2 value cache.

The bf16 mirrors are laid out by position, so the decode attention reads them
contiguously (no gather).  One launch per layer does three things that previously
cost three dispatches -- appending the new token to the mirrors, the whole
attention over the prefix, and the GQA expansion (handled internally).

  out[hq] = sum_{t<pos} softmax(scale . q[hq] . k[t, kv]) v[t, kv]
            + the new token, folded in from the arguments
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
    def _fused_decode_kernel(q_ptr, km_ptr, vm_ptr, kn_ptr, vn_ptr, out_ptr,
                             n_old, pos,
                             HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                             SCALE: tl.constexpr, BT: tl.constexpr):
        hq = tl.program_id(0)
        grp = HQ // HKV
        kv = hq // grp
        d = tl.arange(0, D)
        q = tl.load(q_ptr + hq * D + d).to(tl.float32)

        # the new token goes into the mirrors for the next step
        if hq < HKV:
            kn = tl.load(kn_ptr + hq * D + d)
            vn = tl.load(vn_ptr + hq * D + d)
            base = pos * (HKV * D) + hq * D + d
            tl.store(km_ptr + base, kn)
            tl.store(vm_ptr + base, vn)

        # the new token is still in registers: score it directly
        kn_h = tl.load(kn_ptr + kv * D + d).to(tl.float32)
        vn_h = tl.load(vn_ptr + kv * D + d).to(tl.float32)
        s_new = tl.sum(q * kn_h, axis=0) * SCALE

        m = s_new
        l = 1.0
        acc = vn_h

        for t0 in range(0, n_old, BT):
            t = t0 + tl.arange(0, BT)
            mask = t < n_old
            off = (t[:, None] * HKV + kv) * D + d[None, :]
            k = tl.load(km_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[None, :] * k, axis=1) * SCALE
            s = tl.where(mask, s, -1e30)
            v = tl.load(vm_ptr + off, mask=mask[:, None], other=0.0).to(tl.float32)
            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new)
            l = l * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m = m_new

        tl.store(out_ptr + hq * D + d, (acc / l).to(tl.bfloat16))




if HAVE_TRITON:
    @triton.jit
    def _fused_int2_kernel(q_ptr, kbuf_ptr, packed_ptr, step_ptr, zero_ptr,
                           stage_ptr, locs_ptr, stg_ptr,
                           kn_ptr, vn_ptr, out_ptr,
                           n_old, comp,
                           HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                           G: tl.constexpr, SCALE: tl.constexpr, BT: tl.constexpr):
        """Decode attention straight from the packed value codes.

        Keys come from the bf16 key pool by physical location (they are 16-bit in
        this configuration); values below ``comp`` are unpacked from two-bit codes
        and dequantised in the kernel, values in [comp, n_old) come from the bf16
        staging ring, and the new token arrives in the arguments.
        """
        hq = tl.program_id(0)
        grp = HQ // HKV
        kv = hq // grp
        d = tl.arange(0, D)
        d4 = tl.arange(0, D // 4)
        dg = tl.arange(0, D // G)
        q = tl.load(q_ptr + hq * D + d).to(tl.float32)

        kn_h = tl.load(kn_ptr + kv * D + d).to(tl.float32)
        vn_h = tl.load(vn_ptr + kv * D + d).to(tl.float32)
        m = tl.sum(q * kn_h, axis=0) * SCALE
        l = 1.0
        acc = vn_h

        for t0 in range(0, n_old, BT):
            t = t0 + tl.arange(0, BT)
            mask = t < n_old
            loc = tl.load(locs_ptr + t, mask=mask, other=0)
            koff = (loc[:, None] * HKV + kv) * D + d[None, :]
            k = tl.load(kbuf_ptr + koff, mask=mask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[None, :] * k, axis=1) * SCALE
            s = tl.where(mask, s, -1e30)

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

            m_new = tl.maximum(m, tl.max(s, axis=0))
            alpha = tl.exp(m - m_new)
            p = tl.exp(s - m_new)
            l = l * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m = m_new

        tl.store(out_ptr + hq * D + d, (acc / l).to(tl.bfloat16))


def fused_decode_int2(q, k_buffer, packed, step, zero, stage_v, locs, stage_slots,
                      k_new, v_new, out, n_old, comp, group, scale,
                      block_t=512, num_warps=8):
    """q [HQ,D]; k_buffer/packed/step/zero indexed by physical slot."""
    HQ, D = q.shape
    HKV = k_buffer.shape[1]
    grid = (HQ,)
    _fused_int2_kernel[grid](
        q, k_buffer, packed, step, zero, stage_v,
        locs.to(torch.int32), stage_slots.to(torch.int32),
        k_new, v_new, out, int(n_old), int(comp),
        HQ=HQ, HKV=HKV, D=D, G=group, SCALE=scale, BT=block_t,
        num_warps=num_warps)
    return out

def fused_decode_step(q: torch.Tensor, k_mirror: torch.Tensor, v_mirror: torch.Tensor,
                      k_new: torch.Tensor, v_new: torch.Tensor, out: torch.Tensor,
                      pos: int, scale: float, block_t: int = 512,
                      num_warps: int = 8) -> bool:
    """q [HQ, D]; mirrors [cap, HKV, D]; k_new/v_new [HKV, D]; out [HQ, D]."""
    if not HAVE_TRITON or not q.is_cuda:
        return False
    HQ, D = q.shape
    HKV = k_mirror.shape[1]
    grid = (HQ,)
    _fused_decode_kernel[grid](q, k_mirror, v_mirror, k_new, v_new, out,
                               pos, pos,
                               HQ=HQ, HKV=HKV, D=D, SCALE=scale, BT=block_t,
                               num_warps=num_warps)
    return True
