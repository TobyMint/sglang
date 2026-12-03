"""INT2 (KIVI-layout) KV cache pool for SGLang, with the fp16 residual window.

Layout
------
* K: bf16 [size + page_size, head_num, head_dim]
* V: 2-bit packed codes [size + page_size, head_num, head_dim // 4] uint8, with
     one fp32 step and one fp32 zero per (token, head, group of 32 channels).
* V staging: fp16 ring of `resid` slots per request, holding KIVI's residual
     window (the most recent tokens are read from here, uncompressed).

Per-element cost outside the residual window: K 16 bit + V 3 bit = 19 bit vs
32 bit for an fp16 cache; with K also packed (future work) 6 bit = 5.3x.
"""
from __future__ import annotations

from contextlib import nullcontext

import torch

from . import triton_dequant, triton_write

from sglang.srt.mem_cache.memory_pool import GPU_MEMORY_TYPE_KV_CACHE, MHATokenToKVPool

INT2_GROUP = 32
INT2_MAX_CODE = 3


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    d = codes.shape[-1]
    c = codes.reshape(*codes.shape[:-1], d // 4, 4).to(torch.uint8)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).to(torch.uint8)


_UNPACK_LUT: dict = {}


def _lut(device):
    t = _UNPACK_LUT.get(device)
    if t is None:
        rows = [[(b >> 0) & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3] for b in range(256)]
        t = torch.tensor(rows, dtype=torch.float32, device=device)
        _UNPACK_LUT[device] = t
    return t


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """[..., D/4] uint8 -> [..., D] float32 via a 256-entry lookup table."""
    c = _lut(packed.device)[packed.to(torch.int64)]
    return c.reshape(*packed.shape[:-1], packed.shape[-1] * 4)


class MHATokenToKVPoolINT2(MHATokenToKVPool):
    def __init__(self, *args, group: int = INT2_GROUP, resid: int = 128,
                 max_num_reqs: int = 1024, window: int | None = None,
                 head_tokens: int = 0, **kwargs):
        self.group = group
        self.resid = resid
        self.max_num_reqs = max_num_reqs
        # the staging window must hold every not-yet-compressed token of a
        # request: the residual window plus one prefill chunk (compression runs
        # at chunk boundaries), plus one block of slack.
        self.window = window or (resid + 128)
        self.head_tokens = head_tokens
        kwargs.setdefault("enable_alt_stream", False)
        kwargs.setdefault("enable_kv_cache_copy", False)
        super().__init__(*args, **kwargs)
        self.comp_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)
        self._req_slot: dict[int, int] = {}
        self._next_slot = 0

    def slot_for(self, req_pool_idx: int) -> int:
        """Compact staging slot for a request (bounded by max_num_reqs)."""
        slot = self._req_slot.get(req_pool_idx)
        if slot is None:
            slot = self._next_slot % self.max_num_reqs
            self._next_slot += 1
            self._req_slot[req_pool_idx] = slot
        return slot

    def _create_buffers(self):
        m = self.size + self.page_size
        n = self.head_num
        k = self.head_dim
        ng = k // self.group
        n_stage = self.max_num_reqs * self.window
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (torch.cuda.use_mem_pool(self.custom_mem_pool)
                  if self.enable_custom_mem_pool else nullcontext()):
                self.k_buffer = [
                    torch.zeros((m, n, k), dtype=self.dtype, device=self.device)
                    for _ in range(self.layer_num)]
                self.v_buffer = [
                    torch.zeros((m, n, k // 4), dtype=torch.uint8, device=self.device)
                    for _ in range(self.layer_num)]
                self.v_scale = [
                    torch.zeros((m, n, ng), dtype=torch.float16, device=self.device)
                    for _ in range(self.layer_num)]
                self.v_zero = [
                    torch.zeros((m, n, ng), dtype=torch.float16, device=self.device)
                    for _ in range(self.layer_num)]
                # bf16, not fp16: this buffer is a straight copy of the model's
                # values, so it must have the model's exponent range.  fp16 would
                # silently turn |v| > 65504 into inf and denormalise tiny values.
                self.v_head = [
                    torch.zeros((self.head_tokens, n, k), dtype=self.dtype,
                                device=self.device)
                    for _ in range(self.layer_num)
                ]
                self.v_stage = [
                    torch.zeros((n_stage, n, k), dtype=self.dtype, device=self.device)
                    for _ in range(self.layer_num)]

    def _clear_buffers(self):
        del self.k_buffer, self.v_buffer, self.v_scale, self.v_zero, self.v_stage

    def get_kv_size_bytes(self):
        k_bytes = sum(t.numel() * t.element_size() for t in self.k_buffer)
        v_bytes = 0
        for i in range(self.layer_num):
            for t in (self.v_buffer[i], self.v_scale[i], self.v_zero[i], self.v_stage[i]):
                v_bytes += t.numel() * t.element_size()
        return k_bytes, v_bytes

    def _li(self, layer_id: int) -> int:
        return layer_id - self.start_layer

    # -------------------------------------------------------------- staging
    def stage_slots(self, req_pool_idx: int, pos: torch.Tensor) -> torch.Tensor:
        return self.slot_for(req_pool_idx) * self.window + (pos % self.window)

    @torch.no_grad()
    def write_kv(self, layer_id: int, loc: torch.Tensor, k: torch.Tensor,
                 v: torch.Tensor, stage_slot: torch.Tensor, positions=None):
        import os as _os, time as _t
        _d = _os.environ.get("SGLANG_INT2_BREAKDOWN") == "1"
        _t0 = _t.perf_counter()
        li = self._li(layer_id)
        if loc.dtype != torch.int32:
            loc = loc.to(torch.int32)
        self.k_buffer[li][loc] = k.to(self.dtype)
        if _d:
            torch.cuda.synchronize()
            print(f"[bd]   k_put {1e6*(_t.perf_counter()-_t0):.0f}us", flush=True)
            _t0 = _t.perf_counter()
        self.v_stage[li][stage_slot] = v.to(self.dtype)
        if _d:
            torch.cuda.synchronize()
            print(f"[bd]   v_stage_put {1e6*(_t.perf_counter()-_t0):.0f}us", flush=True)
        if self.head_tokens > 0 and positions is not None:
            hm = positions < self.head_tokens
            if bool(hm.any()):
                self.v_head[li][positions[hm]] = v[hm].to(self.dtype)

    @torch.no_grad()
    def write_codes(self, layer_id: int, loc: torch.Tensor, codes: torch.Tensor,
                    step: torch.Tensor, zero: torch.Tensor):
        li = self._li(layer_id)
        # pack on the device: the python version builds four [n,H,D] temporaries
        # per layer, which dominated the prefill's CPU time
        n, H, D = codes.shape
        tmp = self.__dict__.setdefault("_packbuf", {})
        key = (n, H, D, codes.device)
        buf = tmp.get(key)
        if buf is None:
            buf = torch.empty(n, H, D // 4, dtype=torch.uint8, device=codes.device)
            tmp[key] = buf
            if len(tmp) > 4:
                tmp.pop(next(iter(tmp)))
        fast = getattr(triton_write, "pack_codes_fast", None)
        if fast is None:
            try:                                   # the kernel lives with the kernels
                from ..layers.attention.triton_write import pack_codes_fast as fast
            except Exception:
                fast = None
        if fast is None or not fast(codes, buf):
            buf = pack_codes(codes)
        self.v_buffer[li][loc] = buf
        self.v_scale[li][loc] = step.to(self.v_scale[li].dtype)
        self.v_zero[li][loc] = zero.to(self.v_zero[li].dtype)

    # ---- optional bf16 mirror of the value cache (fast decode mode) --------
    def mirror_alloc(self, capacity: int, grp: int = 1):
        """Allocate per-layer bf16 buffers for K and the dequantised V (GQA-expanded)."""
        if getattr(self, "v_mirror", None) is None:
            self.mirror_capacity = capacity
            self.mirror_grp = grp
            # token-major: a decode token is one contiguous 2 kB write
            nh = self.head_num * grp
            self.k_mirror = [
                torch.empty(capacity, nh, self.head_dim,
                            dtype=self.dtype, device=self.device)
                for _ in range(self.layer_num)]
            self.v_mirror = [
                torch.empty(capacity, nh, self.head_dim,
                            dtype=self.dtype, device=self.device)
                for _ in range(self.layer_num)]

    def k_mirror_for(self, layer_id: int):
        return self.k_mirror[self._li(layer_id)]

    def mirror_for(self, layer_id: int):
        return self.v_mirror[self._li(layer_id)]

    @torch.no_grad()
    def mirror_fill(self, layer_id: int, locs: torch.Tensor, stage_slots: torch.Tensor,
                    n_codes: int, n: int, rot_inv=None):
        """Dequantise [0, n) into the head-major mirror, in the original basis."""
        li = self._li(layer_id)
        buf = self.v_mirror[li]
        head = min(self.head_tokens, n_codes)
        grp = getattr(self, "mirror_grp", 1)
        if head:
            buf[:head] = self.v_head[li][:head].repeat_interleave(grp, dim=1)
        if n_codes > head:
            packed = self.v_buffer[li][locs[head:n_codes]]
            step = self.v_scale[li][locs[head:n_codes]]
            zero = self.v_zero[li][locs[head:n_codes]]
            tmp = torch.empty(n_codes - head, self.head_num, self.head_dim,
                              dtype=self.dtype, device=self.device)
            if not triton_dequant.dequant_into(packed, step, zero, tmp, self.group):
                c4 = unpack_codes(packed).view(n_codes - head, self.head_num,
                                               self.head_dim // self.group, self.group)
                tmp[:] = torch.addcmul(zero.float().unsqueeze(-1), c4,
                                       step.float().unsqueeze(-1)
                                       ).reshape(n_codes - head, self.head_num,
                                                 self.head_dim).to(self.dtype)
            buf[head:n_codes] = tmp.repeat_interleave(grp, dim=1)
        if n > n_codes:
            buf[n_codes:n] = self.v_stage[li][stage_slots].repeat_interleave(grp, dim=1)
        if rot_inv is not None:
            # one batched matmul over the KV heads instead of a per-head loop
            head_block = torch.matmul(buf[:n].float(), rot_inv.to(buf.device))
            buf[:n] = head_block.to(buf.dtype)

    @torch.no_grad()
    def mirror_step(self, layer_id: int, pos: int, k: torch.Tensor, v: torch.Tensor,
                    stage_slot: torch.Tensor, with_stage: bool = True,
                    v_rot_for_stage: torch.Tensor | None = None):
        """One decode token: two mirror writes, plus the staging ring when a
        compression is about to consume it."""
        li = self._li(layer_id)
        if not triton_write.write_kv_token(k, v, self.k_mirror[li],
                                           self.v_mirror[li], pos,
                                           getattr(self, "mirror_grp", 1)):
            self.k_mirror[li][pos] = k
            self.v_mirror[li][pos] = v
        if with_stage:
            self.v_stage[li][stage_slot] = (v_rot_for_stage if v_rot_for_stage is not None
                                            else v)

    def get_key_buffer(self, layer_id: int):
        return self.k_buffer[self._li(layer_id)]

    def get_value_buffer(self, layer_id: int):
        raise NotImplementedError("INT2 pool stores packed V; use read_vhat()")

    @torch.no_grad()
    def read_vhat(self, layer_id: int, locs: torch.Tensor, stage_slots: torch.Tensor,
                  n_codes: int) -> torch.Tensor:
        """Dequantise `locs` (all visible positions) into a bf16 [n, H, D] tensor.

        Positions below `n_codes` come from the packed codes (or from the
        protected head buffer); the rest come from the fp16 staging ring.
        """
        li = self._li(layer_id)
        n = locs.numel()
        out = torch.empty(n, self.head_num, self.head_dim, dtype=self.dtype,
                          device=self.device)
        n_codes = max(0, min(int(n_codes), n))
        off = 0
        if self.head_tokens > 0 and n_codes > 0:
            off = min(self.head_tokens, n_codes)
            out[:off] = self.v_head[li][:off].to(self.dtype)
        if n_codes > off:
            nc, H, D, g = n_codes - off, self.head_num, self.head_dim, self.group
            packed = self.v_buffer[li][locs[off:n_codes]]
            step = self.v_scale[li][locs[off:n_codes]]
            zero = self.v_zero[li][locs[off:n_codes]]
            if not triton_dequant.dequant_into(packed, step, zero, out[off:n_codes], g):
                c4 = unpack_codes(packed).view(nc, H, D // g, g)
                out[off:n_codes] = torch.addcmul(zero.float().unsqueeze(-1), c4,
                                                 step.float().unsqueeze(-1)).reshape(nc, H, D).to(self.dtype)
        if n > n_codes:
            m = n - n_codes
            out[n_codes:] = self.v_stage[li][stage_slots[:m]]
        return out

    @torch.no_grad()
    def read_codes(self, layer_id: int, locs: torch.Tensor):
        li = self._li(layer_id)
        return (unpack_codes(self.v_buffer[li][locs]), self.v_scale[li][locs],
                self.v_zero[li][locs], self.v_stage[li])
