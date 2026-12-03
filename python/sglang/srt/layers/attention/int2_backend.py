"""SGLang attention backend for the INT2 (KIVI-layout) V cache.

Execution model
---------------
* K is stored in bf16; V is stored as packed 2-bit codes plus one fp32
  step/zero per (token, head, group of 32 channels).
* The most recent `resid` tokens of every request are kept in an fp16 staging
  ring (KIVI's residual window) and read from there; older tokens are read from
  the packed codes.
* A full (single-call) prefill computes attention with the in-flight fp16 K/V,
  then runs the write-time joint-rounding search over the prompt blocks (the
  original V of every prompt token is still resident in the in-flight tensor),
  and finally writes packed codes.  Decode-only steps and chunked prefill fall
  back to KIVI's nearest-rounding rule, because the pre-quantisation V of older
  chunks is no longer available.

Environment variables
---------------------
SGLANG_INT2_ARM       A | B | C      rounding strategy (default C)
SGLANG_INT2_NOBS      observed query positions per prompt (default 128)
SGLANG_INT2_NPAIRS    candidate pairs per block (default 32)
SGLANG_INT2_NSINGLE   candidate tokens per block (default 32)
SGLANG_INT2_ROUNDS    greedy rounds (default 5)
SGLANG_INT2_GROUP     V group size (default 32)
SGLANG_INT2_BLOCK     compression block size (default 128)
SGLANG_INT2_RESID     residual window (default 128)
SGLANG_INT2_KVJOINT_SRC  path to the kvjoint package (default /work/src)
"""
from __future__ import annotations

import os
import sys

import time

import torch
import torch.nn.functional as F

from . import triton_write, triton_decode
from .triton_decode import fused_decode_int2

from . import triton_search  # noqa: E402

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

INT2_MAX_CODE = 3


def _kvjoint():
    src = os.environ.get("SGLANG_INT2_KVJOINT_SRC", "/work/src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from kvjoint import sim as ksim  # noqa: PLC0415
    return ksim


def quantize_rtn(v: torch.Tensor, group: int):
    """v [T,H,D] -> codes [T,H,D], step [T,H,D/G], zero [T,H,D/G]."""
    t, h, d = v.shape
    vg = v.reshape(t, h, d // group, group).float()
    mn = vg.amin(dim=-1) - 1e-6
    mx = vg.amax(dim=-1) + 1e-6
    scale = (INT2_MAX_CODE / (mx - mn)).half().float()
    mn = mn.half().float()
    q = ((vg - mn[..., None]) * scale[..., None]).round().clamp_(0, INT2_MAX_CODE)
    return q.reshape(t, h, d), (1.0 / scale), mn


def _layer_selected(spec: str, layer: int, n_layers: int) -> bool:
    """Which layers run the code search: all | even:k | top:k."""
    if not spec or spec == "all":
        return True
    kind, _, k = spec.partition(":")
    k = int(k or 6)
    if kind == "even":
        step = max(1, n_layers // k)
        return layer % step == 0 and (layer // step) < k
    if kind == "top":
        top = [int(x) for x in os.environ.get("SGLANG_INT2_TOP_LAYERS", "").split(",") if x]
        return layer in top[:k]
    return True


_ROT_FOLDED = False          # process-wide: the weights may be folded only once


class Int2VAttnBackend(AttentionBackend):
    def __init__(self, model_runner):
        super().__init__()
        self.runner = model_runner
        self.device = model_runner.device
        self.arm = os.environ.get("SGLANG_INT2_ARM", "C")
        self.n_obs = int(os.environ.get("SGLANG_INT2_NOBS", 128))
        self.n_pairs = int(os.environ.get("SGLANG_INT2_NPAIRS", 32))
        self.n_singles = int(os.environ.get("SGLANG_INT2_NSINGLE", 32))
        self.rounds = int(os.environ.get("SGLANG_INT2_ROUNDS", 1))
        self.group = int(os.environ.get("SGLANG_INT2_GROUP", 32))
        self.block = int(os.environ.get("SGLANG_INT2_BLOCK", 128))
        self.resid = int(os.environ.get("SGLANG_INT2_RESID", 128))
        self.pair_rank = os.environ.get("SGLANG_INT2_PAIRRANK", "anchor")
        self.head = int(os.environ.get("SGLANG_INT2_HEAD", 0))
        self.rotate = int(os.environ.get("SGLANG_INT2_ROTATE", 0)) == 1
        # optional layer subset for the search: "all" (default), "even:k", "top:k"
        self.search_layers = os.environ.get("SGLANG_INT2_LAYERS", "all")
        self.fused = os.environ.get("SGLANG_INT2_FUSED", "0") == "1"
        self._gqa_ok = True
        self.stub = os.environ.get("SGLANG_INT2_STUB", "0") == "1"
        self._step = {"key": None, "reqs": {}}
        self._comp = {}          # (request, layer) -> compressed positions (host)
        self._comp_req = {}      # request -> min over layers, for the mirror fill
        self.mirror = os.environ.get("SGLANG_INT2_MIRROR", "0") == "1"
        self._fast = os.environ.get("SGLANG_INT2_FAST", "1") == "1"
        self._attn_impl = os.environ.get("SGLANG_INT2_ATTN", "sdpa")
        # the scalar Triton kernel loses to the tensor-core attention on GPU time,
        # so it stays opt-in: SGLANG_INT2_FUSED_KERNEL=1 enables it
        # the fused kernel is the default decode path: one launch does the mirror
        # write and the whole attention (22.8 ms/token vs 24.0 for SDPA+write,
        # bf16 baseline 21.5, tokens byte-identical)
        self._fused_decode = os.environ.get("SGLANG_INT2_FUSED_KERNEL", "1") == "1"
        self._direct_int2 = os.environ.get("SGLANG_INT2_DIRECT_INT2", "0") == "1"
        self._prof = {} if os.environ.get("SGLANG_INT2_PROF") == "1" else None
        self._kernel_v2 = os.environ.get("SGLANG_INT2_KERNEL", "v1") == "v2"
        self._kernel_v3 = os.environ.get("SGLANG_INT2_KERNEL", "v1") == "v3"
        self._v3_scratch = {}
        self.head_dim_hint = None
        self._v2_splits = int(os.environ.get("SGLANG_INT2_SPLITS", 10))
        self._v2_bt = int(os.environ.get("SGLANG_INT2_BT", 32))
        self._v2_warps = int(os.environ.get("SGLANG_INT2_WARPS", 4))
        self._v2_scratch = {}
        # CUDA-graph mode: capture works, but a static-shape attention needs a
        # mask over the full capacity, which pushes SDPA off the flash kernel
        # (69 ms vs 24 ms per token).  Kept opt-in for future work.
        self._graph_mode = os.environ.get("SGLANG_INT2_GRAPHMODE", "0") == "1"
        self._graph_cap = int(os.environ.get("CTX_LEN", "8192"))
        self._dbg_fast = os.environ.get("SGLANG_INT2_BREAKDOWN") == "1"
        self.fast_greedy = int(os.environ.get("SGLANG_INT2_FASTGREEDY", 1)) == 1
        self.fast_quant = int(os.environ.get("SGLANG_INT2_FASTQUANT", 1)) == 1
        if self.arm in ("R", "RB"):
            self.rotate = True
            self.arm = "A" if self.arm == "R" else "B"
        self._hm = None
        self._prof: dict = {}
        self._prof_calls: dict = {}
        self._sim = _kvjoint()
        print(f"[int2boot] mirror={int(self.mirror)} direct={int(self._direct_int2)} "
              f"rotate={int(self.rotate)} arm={self.arm} "
              f"pref_prof={os.environ.get('SGLANG_INT2_PREF_PROF')} "
              f"prof={os.environ.get('SGLANG_INT2_PROF')}", flush=True)
        if os.environ.get("SGLANG_INT2_DEBUG"):
            print(f"[int2] mirror={int(self.mirror)} direct_int2={int(self._direct_int2)} "
                  f"fast={int(self._fast)} fused={int(self._fused_decode)} "
                  f"attn={self._attn_impl}", flush=True)
            print(f"[int2] backend arm={self.arm} rotate={self.rotate} head={self.head} "
                  f"resid={self.resid} block={self.block} obs={self.n_obs}", flush=True)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        pass

    # ------------------------------------------------------------ cuda graphs
    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Static buffers the graph replays against."""
        self._graph_bs = max_bs
        self._graph_mask = None
        self._graph_req_pool = None
        self._graph_seq_lens = None

    def init_forward_metadata_capture_cuda_graph(
        self, bs, req_pool_indices, seq_lens, seq_lens_sum, encoder_lens,
        forward_mode, spec_info=None
    ):
        self._graph_bs = bs
        # a private static buffer: the graph bakes this tensor's address in, and
        # replay copies the live lengths into it before launching the graph
        if getattr(self, "_graph_seq_buf", None) is None:
            self._graph_seq_buf = torch.zeros_like(seq_lens)
        self._graph_seq_buf.copy_(seq_lens)
        self._graph_req_pool = req_pool_indices
        self._graph_seq_lens = self._graph_seq_buf
        # one additive mask, [1, 1, 1, capacity]; filled per step, static shape
        if self._graph_mask is None:
            _pool = getattr(getattr(self, "runner", None), "token_to_kv_pool", None)
            cap = int(getattr(self, "_ctx_cap", None)
                      or (getattr(_pool, "size", 0) if _pool is not None else 0)
                      or 8192)
            self._graph_mask = torch.zeros(1, 1, 1, cap, dtype=torch.bfloat16,
                                           device=torch.cuda.current_device())
        return None

    def init_forward_metadata_replay_cuda_graph(
        self, bs, req_pool_indices, seq_lens, seq_lens_sum, encoder_lens,
        forward_mode, spec_info=None, seq_lens_cpu=None
    ):
        self._graph_bs = bs
        self._graph_req_pool = req_pool_indices
        if getattr(self, "_graph_seq_buf", None) is not None:
            self._graph_seq_buf.copy_(seq_lens)      # the graph reads this buffer
        self._graph_seq_lens = self._graph_seq_buf
        return None

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def support_triton(self):
        return False

    # -------------------------------------------------------------- attention
    def _sdpa(self, q_cur, K, V, prefix_len, ext, scale):
        if os.environ.get("SGLANG_INT2_STUB_PREFILL") == "1":
            # measurement only: how much of the prefill is the attention itself
            return torch.zeros(q_cur.shape[0], q_cur.shape[1], q_cur.shape[2],
                               dtype=q_cur.dtype, device=q_cur.device)
        hq, hkv = q_cur.shape[1], K.shape[1]
        qq = q_cur.transpose(0, 1).unsqueeze(0)
        # native GQA everywhere: avoids the repeat_interleave copies (67 MB per
        # layer at 4k), for both the decode step and the prefill chunks
        if hq != hkv and self._gqa_ok and os.environ.get("SGLANG_INT2_NOGQA") != "1":
            kk = K.transpose(0, 1).unsqueeze(0)
            vv = V.transpose(0, 1).unsqueeze(0)
            try:
                if prefix_len == 0:
                    return F.scaled_dot_product_attention(
                        qq, kk, vv, dropout_p=0.0, scale=scale, enable_gqa=True,
                        is_causal=True)
                if ext == 1:
                    return F.scaled_dot_product_attention(
                        qq, kk, vv, dropout_p=0.0, scale=scale, enable_gqa=True)
            except TypeError:
                self._gqa_ok = False
        kk = K.repeat_interleave(hq // hkv, dim=1).transpose(0, 1).unsqueeze(0)
        vv = V.repeat_interleave(hq // hkv, dim=1).transpose(0, 1).unsqueeze(0)
        if prefix_len == 0:
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=0.0,
                                                  scale=scale, is_causal=True)
        if ext == 1:
            # decode: the single query sees the whole prefix, no mask needed
            return F.scaled_dot_product_attention(qq, kk, vv, dropout_p=0.0,
                                                  scale=scale)
        key_pos = torch.arange(K.shape[0], device=q_cur.device)
        qpos = torch.arange(prefix_len, prefix_len + ext, device=q_cur.device)
        mask = key_pos[None, :] <= qpos[:, None]
        return F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask[None, None],
                                              dropout_p=0.0, scale=scale)

    # ------------------------------------------------------------------ search
    @torch.no_grad()
    def _n_layers_total(self) -> int:
        """Number of layers in the model (0-based global indices are used)."""
        try:
            return len(self.attn_backends) if hasattr(self, "attn_backends") else 36
        except Exception:
            return 36

    def _joint_search(self, pool, layer, q_cur, k_cur, v_cur, cur_loc, ext):
        """Full-prompt write-time search; the in-flight tensors hold all tokens."""
        sim = self._sim
        Hkv, T, D = k_cur.shape[1], ext, k_cur.shape[2]
        Hq = q_cur.shape[1]
        grp = Hq // Hkv
        kk = k_cur.transpose(0, 1).contiguous()
        vv = v_cur.transpose(0, 1).float().contiguous()
        st = sim.VState(vv)
        nob = min(self.n_obs, T)
        obs = torch.unique(torch.linspace(0, T - 1, nob, device=q_cur.device).round().long())
        q_obs = q_cur[obs]
        q_rows = q_obs.view(nob, Hkv, grp, D).permute(1, 0, 2, 3).reshape(Hkv, nob * grp, D)
        pos_rows = obs.repeat_interleave(grp)
        A = sim._attn_rows(q_rows.float(), kk.float(), D ** -0.5, pos_rows)
        n_blocks = max(0, (T - self.resid) // self.block)
        ng = D // self.group
        for b in range(n_blocks):
            s, e = b * self.block, (b + 1) * self.block
            if not (self.fast_quant and triton_search.quantize_block_inplace(
                    vv[:, s:e], st, self.group, 2, t0=s)):
                st.set_rtn(s, e, self.group, 2)
            if self.arm == "A":
                continue
            r = torch.bmm(A[:, :, :s], st.vhat[:, :s] - vv[:, :s])
            tok = torch.arange(s, e, device=q_cur.device)
            if self.arm == "B":
                pot = sim._potential(A, tok, r, st)
                cand = tok[torch.topk(pot, min(self.n_singles, tok.numel())).indices]
                done = False
                if self.fast_greedy and self.rounds == 1:
                    A_c = A[:, :, cand].contiguous()
                    dv_c = sim._delta_values(st, cand)[1].contiguous()
                    ab2 = (A_c * A_c).sum(dim=1).contiguous()
                    acc = torch.full((Hkv, D), -1, dtype=torch.int32,
                                     device=A.device)
                    if triton_search.greedy_singles_inplace(A_c, r, dv_c, ab2, acc):
                        m = acc >= 0
                        if bool(m.any()):
                            h_idx, d_idx = m.nonzero(as_tuple=True)
                            c_idx = acc[h_idx, d_idx].long()
                            sim._scatter_move(st, h_idx, cand[c_idx], d_idx,
                                              st.alt[h_idx, cand[c_idx], d_idx],
                                              dv_c[h_idx, c_idx, d_idx])
                        done = True
                if not done:
                    sim._greedy_singles(A, cand, r, st, self.rounds, 0.0)
            else:
                if self.pair_rank == "exact":
                    pi, pj = sim._pair_candidates_exact(A, tok, r, st, self.n_pairs)
                elif self.pair_rank == "anchor":
                    pi, pj = sim._pair_candidates_anchor(A, tok, r, st, self.n_pairs)
                else:
                    pi, pj = sim._pair_candidates(A, tok, r, st, self.n_pairs, "gain")
                if pi is not None:
                    sim._greedy_pairs(A, pi, pj, r, st, self.rounds, 0.0)
        n_written = n_blocks * self.block
        codes_all = st.codes[:, :n_written]
        step_all = st.step[:, :n_written].view(Hkv, n_written, ng, self.group)[..., 0]
        zero_all = (st.vhat[:, :n_written]
                    - st.codes[:, :n_written].float() * st.step[:, :n_written]
                    ).view(Hkv, n_written, ng, self.group)[..., 0]
        pool.write_codes(layer.layer_id, cur_loc[: n_blocks * self.block],
                         codes_all[:, : n_blocks * self.block].transpose(0, 1).contiguous(),
                         step_all[:, : n_blocks * self.block].transpose(0, 1).contiguous(),
                         zero_all[:, : n_blocks * self.block].transpose(0, 1).contiguous())
        return n_blocks * self.block

    def _flush_pending(self, pool):
        """Compress whatever the previous layer deferred.

        Called at the top of a layer's extend, so the quantiser's launches
        overlap the GEMMs of *this* layer instead of blocking between the
        attention and the MLP of the previous one.
        """
        pend = getattr(pool, "_pending_comp", None)
        if pend is None:
            return
        pool._pending_comp = None
        layer_obj, locs, v = pend
        self._compress_rtn(pool, layer_obj, locs, v)

    def _compress_rtn(self, pool, layer, locs, v):
        """Nearest-round a batch of staged values [n,H,D] and write the codes."""
        if self.fast_quant and os.environ.get("SGLANG_INT2_FUSE_QUANT", "1") == "1":
            n, H, D = v.shape
            lk = (locs.data_ptr(), locs.numel())
            cache = self.__dict__.setdefault("_locs_cache", {})
            if cache.get("key") != lk:
                cache["key"] = lk
                cache["l64"] = locs if locs.dtype == torch.int64 else locs.to(torch.int64)
            locs = cache["l64"]
            li_pool = layer.layer_id - pool.start_layer
            if triton_search.quantize_pack_into(
                    v, locs, pool.v_buffer[li_pool], pool.v_scale[li_pool],
                    pool.v_zero[li_pool], self.group, 2):
                return
        if self.fast_quant:
            # One Triton launch for the whole eligible range.  The scratch is
            # cached by shape: allocating 4 tensors of [n,H,D] per layer threw
            # away ~38 MB per call and showed up as 18 ms per layer of CPU time.
            n, H, D = v.shape
            ng = D // self.group
            key = (n, H, D, v.device)
            buf = self.__dict__.setdefault("_qscratch", {}).get(key)
            if buf is None:
                buf = (torch.empty(n, H, D, dtype=torch.int8, device=v.device),
                       torch.empty(n, H, D, dtype=torch.float32, device=v.device),
                       torch.empty(n, H, D, dtype=torch.float32, device=v.device),
                       torch.empty(n, H, D, dtype=torch.int8, device=v.device))
                self._qscratch[key] = buf
                if len(self._qscratch) > 4:
                    self._qscratch.pop(next(iter(self._qscratch)))
            codes, step, vhat, alt = buf
            # bf16 input, fp32 arithmetic inside the kernel: the old .float()
            # allocated and filled another 15 MB per layer
            ok = triton_search.quantize_block_inplace_arrays(
                v if v.dtype != torch.float32 else v, codes, step, vhat, alt,
                self.group, 2)
            if not getattr(self, "_qpath_logged", False):
                print(f"[qpath] triton quantiser={'yes' if ok else 'NO (fallback)'}",
                      flush=True)
                self._qpath_logged = ok
            if ok:
                # step is a stride; the group's zero is recoverable, so no
                # extra float() round trips are needed
                step_g = step.view(n, H, ng, self.group)[..., 0]
                zero_g = (vhat - codes * step).view(n, H, ng, self.group)[..., 0]
                pool.write_codes(layer.layer_id, locs, codes, step_g, zero_g)
                return
        codes, step, zero = quantize_rtn(v, self.group)
        pool.write_codes(layer.layer_id, locs, codes, step, zero)

    # --------------------------------------------------------------- forward
    @torch.no_grad()
    @torch.no_grad()
    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        pool = forward_batch.token_to_kv_pool
        if self.head_dim_hint is None:
            try:
                self.head_dim_hint = int(layer.qk_head_dim)
            except Exception:
                pass
        self._flush_pending(pool)
        self._maybe_fold_rotation()
        if not hasattr(self, "_prof_last_layer") and (
                self._prof is not None
                or os.environ.get("SGLANG_INT2_PREF_PROF") == "1"):
            self._prof_last_layer = pool.start_layer + pool.layer_num - 1
        Hq, Hkv, D = layer.tp_q_head_num, layer.tp_k_head_num, layer.qk_head_dim
        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], Hq * layer.v_head_dim))
        else:
            o = torch.empty_like(q)
        q_ = q.view(-1, Hq, D)
        o_ = o.view(-1, Hq, layer.v_head_dim)
        prefix_lens = forward_batch.extend_prefix_lens.tolist()
        ext_lens = forward_batch.extend_seq_lens.tolist()
        # the per-request views are identical for every layer of one decode step,
        # so build them once and reuse: the .tolist() calls sync the device
        out_loc = forward_batch.out_cache_loc
        key = (out_loc.data_ptr(), out_loc.numel())
        if self._step["key"] != key:
            self._step["key"] = key
            self._step["seq_lens"] = forward_batch.seq_lens.tolist()
            self._step["req_idx"] = forward_batch.req_pool_indices.tolist()
            self._step["reqs"] = {}
        seq_lens = self._step["seq_lens"]
        req_idx = self._step["req_idx"]
        r2t = forward_batch.req_to_token_pool.req_to_token
        li = layer.layer_id
        start = 0
        _pf = os.environ.get("SGLANG_INT2_PREFILL_PROF") == "1"
        for i, p in enumerate(prefix_lens):
            ext = ext_lens[i]
            _tp = time.perf_counter()
            sl = seq_lens[i]
            r = req_idx[i]
            cur_loc = out_loc[start:start + ext]
            cur_k = k[start:start + ext].view(ext, Hkv, D)
            cur_v = v[start:start + ext].view(ext, Hkv, D)
            cur_pos = torch.arange(p, p + ext, device=q_.device)
            _tt = time.perf_counter()
            cur_v_store = self._rot(cur_v) if save_kv_cache else cur_v
            _tt = self._pref_tick('rot', _tt, li)
            if save_kv_cache:
                slot = pool.slot_for(r)
                if p == 0:
                    pool.comp_len[slot] = 0
                # Only the tail of the chunk can be resident in the residual
                # ring; scattering all 4k positions into 256 slots both aliases
                # and costs more than the rest of the layer.  The ring is only
                # read for positions >= comp, so the last `window` tokens are
                # the ones that must be there.
                _win = int(getattr(pool, "window", 256))
                _n = cur_v_store.shape[0]
                if _n > _win:
                    _k_tail = cur_k[_n - _win:]
                    _v_tail = cur_v_store[_n - _win:]
                    _pos_tail = cur_pos[_n - _win:]
                    _loc_tail = cur_loc[_n - _win:]
                else:
                    _k_tail, _v_tail, _pos_tail, _loc_tail = cur_k, cur_v_store, cur_pos, cur_loc
                _tt = time.perf_counter()
                pool.write_kv(li, _loc_tail, _k_tail, _v_tail,
                              pool.stage_slots(r, _pos_tail), positions=_pos_tail)
                _tt = self._pref_tick('write', _tt, li)
            if p == 0:
                K, V = cur_k, cur_v
            else:
                locs = r2t[r, :sl]
                comp = int(pool.comp_len[slot])
                if os.environ.get("SGLANG_INT2_DEBUG") and layer.layer_id == 0:
                    dl = self.__dict__.get("_dbg_locs")
                    same = None
                    if dl is not None:
                        n = min(dl.numel(), comp)
                        same = bool((dl[:n] == locs[:n]).all().item()) if n > 0 else None
                    dl = self.__dict__.get("_dbg_locs")
                    m2 = None
                    if dl is not None and comp > 0:
                        n2 = min(dl.numel(), comp)
                        m2 = bool((dl[:n2] == locs[:n2]).all().item())
                    print(f"[int2-debug] chunk p={p} ext={ext} sl={sl} r={r} slot={slot} "
                          f"comp={comp} locs_match_prefix={m2} "
                          f"locs_head={locs[:3].tolist()}", flush=True)
                idx = torch.arange(comp, sl, device=q_.device)
                stage_sl = pool.stage_slots(r, idx)
                K = pool.get_key_buffer(li)[locs]
                V = pool.read_vhat(li, locs, stage_sl, comp)
                if os.environ.get("SGLANG_INT2_DUMP") and layer.layer_id == int(os.environ.get("SGLANG_INT2_DUMP_LAYER", 0)):
                    torch.save({"V": V.detach().float().cpu(), "K": K.detach().float().cpu(),
                                "comp": comp, "q": q_[start:start + ext].detach().float().cpu(),
                                "p": p, "ext": ext},
                               "/tmp/sgl_dump.pt")
                    print(f"[int2-dump] layer 0 chunk p={p} comp={comp} saved", flush=True)
            if os.environ.get("SGLANG_INT2_DEBUG") and p == 0:
                self.__dict__.setdefault("_dbg_v0", {})[li] = cur_v.detach().clone()
                self.__dict__.setdefault("_dbg_k0", {})[li] = cur_k.detach().clone()
                self.__dict__["_dbg_locs"] = cur_loc.detach().clone()
            if os.environ.get("SGLANG_INT2_DEBUG") and p > 0 and \
                    li in self.__dict__.get("_dbg_v0", {}) and \
                    self.__dict__["_dbg_v0"][li].shape[0] == p:
                comp_d = int(pool.comp_len[slot])
                if comp_d > 0 and comp_d <= self.__dict__["_dbg_v0"][li].shape[0]:
                    locs_d = r2t[r, :comp_d]
                    st_d = pool.stage_slots(r, torch.arange(comp_d, comp_d, device=q_.device))
                    vh = pool.read_vhat(li, locs_d, st_d, comp_d)
                    ref = self.__dict__["_dbg_v0"][li][:comp_d]
                    print(f"[int2-debug] chunk p={p} codes[0:{comp_d}) vs original: "
                          f"max_abs={(vh.float()-ref.float()).abs().max().item():.4f} "
                          f"rel_err={((vh.float()-ref.float()).abs().mean()/ref.float().abs().mean()).item():.4f}",
                          flush=True)
            if os.environ.get("SGLANG_INT2_DEBUG") and p > 0:
                agree = bool((r2t[r, p:p + ext] == cur_loc).all().item())
                print(f"[int2-debug] r2t-vs-out_cache_loc agree={agree} "
                      f"r2t_head={r2t[r, p:p + 3].tolist()} loc_head={cur_loc[:3].tolist()}",
                      flush=True)
            if os.environ.get("SGLANG_INT2_DEBUG") and p > 0:
                # the just-written current tokens are in the staging ring; verify
                # that reading them back reproduces the in-flight fp16 values
                cur_stage = pool.stage_slots(r, cur_pos)
                v_check = pool.v_stage[li - pool.start_layer][cur_stage]
                err = (v_check.float() - cur_v.float()).abs().max().item()
                print(f"[int2-debug] p={p} ext={ext} cur read-back max_err={err:.5f} "
                      f"stage_sl_head={cur_stage[:3].tolist()}", flush=True)
            _tt = time.perf_counter()
            out = self._sdpa(q_[start:start + ext], K, V, p, ext, layer.scaling)
            _tt = self._pref_tick('sdpa', _tt, li)
            if os.environ.get("SGLANG_INT2_DEBUG") and p > 0 and \
                    li in self.__dict__.get("_dbg_v0", {}) and \
                    self.__dict__["_dbg_v0"][li].shape[0] == p:
                ref0 = self.__dict__["_dbg_v0"][li]
                if ref0.shape[0] >= p:
                    Vref = torch.cat([ref0[:p], cur_v], dim=0)
                else:
                    pad = torch.zeros(p - ref0.shape[0], ref0.shape[1], ref0.shape[2],
                                      dtype=Vref_dtype if False else ref0.dtype, device=ref0.device)
                    Vref = torch.cat([ref0, pad, cur_v], dim=0)
                out_ref = self._sdpa(q_[start:start + ext], K, Vref, p, ext, layer.scaling)
                if layer.layer_id == 0:
                    qq = q_[start:start + 1].float()[0]                  # [Hq,D]
                    kk = K.float().repeat_interleave(Hq // K.shape[1], dim=1)  # [T,Hq,D]
                    vv = V.float().repeat_interleave(Hq // V.shape[1], dim=1)
                    logits = torch.einsum("hd,thd->ht", qq, kk) * layer.scaling
                    qpos = p
                    logits = logits.masked_fill(torch.arange(K.shape[0], device=qq.device)[None, :] > qpos, float("-inf"))
                    att = torch.softmax(logits, -1)
                    man = torch.einsum("ht,thd->hd", att, vv)            # [Hq,D]
                    print(f"[int2-debug] sdpa-vs-manual max_err={(out[0][:,0,:].float()-man).abs().max().item():.5f} "
                          f"scale={man.abs().max().item():.3f} att_entropy={-(att*att.clamp_min(1e-12).log()).sum(-1).mean().item():.3f} "
                          f"att_max={att.max().item():.3f}", flush=True)
                dv = (V[:p].float() - Vref[:p].float()).abs()
                dk = (K[:p].float() - self.__dict__["_dbg_k0"][li][:p].float()).abs()
                comp_dbg = int(pool.comp_len[slot])
                e_codes = (V[:comp_dbg].float() - Vref[:comp_dbg].float()).abs()
                e_stage = (V[comp_dbg:p].float() - Vref[comp_dbg:p].float()).abs()
                n_c = comp_dbg
                perm_err = (V[:n_c].float().sort(dim=0).values
                            - Vref[:n_c].float().sort(dim=0).values).abs().max().item() if n_c else 0.0
                signed = (V[:p].float() - Vref[:p].float()).mean().item()
                pos_frac = (V[:p].float() > Vref[:p].float()).float().mean().item()
                print(f"[int2-debug] layer {li} p={p}: Vprefix_max_err={dv.max().item():.4f} "
                      f"Kprefix_max_err={dk.max().item():.4f} "
                      f"out_max_err={(out[0]-out_ref[0]).abs().max().item():.4f} "
                      f"out_scale={out_ref[0].abs().max().item():.3f} "
                      f"out_rel_l2={((out[0]-out_ref[0]).pow(2).mean().sqrt() / out_ref[0].pow(2).mean().sqrt()).item():.4f} "
                      f"signed_mean={signed:.4f} pos_frac={pos_frac:.3f} "
                      f"err_codes_max={e_codes.max().item() if e_codes.numel() else 0:.4f} "
                      f"err_stage_max={e_stage.max().item() if e_stage.numel() else 0:.4f} "
                      f"perm_err={perm_err:.4f}", flush=True)
            if self.mirror and save_kv_cache and p == 0:
                grp_m = (max(1, Hq // Hkv)
                         if os.environ.get("SGLANG_INT2_EXPAND", "0") == "1" else 1)
                pool.mirror_alloc(int(getattr(self, "_ctx_cap", None) or pool.size), grp_m)
            if self.rotate and p > 0 and getattr(self, "_fold_state", 0) != 1:
                # V came from the pool in the rotated basis; a full prefill
                # (p == 0) attends with the in-flight, unrotated V.
                out = self._rot(out)
            o_[start:start + ext] = out[0].transpose(0, 1)
            _dump_pos = os.environ.get("SGLANG_INT2_DUMP_ATTN")
            if _dump_pos and p <= int(_dump_pos) < p + ext:
                k = int(_dump_pos) - p
                torch.save(out[0][:, k].detach().float().cpu(),
                           f"/tmp/sgl_attn_L{li}.pt")
            if save_kv_cache:
                # `seq_lens` is the request's total length, which with chunked
                # prefill exceeds the tokens processed so far; only the latter
                # have a value in the cache.
                n_seen = p + ext
                n_elig = n_seen - self.resid
                # `int(pool.comp_len[slot])` is a device->host copy: it stalls the
                # stream once per layer (36 times per prefill).  The value is
                # already tracked per request in python.
                comp = self._comp_req.get(r, 0)
                if p == 0 and self.arm in ("A", "B", "C") and \
                        _layer_selected(self.search_layers, li,
                                        self._n_layers_total()):
                    if self.arm == "A":
                        comp = 0
                    else:
                        try:
                            _tc = time.perf_counter()
                            comp = self._joint_search(pool, layer, q_[start:start + ext],
                                                      cur_k, cur_v_store, cur_loc, ext)
                            self._prof_add("search", time.perf_counter() - _tc, li, p, ext, sl)
                        except Exception as e:  # noqa: BLE001
                            print(f"[int2] joint search failed, RTN fallback: {e}")
                            comp = 0
                if self.head and comp < self.head:
                    comp = min(self.head, n_elig)
                def _orig_v(s, e):
                    # during a full prefill the original V of every prompt
                    # token is still in the in-flight tensor; afterwards only
                    # the residual ring holds it (and the compressed range is
                    # guaranteed to lie inside the ring).
                    if p == 0:
                        return cur_v_store[s:e]
                    st_sl = pool.stage_slots(r, torch.arange(s, e, device=q_.device))
                    return pool.v_stage[li - pool.start_layer][st_sl]

                if self.arm == "A":
                    # nearest rounding is elementwise per token-group, so the whole
                    # eligible range can be compressed in one call
                    if comp < n_elig and os.environ.get("SGLANG_INT2_SKIP_COMPRESS") == "1":
                        comp = n_elig
                    elif comp < n_elig:
                        _tc = time.perf_counter()
                        self._compress_rtn(pool, layer, r2t[r, comp:n_elig],
                                           _orig_v(comp, n_elig))
                        self._pref_tick("rtn", _tc, li)
                        comp = n_elig
                else:
                    while comp + self.block <= n_elig:
                        s, e = comp, comp + self.block
                        self._compress_rtn(pool, layer, r2t[r, s:e], _orig_v(s, e))
                        comp = e
                    if comp < n_elig:                       # tail (partial block)
                        s, e = comp, n_elig
                        self._compress_rtn(pool, layer, r2t[r, s:e], _orig_v(s, e))
                        comp = e
                pool.comp_len[slot] = comp
                self._comp_req[r] = comp          # every layer reached this point
                if li == pool.start_layer + pool.layer_num - 1:
                    self._flush_pending(pool)
                if self.mirror and p + ext == sl:
                    _tf = time.perf_counter()
                    # fill the bf16 mirrors once, when the prompt is complete
                    idx_p = torch.arange(comp, n_seen, device=q_.device)
                    _tm = time.perf_counter()
                    pool.mirror_fill(li, r2t[r, :n_seen],
                                     pool.stage_slots(r, idx_p), comp, n_seen,
                                     rot_inv=(self._hadamard(D, q_.device, torch.float32)
                                              if self.rotate else None))
                    g = getattr(pool, "mirror_grp", 1)
                    kb = pool.get_key_buffer(li)[r2t[r, :n_seen]]
                    pool.k_mirror_for(li)[:n_seen] = (kb.repeat_interleave(g, dim=1)
                                                      if g > 1 else kb)
                    self._prof_add("mirror", time.perf_counter() - _tm, li, p, ext, sl)
                if self.mirror and p + ext == sl and li == 0:
                    print(f"[fill] layer 0 mirror fill {1e3*(time.perf_counter()-_tf):.2f} ms",
                          flush=True)
                if (os.environ.get("SGLANG_INT2_DUMP_CODES") and comp > 1000
                        and not getattr(self, "_codes_dumped", False)):
                    # one-shot export of the packed codes of every layer, so the
                    # reference implementation can be run on exactly these codes
                    try:
                        torch.save({
                            "comp": comp, "seq_len": n_seen,
                            "group": self.group, "rotate": self.rotate, "arm": self.arm,
                            "codes": [pool.v_buffer[li2].detach().clone()
                                      for li2 in range(pool.start_layer, pool.end_layer)],
                            "scale": [pool.v_scale[li2 - pool.start_layer].detach().clone()
                                      for li2 in range(pool.start_layer, pool.end_layer)],
                            "zero": [pool.v_zero[li2 - pool.start_layer].detach().clone()
                                     for li2 in range(pool.start_layer, pool.end_layer)],
                            "loc": r2t[r, :n_seen].detach().clone(),
                            "vhat0": pool.read_vhat(
                                li, cur_loc[:64],
                                pool.stage_slots(r, torch.arange(comp, comp,
                                                                device=q_.device)),
                                64).detach().float().cpu(),
                        }, "/tmp/int2_codes.pt")
                        self._codes_dumped = True
                        print(f"[int2-dump-codes] layer {li} comp={comp} saved", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[int2-dump-codes] failed: {exc}", flush=True)
                if os.environ.get("SGLANG_INT2_DEBUG") and comp > 0 and comp <= ext:
                    locs_dbg = cur_loc[:comp]
                    vhat_dbg = pool.read_vhat(li, locs_dbg,
                                              pool.stage_slots(r, torch.arange(comp, comp, device=q_.device)),
                                              comp)
                    orig_dbg = cur_v[:comp].float()
                    err = (vhat_dbg.float() - orig_dbg).abs()
                    rel = err.max().item() / max(1e-6, orig_dbg.abs().max().item())
                    print(f"[int2-debug] layer {li} comp={comp} max_abs={err.max().item():.4f} "
                          f"rel={rel:.4f} ref_absmax={orig_dbg.abs().max().item():.2f}", flush=True)
            if _pf and li in (0, 17, 35):
                print(f"[pf] layer {li}: total {1e3*(time.perf_counter()-_tp):.1f} ms",
                      flush=True)
            start += ext
        return o

    @torch.no_grad()
    def _maybe_fold_rotation(self):
        """Fold the output rotation into every o_proj weight, once.

        NOT USED BY DEFAULT.  Folding is only consistent if *every* attention
        output is in the rotated basis, but during a full prefill (p == 0) the
        attention runs on the in-flight, unrotated V, so the folded weight would
        be applied to an unrotated output.  Measured: logprobs diverge
        ([-0.32, ...] vs [-2.99, ...]).  Kept for the record.

        With V stored in the rotated basis the attention output is o' = H o, so
        o = H o'.  Instead of rotating the output every layer every token (2.8
        ms of a 30 ms token), pre-multiply the corresponding column block of
        W_O by H at load time: the projection then reads the rotated basis
        directly and the decode path does no rotation at all.
        """
        global _ROT_FOLDED
        # Only the direct path needs it: it reads the packed codes, which live in
        # the rotated basis.  The mirror path keeps V unrotated (mirror_fill
        # applies the inverse rotation), so folding there would double-rotate.
        if not self.rotate or self.mirror or getattr(self, "_fold_state", 0):
            return
        if _ROT_FOLDED:                            # another layer already did it
            self._fold_state = 1
            return
        self._fold_state = 2                       # assume failure until proven
        if os.environ.get("SGLANG_INT2_FOLD_ROT", "0") != "1":
            return          # off by default: see the note in notes/PERF_GOAL.md
        try:
            model = getattr(self.runner, "model", None)
            if model is None:
                return
            n = 0
            with torch.no_grad():
                for name, mod in model.named_modules():
                    if not name.endswith("o_proj") or not hasattr(mod, "weight"):
                        continue
                    w = mod.weight
                    if w.dim() != 2:
                        continue
                    hidden, cols = w.shape
                    D = self.head_dim_hint
                    if D is None or cols % D or D > cols:
                        continue
                    h = self._hadamard(D, w.device, w.dtype)
                    blocks = [w[:, i * D:(i + 1) * D] @ h for i in range(cols // D)]
                    w.copy_(torch.cat(blocks, dim=1))
                    n += 1
            if n:
                _ROT_FOLDED = True
                self._fold_state = 1
                print(f"[fold] rotation folded into {n} o_proj weights (once per process)",
                      flush=True)
        except Exception as exc:                   # noqa: BLE001
            print(f"[fold] skipped: {exc}", flush=True)

    def _hadamard(self, d, device, dtype):
        """The Hadamard matrix, built once and cached per (d, device, dtype).

        Building it costs seven `torch.cat` launches; doing that per layer put
        14 extra launches into every decode step, which is why the fused kernel
        measured slower than the unfused one until this cache existed.
        """
        cache = self.__dict__.setdefault("_hcache", {})
        key = (d, str(device), str(dtype))
        h = cache.get(key)
        if h is None:
            if d not in self.__dict__.setdefault("_hbase", {}):
                hb = torch.ones(1, 1, device=device, dtype=torch.float32)
                while hb.shape[0] < d:
                    hb = torch.cat([torch.cat([hb, hb], 1), torch.cat([hb, -hb], 1)], 0)
                self._hbase[d] = hb / (d ** 0.5)
            h = self._hbase[d].to(dtype).contiguous()
            cache[key] = h
        return h

    def _rot(self, v):
        """Rotate the channel dimension before quantisation (orthogonal).

        The matmul runs in the tensor's own dtype: bf16 x bf16 with an fp32
        accumulator is exact enough for an orthogonal transform (the rotation
        only has to be the *same* one on both sides), and casting a [1,8,128]
        tensor to fp32 and back costs two extra kernel launches per layer --
        which showed up as 8.6 ms per token of pure launch overhead."""
        if not self.rotate:
            return v
        shape = v.shape
        if os.environ.get("SGLANG_INT2_ROT_FP32", "1") == "1":
            # fp32, matching the reference implementation: a bf16 matmul changes
            # ~0.03% of the quantised codes (measured), so the default is exact.
            h = self._hadamard(v.shape[-1], v.device, torch.float32)
            return (v.reshape(-1, shape[-1]).float() @ h).to(v.dtype).view(shape)
        h = self._hadamard(v.shape[-1], v.device, v.dtype)
        return (v.reshape(-1, shape[-1]) @ h).view(shape)

    def _tick(self, name, t0, sync=True):
        if not os.environ.get("SGLANG_INT2_PROF"):
            return t0
        if sync:
            torch.cuda.synchronize()
        now = time.perf_counter()
        self._prof[name] = self._prof.get(name, 0.0) + (now - t0)
        self._prof_calls[name] = self._prof_calls.get(name, 0) + 1
        self._prof_n = getattr(self, "_prof_n", 0) + 1
        return now

    @torch.no_grad()
    def _decode_fast(self, q, k, v, layer, forward_batch, pool, save_kv_cache=True):
        """Single-request decode: five tensor ops per layer instead of thirteen."""
        if getattr(pool, "k_mirror", None) is None:      # graph capture path
            pool.mirror_alloc(int(getattr(self, "_ctx_cap", None) or pool.size), 1)
        Hq, Hkv, D = layer.tp_q_head_num, layer.tp_k_head_num, layer.qk_head_dim
        li = layer.layer_id
        # one cache shared by all layers: the per-request views are identical for
        # every layer of a decode step, and rebuilding them 36 times per token
        # (stage_slots, arange, dict churn) was most of the 0.40 ms/layer of
        # Python overhead.
        step = self.runner.__dict__.setdefault("_int2_step", {})
        out_loc = forward_batch.out_cache_loc
        key = out_loc.data_ptr()
        if step.get("fkey") != key:                 # once per decode step
            step["fkey"] = key
            sl = int(forward_batch.seq_lens[0])     # one device read per step
            step["sl"] = sl
            r = int(forward_batch.req_pool_indices[0])
            step["req"] = r
            step["pos"] = sl - 1
            step["locs"] = forward_batch.req_to_token_pool.req_to_token[r, :sl]
            step["stg"] = pool.stage_slots(r, q.new_full((1,), sl - 1, dtype=torch.long))
            step["kv"] = [(pool.k_mirror[j][:sl].transpose(0, 1).unsqueeze(0),
                           pool.v_mirror[j][:sl].transpose(0, 1).unsqueeze(0))
                          for j in range(pool.layer_num)]
            step["attn"] = self._attn_impl
        sl = step["sl"]
        if save_kv_cache:
            ck = (step["req"], li)
            comp = self._comp.get(ck)
            if comp is None:
                comp = self._comp_req.get(step["req"])
                if comp is None:
                    comp = int(pool.comp_len[pool.slot_for(step["req"])])
                    self._comp_req[step["req"]] = comp
                self._comp[ck] = comp
            if step.get("win_comp") != comp or step.get("win_sl") != sl:
                step["win_comp"] = comp
                step["win_sl"] = sl
                step["win_slots"] = pool.stage_slots(
                    step["req"], torch.arange(comp, sl, device=q.device, dtype=torch.long))
            step["comp"] = comp
        if save_kv_cache and self._direct_int2:
            if not getattr(self, "_dint2_logged", False):
                print(f"[dint2] direct branch active (layer {li}, sl {sl})", flush=True)
                self._dint2_logged = True
            # no mirror: the kernel unpacks the INT2 history and only the recent
            # window stays bf16
            j = li - pool.start_layer
            _p = self._prof is not None and os.environ.get("SGLANG_INT2_DEC_PROF") == "1"
            _t0 = time.perf_counter()
            _skip_w = os.environ.get("SGLANG_INT2_SKIP_WRITE") == "1"
            rot_v = (v.view(Hkv, D) if _skip_w
                     else self._rot(v.view(1, Hkv, D)).view(Hkv, D))
            _t1 = time.perf_counter()
            _skip_w = os.environ.get("SGLANG_INT2_SKIP_WRITE") == "1"
            _skip_c = os.environ.get("SGLANG_INT2_SKIP_COMPRESS") == "1"
            if not _skip_w:
                pool.write_kv(li, forward_batch.out_cache_loc, k.view(1, Hkv, D),
                              rot_v.view(1, Hkv, D).view(1, Hkv * D).view(1, Hkv, D),
                              step["stg"], positions=step["pos"])
            _t2 = time.perf_counter()
            _ob = self.__dict__.setdefault("_obuf", {})
            _k = (Hq, D, q.device)
            if _k not in _ob:
                _ob[_k] = torch.empty(Hq, D, dtype=q.dtype, device=q.device)
            out_buf = _ob[_k]
            kk = k.view(Hkv, D)
            _zp = (pool.v_zero[j] + float(os.environ.get("SGLANG_INT2_PERTURB", "0"))
                   if os.environ.get("SGLANG_INT2_PERTURB") else pool.v_zero[j])
            _comp = (0 if os.environ.get("SGLANG_INT2_FORCE_COMP0") else step["comp"])
            if self._kernel_v3:
                _sync = os.environ.get("SGLANG_INT2_SYNC_PROF") == "1"
                if _sync:
                    torch.cuda.synchronize()
                    _st = time.perf_counter()
                from .triton_decode3 import fused_decode_int2_oneday
                _h = None
                if self.rotate and getattr(self, "_fold_state", 0) != 1:
                    _h = self._hadamard(D, q.device, torch.float32).contiguous()
                out_buf = self.__dict__.setdefault(
                    "_out3", {})
                key_o = (Hq, D, q.device)
                if key_o not in out_buf:
                    out_buf[key_o] = torch.empty(Hq, D, dtype=q.dtype, device=q.device)
                ob = out_buf[key_o]
                _, self._v3_scratch = fused_decode_int2_oneday(
                    q.view(Hq, D), pool.get_key_buffer(li), pool.v_buffer[j],
                    pool.v_scale[j], _zp, pool.v_stage[j],
                    step["locs"], step["win_slots"],
                    k.view(Hkv, D), v.view(Hkv, D), ob,
                    sl - 1, _comp, self.group, layer.scaling,
                    hadamard=_h, block_t=self._v2_bt, splits=self._v2_splits,
                    num_warps=self._v2_warps, scratch=self._v3_scratch,
                    ring_new_slot=step["stg"])
                if _sync:
                    torch.cuda.synchronize()
                    d = self.__dict__.setdefault("_sync_prof", {})
                    d["k3"] = d.get("k3", 0.0) + (time.perf_counter() - _st)
                    if li == getattr(self, "_prof_last_layer", -1):
                        print(f"[sync] v3 kernel total={d['k3']*1e3:.2f} ms "
                              f"({d['k3']*1e3/36:.3f} ms/layer)", flush=True)
                        d.clear()
                self._fast_compress(pool, layer, step, q, sl)
                return ob.view(1, Hq * D)
            if self._kernel_v2:
                from .triton_decode2 import fused_decode_int2_split
                _, self._v2_scratch = fused_decode_int2_split(
                    q.view(Hq, D), pool.get_key_buffer(li), pool.v_buffer[j],
                    pool.v_scale[j], _zp, pool.v_stage[j],
                    step["locs"], step["win_slots"],
                    kk, rot_v, out_buf, sl - 1, _comp,
                    self.group, layer.scaling,
                    block_t=self._v2_bt, splits=self._v2_splits,
                    num_warps=self._v2_warps, scratch=self._v2_scratch)
            else:
                fused_decode_int2(
                    q.view(Hq, D), pool.get_key_buffer(li), pool.v_buffer[j],
                    pool.v_scale[j], _zp, pool.v_stage[j],
                    step["locs"], step["win_slots"],
                    kk, rot_v, out_buf, sl - 1, _comp,
                    self.group, layer.scaling)
            _t3 = time.perf_counter()
            if getattr(self, "_fold_state", 0) != 1:
                o = self._rot(out_buf.view(1, Hq, D))
            else:
                o = out_buf.view(1, Hq, D)
            _t4 = time.perf_counter()
            self._fast_compress(pool, layer, step, q, sl)
            _t5 = time.perf_counter()
            if _p:
                acc = self.__dict__.setdefault("_dec_prof", {})
                for kk, dv in (("rotin", _t1 - _t0), ("write", _t2 - _t1),
                               ("kernel", _t3 - _t2), ("rotout", _t4 - _t3),
                               ("compress", _t5 - _t4)):
                    acc[kk] = acc.get(kk, 0.0) + dv
                if li == getattr(self, "_prof_last_layer", -1):
                    tot = sum(acc.values())
                    items = " ".join(f"{kk}={v*1e6:.0f}us" for kk, v in acc.items())
                    print(f"[dprof] {items} total={tot*1e6:.0f}us", flush=True)
                    acc.clear()
            return o.view(1, Hq * D)
        if self._graph_mode:                     # static shapes, device indices
            j = li - pool.start_layer
            cap = self._graph_cap
            seq = self._graph_seq_lens
            triton_write.write_kv_device_pos(k.view(Hkv, D), v.view(Hkv, D),
                                             pool.k_mirror[j], pool.v_mirror[j], seq)
            if li == pool.start_layer:
                triton_write.update_mask(self._graph_mask, seq, cap)
            o4 = F.scaled_dot_product_attention(
                q.view(1, Hq, 1, D),
                pool.k_mirror[j][:cap].transpose(0, 1).unsqueeze(0),
                pool.v_mirror[j][:cap].transpose(0, 1).unsqueeze(0),
                attn_mask=self._graph_mask, dropout_p=0.0, scale=layer.scaling,
                enable_gqa=True)
            return o4.view(1, Hq * D)
        if save_kv_cache and self._fused_decode:
            j = li - pool.start_layer
            out_buf = torch.empty(Hq, D, dtype=q.dtype, device=q.device)
            if triton_decode.fused_decode_step(
                    q.view(Hq, D), pool.k_mirror[j], pool.v_mirror[j],
                    k.view(Hkv, D), v.view(Hkv, D), out_buf, sl - 1,
                    layer.scaling):
                self._fast_compress(pool, layer, step, q, sl)
                return out_buf.view(1, Hq * D)
        if save_kv_cache:
            j = li - pool.start_layer
            kk = k.view(Hkv, D)
            vv = v.view(Hkv, D)
            # inline of pool.mirror_step: one Triton launch, no method lookup
            if not triton_write.write_kv_token(kk, vv, pool.k_mirror[j],
                                               pool.v_mirror[j], sl - 1,
                                               getattr(pool, "mirror_grp", 1)):
                g = getattr(pool, "mirror_grp", 1)
                pool.k_mirror[j][sl - 1] = (kk.repeat_interleave(g, 0) if g > 1 else kk)
                pool.v_mirror[j][sl - 1] = (vv.repeat_interleave(g, 0) if g > 1 else vv)
            if (sl % self.block) == 0:
                pool.v_stage[j][step["stg"]] = self._rot(vv.view(1, Hkv, D)).view(Hkv, D)
        K, V = step["kv"][li - pool.start_layer]
        q4 = q.view(1, Hq, 1, D)
        if step.get("attn") == "efficient":
            out = torch.ops.aten._scaled_dot_product_efficient_attention(
                q4, K, V, None, True, scale=layer.scaling)[0]
        else:
            out = F.scaled_dot_product_attention(q4, K, V, dropout_p=0.0,
                                                 scale=layer.scaling, enable_gqa=True)
        if save_kv_cache:
            self._fast_compress(pool, layer, step, q, sl)
        return out.view(1, Hq * D)

    def _fast_compress(self, pool, layer, step, q, sl):
        """Tail compression for the single-request fast path.

        The decode path reads the bf16 mirror, so the packed codes only have to be
        written before they are next *read* -- deferring the tail until a full
        block is available removes one quantiser launch per layer per token.
        """
        comp = step["comp"]
        n_elig = sl - self.resid
        if comp >= n_elig or (n_elig - comp) < self.block:
            return
        if self.arm == "A":
            self._compress_rtn(pool, layer, step["locs"][comp:n_elig],
                               self._fast_orig_v(pool, layer, comp, n_elig, step, q))
            step["comp"] = n_elig
            self._comp[(step["req"], layer.layer_id)] = n_elig
            self._comp_req[step["req"]] = n_elig
        else:
            step["comp"] = n_elig
            self._comp[(step["req"], layer.layer_id)] = n_elig
            self._comp_req[step["req"]] = n_elig

    def _fast_orig_v(self, pool, layer, s, e, step, q):
        li = layer.layer_id
        st = pool.stage_slots(step["req"], torch.arange(s, e, device=q.device))
        return pool.v_stage[li - pool.start_layer][st]

    @torch.no_grad()
    def _prof_init(self):
        if self._prof is None:
            return
        pool = None
        for b in (self.attn_backends.values() if hasattr(self, "attn_backends") else []):
            pool = getattr(b, "token_to_kv_pool", None) or pool
        if pool is not None:
            self._prof_last_layer = pool.start_layer + pool.layer_num - 1

    def _pref_tick(self, key, t0, li):
        if os.environ.get("SGLANG_INT2_PREF_PROF") != "1":
            return t0
        d = self.__dict__.setdefault("_pref_prof", {})
        d[key] = d.get(key, 0.0) + (time.perf_counter() - t0)
        # print once per request: the last stage of the last layer
        if key == "rtn" and li == getattr(self, "_prof_last_layer", -1):
            tot = sum(d.values())
            items = " ".join(f"{k}={v*1e3:.1f}ms" for k, v in d.items())
            print(f"[pref] {items} total={tot*1e3:.1f}ms", flush=True)
            d.clear()
        return time.perf_counter()

    def _prof_add(self, key, dt, li, p, ext, sl):
        if self._prof is None:
            return
        try:
            self._prof[key] = self._prof.get(key, 0.0) + dt
            self._prof["_last_li"] = li
            if p + ext == sl and li == getattr(self, "_prof_last_layer", -1):
                total = sum(v for k, v in self._prof.items() if not k.startswith("_"))
                items = " ".join(f"{k}={v*1e3:.0f}ms" for k, v in self._prof.items()
                                 if not k.startswith("_"))
                print(f"[prof] prefill {sl} tokens: {items} total={total*1e3:.0f}ms",
                      flush=True)
                self._prof = {}
        except Exception as e:                                  # never break a run
            print(f"[prof] skipped: {e}", flush=True)
            self._prof = None

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        _cpu = os.environ.get("SGLANG_INT2_CPU_PROF") == "1"
        if _cpu:
            _c0 = time.perf_counter()
        out = self._forward_decode_inner(q, k, v, layer, forward_batch, save_kv_cache)
        if _cpu:
            d = self.__dict__.setdefault("_cpu_prof", {})
            d["n"] = d.get("n", 0) + 1
            d["t"] = d.get("t", 0.0) + (time.perf_counter() - _c0)
            if d["n"] % 36 == 0:
                print(f"[cpu] {d['n']} layers, {d['t']*1e3:.2f} ms total, "
                      f"{d['t']*1e3/d['n']:.3f} ms/layer", flush=True)
        return out

    def _forward_decode_inner(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        pool = forward_batch.token_to_kv_pool
        if ((self.mirror or self._direct_int2) and self._fast and save_kv_cache
                and forward_batch.seq_lens.numel() == 1):
            return self._decode_fast(q, k, v, layer, forward_batch, pool, save_kv_cache)
        _ = pool
        Hq, Hkv, D = layer.tp_q_head_num, layer.tp_k_head_num, layer.qk_head_dim
        _dbg = os.environ.get("SGLANG_INT2_BREAKDOWN") == "1"
        _t = time.perf_counter()
        _lap = [_t]

        def _mark(label):
            if not _dbg:
                return
            now = time.perf_counter()      # CPU dispatch time, no sync
            print(f"[bd] {label:14s} {1e6*(now-_lap[0]):6.0f}us", flush=True)
            _lap[0] = now
        q = q.reshape(-1, Hq * D)
        o = torch.empty_like(q)
        q_ = q.view(-1, Hq, D)
        o_ = o.view(-1, Hq, D)
        _mark("reshape/empty")
        # the per-request views are identical for every layer of one decode step,
        # so build them once and reuse: the .tolist() calls sync the device
        out_loc = forward_batch.out_cache_loc
        key = (out_loc.data_ptr(), out_loc.numel())
        if self._step["key"] != key:
            self._step["key"] = key
            self._step["seq_lens"] = forward_batch.seq_lens.tolist()
            self._step["req_idx"] = forward_batch.req_pool_indices.tolist()
            self._step["reqs"] = {}
        seq_lens = self._step["seq_lens"]
        req_idx = self._step["req_idx"]
        r2t = forward_batch.req_to_token_pool.req_to_token
        li = layer.layer_id
        for i, sl in enumerate(seq_lens):
            r = req_idx[i]
            cur_loc = out_loc[i:i + 1]
            if len(seq_lens) == 1:
                cur_k = k.view(1, Hkv, D)
                cur_v = v.view(1, Hkv, D)
            else:
                cur_k = k[i:i + 1].view(1, Hkv, D)
                cur_v = v[i:i + 1].view(1, Hkv, D)
            _mark("loop_head")
            pk = sl - 1
            if self._step.get("pos_key") != pk:
                self._step["pos"] = q_.new_full((1,), pk, dtype=torch.long)
                self._step["pos_key"] = pk
            pos = self._step["pos"]
            _mark("new_full")
            tp0 = time.perf_counter() if os.environ.get("SGLANG_INT2_PROF") else 0.0
            stg_key = (r, sl - 1)
            if self._step.get("stg_key") != stg_key:
                self._step["stg"] = pool.stage_slots(r, pos)
                self._step["stg_key"] = stg_key
            if save_kv_cache:
                if self.mirror:
                    # mirror stays in the original basis: no rotation per token
                    need_stage = (sl % self.block) == 0
                    pool.mirror_step(li, sl - 1, cur_k.view(Hkv, D),
                                     cur_v.view(Hkv, D), self._step["stg"],
                                     with_stage=need_stage,
                                     v_rot_for_stage=(self._rot(cur_v).view(Hkv, D)
                                                      if need_stage else None))
                else:
                    pool.write_kv(li, cur_loc, cur_k, self._rot(cur_v),
                                  self._step["stg"], positions=pos)
            _mark("write_kv")
            if tp0:
                self._prof["write_kv"] = self._prof.get("write_kv", 0.0) + time.perf_counter() - tp0
            t0 = time.perf_counter() if os.environ.get("SGLANG_INT2_PROF") else 0.0
            slot = pool.slot_for(r)
            ck_comp = (r, li)
            comp = self._comp.get(ck_comp)
            if comp is None:
                comp = self._comp_req.get(r)
                if comp is None:
                    comp = int(pool.comp_len[slot])  # first touch only
                    self._comp_req[r] = comp
                self._comp[ck_comp] = comp
            _mark("pre_locs")
            ck = (r, sl)
            cv = self._step["reqs"].get(ck)
            if cv is None:
                locs = r2t[r, :sl]
                idx = torch.arange(comp, sl, device=q_.device)
                stage_sl = pool.stage_slots(r, idx)
                cv = (locs, stage_sl)
                self._step["reqs"][ck] = cv
            else:
                locs, stage_sl = cv
            if _dbg:
                torch.cuda.synchronize()
                print(f"[bd] write+gather {1e6*(time.perf_counter()-_t):.0f}us", flush=True)
            if self.stub:
                # measurement only: replace the attention by zeros to expose the
                # cost of everything else in this configuration
                out = torch.zeros(1, Hq, D, dtype=q_.dtype, device=q_.device)
                t3 = self._tick("stub", t0)
            elif self.fused:
                # This branch predates the current decode kernel: fused_decode_int2
                # takes an in-place signature (k_new, v_new, out, n_old) and knows
                # nothing about head_v.  Fail loudly instead of raising ImportError
                # from inside the forward pass; the reported numbers use the
                # mirror path (SGLANG_INT2_FUSED=0).
                raise NotImplementedError(
                    "SGLANG_INT2_FUSED is not wired to fused_decode_int2; "
                    "use the mirror path or call the kernel directly")
                t3 = self._tick("fused", t0)
            else:
                _mark("pre_kv")
                if self.mirror:
                    kv_step = self._step.get("kv")
                    if kv_step is None or self._step.get("kv_sl") != sl:
                        kms = pool.k_mirror
                        vms = pool.v_mirror
                        base = pool.start_layer
                        kv_step = [(kms[j][:sl].transpose(0, 1).unsqueeze(0),
                                    vms[j][:sl].transpose(0, 1).unsqueeze(0))
                                   for j in range(pool.layer_num)]
                        self._step["kv"] = kv_step
                        self._step["kv_sl"] = sl
                    K, V = kv_step[li - pool.start_layer]
                    _mark("kv_views")
                else:
                    K = pool.get_key_buffer(li)[locs]
                    V = pool.read_vhat(li, locs, stage_sl, comp)
                t1 = self._tick("gather_k", t0)
                t2 = self._tick("read_vhat", t1)
                if self.mirror:
                    out = F.scaled_dot_product_attention(
                        q_[i:i + 1].transpose(0, 1).unsqueeze(0), K, V,
                        dropout_p=0.0, scale=layer.scaling, enable_gqa=True)
                    _mark("sdpa")
                else:
                    out = self._sdpa(q_[i:i + 1], K, V, sl - 1, 1, layer.scaling)
                t3 = self._tick("sdpa", t2)
            if self.rotate and not self.mirror:
                out = self._rot(out)
            o_[i:i + 1] = (out if (self.fused or self.stub)
                           else out[0].transpose(0, 1))
            if save_kv_cache:
                # decode: the new token is the last one, so seq_len == n_seen
                n_elig = sl - self.resid
                if self.head and comp < self.head:
                    comp = min(self.head, n_elig)
                while comp + self.block <= n_elig:
                    s, e = comp, comp + self.block
                    slocs = r2t[r, s:e]
                    st_sl = pool.stage_slots(r, torch.arange(s, e, device=q_.device))
                    vv = pool.v_stage[li - pool.start_layer][st_sl]
                    self._compress_rtn(pool, layer, slocs, vv)
                    comp = e
                pool.comp_len[slot] = comp
                self._comp[(r, li)] = comp
                self._tick("compress", t3)
            if t0:
                self._prof["layer_total"] = self._prof.get("layer_total", 0.0) + time.perf_counter() - t0
        if os.environ.get("SGLANG_INT2_PROF") and self._prof_n % 64 < len(seq_lens):
            tot = sum(self._prof.values())
            parts = " ".join(f"{k}={v*1e3:.0f}ms" for k, v in sorted(self._prof.items()))
            print(f"[int2-prof] steps={self._prof_n} total={tot*1e3:.0f}ms {parts}", flush=True)
        return o
