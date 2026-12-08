from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_attn_kernel(
    Q, KPool, VPool, LfPool, BlockTables, KvLens, LfQ, O, LSE,
    stride_qb, stride_qh, stride_qd,
    stride_kblk, stride_ks, stride_kd,
    stride_vblk, stride_vs, stride_vd,
    stride_lfp_blk, stride_lfp_s,
    stride_bt_b, stride_bt_h, stride_bt_m,
    stride_len_b, stride_len_h,
    stride_lfq_b, stride_lfq_h,
    stride_ob, stride_oh, stride_od,
    stride_lseb, stride_lseh,
    H_q, scale,
    G: tl.constexpr,
    HAS_DECAY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // H_q
    h_q = pid % H_q
    h_kv = h_q // G

    kv_len = tl.load(KvLens + b * stride_len_b + h_kv * stride_len_h)
    offs_d = tl.arange(0, HEAD_DIM)

    if kv_len <= 0:
        tl.store(O + b * stride_ob + h_q * stride_oh + offs_d * stride_od, tl.zeros((HEAD_DIM,), dtype=O.dtype.element_ty))
        tl.store(LSE + b * stride_lseb + h_q * stride_lseh, -float("inf"))
        return

    q = tl.load(Q + b * stride_qb + h_q * stride_qh + offs_d * stride_qd).to(tl.float32)
    lfq = tl.load(LfQ + b * stride_lfq_b + h_kv * stride_lfq_h).to(tl.float32) if HAS_DECAY else 0.0

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

    num_blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    offs_s = tl.arange(0, BLOCK_SIZE)

    for blk_idx in range(0, num_blocks):
        phys_blk = tl.load(BlockTables + b * stride_bt_b + h_kv * stride_bt_h + blk_idx * stride_bt_m)
        valid_slots = (blk_idx * BLOCK_SIZE + offs_s) < kv_len

        k_ptrs = KPool + phys_blk * stride_kblk + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd
        v_ptrs = VPool + phys_blk * stride_vblk + offs_s[:, None] * stride_vs + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=valid_slots[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid_slots[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * scale
        if HAS_DECAY:
            lfk = tl.load(LfPool + phys_blk * stride_lfp_blk + offs_s * stride_lfp_s, mask=valid_slots, other=0.0).to(tl.float32)
            scores += lfq - lfk
        scores = tl.where(valid_slots, scores, -float("inf"))

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
        p = tl.where(valid_slots, tl.exp(scores - m_new), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    out = acc / l_i
    lse = m_i + tl.log(l_i)
    tl.store(O + b * stride_ob + h_q * stride_oh + offs_d * stride_od, out.to(O.dtype.element_ty))
    tl.store(LSE + b * stride_lseb + h_q * stride_lseh, lse)


class PagedLayerKV:
    """Dynamically grown block-paged KV pool for one layer.

    Unlike goombalab/ark's StaticArkCache (which preallocates 100% of max_seq_len
    for every KV head), PagedLayerKV allocates fixed-size KV blocks lazily on demand
    per (batch, kv_head). At 10% retention, VRAM stays ~10% of dense KV, and
    retrieval-heavy KV heads freely claim more blocks while idle heads claim zero.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        block_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        store_log_f: bool = False,
        initial_blocks: int = 16,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = torch.device(device)
        self.store_log_f = store_log_f

        cap = max(initial_blocks, 4)
        self.k_pool = torch.empty((cap, block_size, head_dim), device=self.device, dtype=dtype)
        self.v_pool = torch.empty((cap, block_size, head_dim), device=self.device, dtype=dtype)
        self.lf_pool = (
            torch.empty((cap, block_size), device=self.device, dtype=torch.float32)
            if store_log_f
            else None
        )
        self.used_blocks = 0
        self.max_blocks_per_head = 8
        self.block_tables = torch.full(
            (batch_size, num_kv_heads, self.max_blocks_per_head),
            -1,
            device=self.device,
            dtype=torch.int32,
        )
        self.kv_lens = torch.zeros((batch_size, num_kv_heads), device=self.device, dtype=torch.int32)
        # Keep tiny CPU mirror of kv_lens/block_tables to avoid GPU sync stalls on allocation
        self._kv_lens_cpu = [[0] * num_kv_heads for _ in range(batch_size)]
        self._tables_cpu: list[list[list[int]]] = [[[] for _ in range(num_kv_heads)] for _ in range(batch_size)]

    def _ensure_pool_capacity(self, needed_blocks: int) -> None:
        cur = self.k_pool.shape[0]
        if needed_blocks <= cur:
            return
        new_cap = cur
        while new_cap < needed_blocks:
            new_cap = max(new_cap * 2, needed_blocks)
        new_k = torch.empty((new_cap, self.block_size, self.head_dim), device=self.device, dtype=self.dtype)
        new_v = torch.empty((new_cap, self.block_size, self.head_dim), device=self.device, dtype=self.dtype)
        new_k[: self.used_blocks].copy_(self.k_pool[: self.used_blocks])
        new_v[: self.used_blocks].copy_(self.v_pool[: self.used_blocks])
        self.k_pool = new_k
        self.v_pool = new_v
        if self.lf_pool is not None:
            new_lf = torch.empty((new_cap, self.block_size), device=self.device, dtype=torch.float32)
            new_lf[: self.used_blocks].copy_(self.lf_pool[: self.used_blocks])
            self.lf_pool = new_lf

    def _ensure_table_width(self, needed_width: int) -> None:
        if needed_width <= self.max_blocks_per_head:
            return
        new_w = self.max_blocks_per_head
        while new_w < needed_width:
            new_w *= 2
        new_bt = torch.full((self.batch_size, self.num_kv_heads, new_w), -1, device=self.device, dtype=torch.int32)
        new_bt[:, :, : self.max_blocks_per_head].copy_(self.block_tables)
        self.block_tables = new_bt
        self.max_blocks_per_head = new_w

    def _alloc_block(self, b: int, h: int) -> int:
        blk_id = self.used_blocks
        self._ensure_pool_capacity(blk_id + 1)
        self.used_blocks += 1
        table = self._tables_cpu[b][h]
        table.append(blk_id)
        self._ensure_table_width(len(table))
        self.block_tables[b, h, len(table) - 1] = blk_id
        return blk_id

    @torch.no_grad()
    def append_packed_prefill(
        self,
        k_pack: torch.Tensor,
        v_pack: torch.Tensor,
        kv_lens: torch.Tensor,
        log_f_pack: torch.Tensor | None = None,
    ) -> None:
        """Ingest packed prefill retained entries [B, H_kv, N_max, D] into paged blocks."""
        lens_cpu = kv_lens.cpu().tolist()
        for b in range(self.batch_size):
            for h in range(self.num_kv_heads):
                n = int(lens_cpu[b][h])
                if n == 0:
                    continue
                n_blks = (n + self.block_size - 1) // self.block_size
                for bi in range(n_blks):
                    blk = self._alloc_block(b, h)
                    s0 = bi * self.block_size
                    s1 = min(s0 + self.block_size, n)
                    cnt = s1 - s0
                    self.k_pool[blk, :cnt].copy_(k_pack[b, h, s0:s1])
                    self.v_pool[blk, :cnt].copy_(v_pack[b, h, s0:s1])
                    if self.lf_pool is not None and log_f_pack is not None:
                        self.lf_pool[blk, :cnt].copy_(log_f_pack[b, h, s0:s1])
                self._kv_lens_cpu[b][h] = n
                self.kv_lens[b, h] = n

    @torch.no_grad()
    def append_decode_step(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        keep_mask: torch.Tensor,
        log_f_cur: torch.Tensor | None = None,
    ) -> None:
        """Append 1-token decode keys/values ONLY for (b, h_kv) where keep_mask is True.

        Args:
            k, v:      [B, 1, H_kv, D]
            keep_mask: [B, 1, H_kv] bool
            log_f_cur: optional [B, 1, H_kv] float32 cumulative log-forget L(t)
        """
        mask_cpu = keep_mask[:, 0].cpu().tolist()
        for b in range(self.batch_size):
            for h in range(self.num_kv_heads):
                if not mask_cpu[b][h]:
                    continue
                pos = self._kv_lens_cpu[b][h]
                slot = pos % self.block_size
                if slot == 0:
                    blk = self._alloc_block(b, h)
                else:
                    blk = self._tables_cpu[b][h][-1]
                self.k_pool[blk, slot].copy_(k[b, 0, h])
                self.v_pool[blk, slot].copy_(v[b, 0, h])
                if self.lf_pool is not None and log_f_cur is not None:
                    self.lf_pool[blk, slot] = log_f_cur[b, 0, h]
                self._kv_lens_cpu[b][h] = pos + 1
                self.kv_lens[b, h] = pos + 1

    def decode_attention(
        self,
        q: torch.Tensor,
        log_f_q: torch.Tensor | None = None,
        scale: float | None = None,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exponential-branch attention for a single decode step over paged blocks.

        Args:
            q:       [B, H_q, 1, D]
            log_f_q: optional [B, H_kv, 1] float32

        Returns:
            o_exp:   [B, H_q, 1, D]
            lse_exp: [B, H_q, 1] float32
        """
        B, H_q, _, D = q.shape
        G = H_q // self.num_kv_heads
        if scale is None:
            scale = D ** -0.5

        if use_triton and q.is_cuda and D in (32, 64, 128) and self.block_size in (16, 32, 64):
            q_2d = q[:, :, 0, :].contiguous()
            o_2d = torch.empty_like(q_2d)
            lse_2d = torch.empty((B, H_q), device=q.device, dtype=torch.float32)
            has_decay = self.lf_pool is not None and log_f_q is not None
            lf_pool = self.lf_pool if has_decay else self.kv_lens
            lfq_2d = log_f_q[:, :, 0].float().contiguous() if has_decay else self.kv_lens
            _paged_decode_attn_kernel[(B * H_q,)](
                q_2d, self.k_pool, self.v_pool, lf_pool, self.block_tables, self.kv_lens, lfq_2d, o_2d, lse_2d,
                *q_2d.stride(),
                *self.k_pool.stride(),
                *self.v_pool.stride(),
                *lf_pool.stride(),
                *self.block_tables.stride(),
                *self.kv_lens.stride(),
                *lfq_2d.stride(),
                *o_2d.stride(),
                *lse_2d.stride(),
                H_q, float(scale),
                G=G,
                HAS_DECAY=has_decay,
                BLOCK_SIZE=self.block_size,
                HEAD_DIM=D,
                num_warps=4,
            )
            return o_2d.unsqueeze(2), lse_2d.unsqueeze(2)

        # Exact PyTorch fallback for CPU / arbitrary head dims
        o_out = torch.zeros_like(q)
        lse_out = torch.full((B, H_q, 1), -math.inf, device=q.device, dtype=torch.float32)
        for b in range(B):
            for h_kv in range(self.num_kv_heads):
                n = self._kv_lens_cpu[b][h_kv]
                if n == 0:
                    continue
                blks = self._tables_cpu[b][h_kv]
                ks = self.k_pool[blks].reshape(-1, D)[:n].float()
                vs = self.v_pool[blks].reshape(-1, D)[:n].float()
                h0, h1 = h_kv * G, (h_kv + 1) * G
                qh = q[b, h0:h1, 0, :].float()             # [G, D]
                scores = (qh @ ks.T) * scale               # [G, n]
                if self.lf_pool is not None and log_f_q is not None:
                    lfs = self.lf_pool[blks].reshape(-1)[:n]
                    scores = scores + (log_f_q[b, h_kv, 0].float() - lfs.unsqueeze(0))
                row_max = scores.max(dim=-1, keepdim=True).values
                exp_s = torch.exp(scores - row_max)
                denom = exp_s.sum(dim=-1, keepdim=True)
                o_out[b, h0:h1, 0, :] = ((exp_s / denom) @ vs).to(q.dtype)
                lse_out[b, h0:h1, 0] = row_max.squeeze(-1) + torch.log(denom.squeeze(-1))
        return o_out, lse_out

    def allocated_bytes(self) -> int:
        total = self.k_pool.numel() * self.k_pool.element_size()
        total += self.v_pool.numel() * self.v_pool.element_size()
        if self.lf_pool is not None:
            total += self.lf_pool.numel() * self.lf_pool.element_size()
        total += self.block_tables.numel() * self.block_tables.element_size()
        return total

    def logical_used_bytes(self) -> int:
        used_tokens = sum(sum(row) for row in self._kv_lens_cpu)
        elem_bytes = torch.tensor([], dtype=self.dtype).element_size()
        per_tok = 2 * self.head_dim * elem_bytes + (4 if self.store_log_f else 0)
        return used_tokens * per_tok

    def total_retained_tokens(self) -> int:
        return sum(sum(row) for row in self._kv_lens_cpu)


class PagedArkCache:
    """Multi-layer inference cache combining dynamic PagedLayerKV with fixed-size recurrent states."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        block_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
        store_log_f: bool = False,
        initial_blocks: int = 8,
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self.store_log_f = store_log_f
        self.seq_len = 0

        self.kv_layers: list[PagedLayerKV | None] = [
            PagedLayerKV(
                batch_size,
                num_kv_heads,
                head_dim,
                block_size=block_size,
                dtype=dtype,
                device=self.device,
                store_log_f=store_log_f,
                initial_blocks=initial_blocks,
            )
            for _ in range(num_layers)
        ]
        # Per-layer recurrent state:
        #   - ark_gdn / gdn_only: Tensor [B, H_kv, D, D] float32
        #   - ark_v1:             (v_bar [B, H_kv, D, D], log_z [B, H_kv, D]) float32
        self.recurrent_states: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(num_layers)
        ]
        # Per-layer cumulative log-forget at last token [B, H_kv] float32 (only for FoX mode)
        self.cum_log_f: list[torch.Tensor | None] = [None for _ in range(num_layers)]
        # Per-layer short conv buffers (q_buf, k_buf, v_buf) each [B, C, K-1] for GDN causal conv1d
        self.conv_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(num_layers)
        ]

    def memory_stats(self) -> dict[str, float]:
        kv_alloc = sum(l.allocated_bytes() for l in self.kv_layers if l is not None)
        kv_logical = sum(l.logical_used_bytes() for l in self.kv_layers if l is not None)
        state_bytes = 0
        for st in self.recurrent_states:
            if st is None:
                continue
            if isinstance(st, tuple):
                state_bytes += sum(t.numel() * t.element_size() for t in st)
            else:
                state_bytes += st.numel() * st.element_size()
        for cs in self.conv_states:
            if cs is not None:
                state_bytes += sum(t.numel() * t.element_size() for t in cs)

        elem_bytes = torch.tensor([], dtype=self.dtype).element_size()
        dense_kv_bytes = (
            self.num_layers * self.batch_size * self.num_kv_heads * self.seq_len * 2 * self.head_dim * elem_bytes
        )
        total_retained = sum(l.total_retained_tokens() for l in self.kv_layers if l is not None)
        total_possible = max(self.num_layers * self.batch_size * self.num_kv_heads * self.seq_len, 1)
        return {
            "seq_len": float(self.seq_len),
            "retained_fraction": total_retained / total_possible,
            "kv_allocated_mib": kv_alloc / (1024 ** 2),
            "kv_logical_mib": kv_logical / (1024 ** 2),
            "state_mib": state_bytes / (1024 ** 2),
            "total_allocated_mib": (kv_alloc + state_bytes) / (1024 ** 2),
            "dense_kv_mib": dense_kv_bytes / (1024 ** 2),
            "compression_vs_dense": (
                (kv_alloc + state_bytes) / dense_kv_bytes if dense_kv_bytes > 0 else 0.0
            ),
        }
