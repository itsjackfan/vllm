# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Duo, max-fuse deployment variant of models/duo.py (same checkpoint, architecture "DuoFused" via
hf_overrides={"architectures": ["DuoFused"]}). Mirrors the parent repo's src/duo_fused.py + src/flash_sample.py:
- forward: 8 kernels per block (R1 [residual + LayerNorm + modulate] -> QKV GEMM -> E1 [rotary] -> batched flash
  attention -> out GEMM -> R2 -> MLP1 GEMM + bias + GELU epilogue -> MLP2 GEMM), bf16 weights, one modulation GEMM
  per step over canvases (not tokens), rotary on canvas-local positions 0..L-1 (as the reference), bf16 logits
- sampler: one fused Triton kernel (online logsumexp, then posterior + Philox Gumbel-max) in bf16 with fp32
  schedule scalars / exp / log, per-canvas (alpha_s, alpha_t) since requests sit at different steps
- graph-safe on uniform decode batches (every request = one canvas of L): no host data in forward, so vLLM's
  FULL_DECODE_ONLY CUDA graphs capture it; mixed (prefill + decode) batches pass the canvas rows and run eager
Rounding follows the autocast reference; reductions are reordered, so it matches src/duo.py to tolerance.
Dims: N tokens in the step, n canvases, L canvas length, V vocab, D hidden, H heads, K head dim, C cond dim,
M modulation width (12 blocks * 6D + final 2D)."""

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from vllm.model_executor.models.duo import DuoForDiffusion, DuoModelState, DuoSampler


@triton.jit
def _res_ln_mod(x_ptr, y_ptr, ids_ptr, emb_ptr, mod_ptr, w_ptr, h_ptr, L, D, M, gate_off, shift_off, scale_off,
                HAS_Y: tl.constexpr, HAS_EMB: tl.constexpr, BLOCK_D: tl.constexpr):
    """One token row: x (+)= bf16(gate * y); x -> x_ptr; h = LN(x) * w * bf16(1 + scale) + shift -> h_ptr (bf16)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    mod = mod_ptr + (row // L).to(tl.int64) * M
    if HAS_EMB:
        x = tl.load(emb_ptr + tl.load(ids_ptr + row).to(tl.int64) * D + offs, mask=mask, other=0.0)
    else:
        x = tl.load(x_ptr + row.to(tl.int64) * D + offs, mask=mask, other=0.0)
    if HAS_Y:
        gate = tl.load(mod + gate_off + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + row.to(tl.int64) * D + offs, mask=mask, other=0.0)
        x = x + (gate * y).to(tl.float32)
    tl.store(x_ptr + row.to(tl.int64) * D + offs, x, mask=mask)
    mean = tl.sum(x, 0) / D
    xc = tl.where(mask, x - mean, 0.0)
    rstd = 1 / tl.sqrt(tl.sum(xc * xc, 0) / D + 1e-5)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    scale = tl.load(mod + scale_off + offs, mask=mask, other=0.0)
    shift = tl.load(mod + shift_off + offs, mask=mask, other=0.0)
    h = xc * rstd * w * (1 + scale).to(tl.float32) + shift.to(tl.float32)
    tl.store(h_ptr + row.to(tl.int64) * D + offs, h.to(tl.bfloat16), mask=mask)


@triton.jit
def _rotary(qkv_ptr, cos_ptr, sin_ptr, q_ptr, k_ptr, L, D, K: tl.constexpr):
    """One (token, head): q, k from the QKV GEMM output -> x * cos + [-x2, x1] * sin in fp32 -> bf16 [N, D]."""
    row, head = tl.program_id(0), tl.program_id(1)
    offs = tl.arange(0, K)
    partner = tl.where(offs < K // 2, offs + K // 2, offs - K // 2)
    cos = tl.load(cos_ptr + (row % L) * K + offs)
    sin = tl.load(sin_ptr + (row % L) * K + offs)
    src = qkv_ptr + row.to(tl.int64) * 3 * D + head * K
    dst = row.to(tl.int64) * D + head * K + offs
    q, qp = tl.load(src + offs), tl.load(src + partner)
    k, kp = tl.load(src + D + offs), tl.load(src + D + partner)
    q_rot, k_rot = tl.where(offs < K // 2, -qp, qp), tl.where(offs < K // 2, -kp, kp)
    tl.store(q_ptr + dst, (q.to(tl.float32) * cos + q_rot.to(tl.float32) * sin).to(tl.bfloat16))
    tl.store(k_ptr + dst, (k.to(tl.float32) * cos + k_rot.to(tl.float32) * sin).to(tl.bfloat16))


@triton.jit
def _flash_sample(logits_ptr, x_ptr, out_ptr, coef_ptr, seed, L, V, BLOCK_V: tl.constexpr):
    """One row: pass 1 online logsumexp; pass 2 posterior q (bf16, fp32 schedule scalars) and running argmax of
    q / -log U, U = Philox(seed, row * V + v). coef_ptr: [n, 2] = (alpha_s, alpha_t) per canvas."""
    row = tl.program_id(0)
    base = logits_ptr + row.to(tl.int64) * V
    x = tl.load(x_ptr + row)
    alpha_s = tl.load(coef_ptr + (row // L) * 2).to(tl.float32)
    alpha_t = tl.load(coef_ptr + (row // L) * 2 + 1).to(tl.float32)

    m = tl.full((), float("-inf"), tl.float32)
    s = tl.zeros((), tl.float32)
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        l = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(l))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(l - m_new))
        m = m_new
    lse = m + tl.log(s)

    alpha_ts = alpha_t / alpha_s
    c_x = (alpha_t * V).to(tl.bfloat16)
    c_xt = (alpha_ts - alpha_t).to(tl.bfloat16)
    c_p = (alpha_s - alpha_t).to(tl.bfloat16)
    c_u = ((1 - alpha_ts) * (1 - alpha_s) / V).to(tl.bfloat16)
    p_x = tl.exp(tl.load(base + x).to(tl.float32) - lse)
    den = (alpha_t * V * p_x + 1 - alpha_t).to(tl.bfloat16)
    best = tl.full((), -1.0, tl.float32)
    best_i = tl.zeros((), tl.int64)
    for start in range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        p = tl.exp(tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32) - lse).to(tl.bfloat16)
        xt = (offs == x).to(tl.bfloat16)
        q = (c_x * p * xt + c_xt * xt + c_p * p + c_u) / den
        u = tl.rand(seed, row * V + offs)
        g = (1e-10 - tl.log(u + 1e-10)).to(tl.bfloat16)
        score = tl.where(mask, (q / g).to(tl.float32), -1.0)
        tile_best = tl.max(score)
        tile_i = start + tl.argmax(score, 0)
        best_i = tl.where(tile_best > best, tile_i.to(tl.int64), best_i)
        best = tl.maximum(best, tile_best)
    tl.store(out_ptr + row, best_i)


def flash_sample(logits_nLV, x_nL, coef_n2, seed, block_v=1024):
    """-> x' [n, L]; one Philox seed per call, per-canvas (alpha_s, alpha_t)."""
    n, L, V = logits_nLV.shape
    out_nL = torch.empty_like(x_nL)
    _flash_sample[(n * L,)](logits_nLV.contiguous(), x_nL.contiguous(), out_nL, coef_n2.contiguous(), seed, L, V,
                            BLOCK_V=block_v)
    return out_nL


def res_ln_mod(x_ND, y_ND, ids_N, emb_VD, mod_nM, w_D, h_ND, L, gate_off, shift_off, scale_off):
    N, D = x_ND.shape
    _res_ln_mod[(N,)](x_ND, y_ND, ids_N, emb_VD, mod_nM, w_D, h_ND, L, D, mod_nM.shape[1], gate_off, shift_off,
                      scale_off, HAS_Y=y_ND is not None, HAS_EMB=ids_N is not None,
                      BLOCK_D=triton.next_power_of_2(D))


class DuoFusedForDiffusion(DuoForDiffusion):
    """Same parameters as DuoForDiffusion (fp32 embedding, as the reference); fused bf16 buffers built after load.
    forward(input_ids, positions, sigma, canvas_rows) -> pre-logit hidden [N, D] bf16 (0 outside canvases)."""

    @staticmethod
    def get_model_state_cls():
        return DuoFusedModelState

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = vllm_config.model_config.hf_config
        self.L, self.D, self.H = cfg.canvas_length, cfg.hidden_size, cfg.num_attention_heads
        self.vocab_embed.embedding = nn.Parameter(torch.empty(cfg.vocab_size, cfg.hidden_size, dtype=torch.float32))

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        bf = torch.bfloat16
        mods = [b.adaLN_modulation for b in self.blocks] + [self.output_layer.adaLN_modulation]
        self.register_buffer("mod_W", torch.cat([m.weight for m in mods]).to(bf).detach(), False)
        self.register_buffer("mod_b", torch.cat([m.bias for m in mods]).to(bf).detach(), False)
        freqs_LK = torch.outer(torch.arange(self.L, device=self.inv_freq.device).float(), self.inv_freq).repeat(1, 2)
        self.register_buffer("cos_LK", freqs_LK.cos().contiguous(), False)
        self.register_buffer("sin_LK", freqs_LK.sin().contiguous(), False)
        return loaded

    def fused(self, ids_N, sigma_n):
        """Canvases ids_N [n * L] at noise levels sigma_n [n] -> final h [n * L, D] bf16."""
        L, H, D = self.L, self.H, self.D
        N, n, K, S = ids_N.shape[0], sigma_n.shape[0], D // H, 6 * D
        bf = torch.bfloat16
        mod_nM = F.linear(F.silu(self.sigma_map(sigma_n)).to(bf), self.mod_W, self.mod_b)
        x_ND = torch.empty(N, D, device=ids_N.device)
        h_ND = torch.empty(N, D, dtype=bf, device=ids_N.device)
        q_ND, k_ND = torch.empty_like(h_ND), torch.empty_like(h_ND)
        y_ND = None
        for i, b in enumerate(self.blocks):
            res_ln_mod(x_ND, y_ND, ids_N if i == 0 else None, self.vocab_embed.embedding, mod_nM, b.norm1.weight,
                       h_ND, L, (i - 1) * S + 5 * D, i * S, i * S + D)
            qkv_N3D = F.linear(h_ND, b.attn_qkv.weight.to(bf))
            _rotary[(N, H)](qkv_N3D, self.cos_LK, self.sin_LK, q_ND, k_ND, L, D, K=K)
            a_nHLK = F.scaled_dot_product_attention(q_ND.view(n, L, H, K).transpose(1, 2),
                                                    k_ND.view(n, L, H, K).transpose(1, 2),
                                                    qkv_N3D[:, 2 * D:].view(n, L, H, K).transpose(1, 2))
            o_ND = F.linear(a_nHLK.transpose(1, 2).reshape(N, D), b.attn_out.weight.to(bf))
            res_ln_mod(x_ND, o_ND, None, None, mod_nM, b.norm2.weight, h_ND, L,
                       i * S + 2 * D, i * S + 3 * D, i * S + 4 * D)
            g_N4D = torch._addmm_activation(b.mlp[0].bias.to(bf), h_ND, b.mlp[0].weight.to(bf).t(), use_gelu=True)
            y_ND = F.linear(g_N4D, b.mlp[2].weight.to(bf), b.mlp[2].bias.to(bf))
        nb = len(self.blocks)
        res_ln_mod(x_ND, y_ND, None, None, mod_nM, self.output_layer.norm_final.weight, h_ND, L,
                   (nb - 1) * S + 5 * D, nb * S, nb * S + D)
        return h_ND

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, sigma=None,
                canvas_rows=None, **kwargs):
        L = self.L
        rows = canvas_rows if canvas_rows is not None else torch.arange(input_ids.shape[0], device=input_ids.device)
        rows = rows[: rows.shape[0] // L * L]  # dummy / profiling runs may not be whole canvases
        out_ND = torch.zeros(input_ids.shape[0], self.D, dtype=torch.bfloat16, device=input_ids.device)
        if rows.shape[0]:
            out_ND[rows] = self.fused(input_ids[rows], sigma[rows].view(-1, L)[:, 0])
        return out_ND

    def compute_logits(self, hidden_states):
        bf = torch.bfloat16
        return F.linear(hidden_states, self.output_layer.linear.weight.to(bf), self.output_layer.linear.bias.to(bf))


class DuoFusedModelState(DuoModelState):
    def custom_sampler(self, sampler):
        return DuoFusedSampler(sampler, self.states, self.t_eps, self.noise_eps), None

    def prepare_inputs(self, input_batch, req_states):
        """sigma into the persistent buffer (the address CUDA graphs captured); canvas_rows = None when every
        request in the step is a decode canvas (graph-safe), else the token rows of the decode canvases."""
        R, N, N_pad, L = input_batch.num_reqs, input_batch.num_tokens, input_batch.num_tokens_after_padding, self.states.L
        q_lens = np.diff(input_batch.query_start_loc_np[: R + 1])
        sigma_R = self.states.times(input_batch.idx_mapping[:R], self.t_eps, self.noise_eps)[0].float()
        sigma = self._sigma_buf[:N_pad]
        sigma[:N] = sigma_R.repeat_interleave(torch.as_tensor(q_lens, device=self.device), output_size=N)
        if (q_lens == L).all():
            return {"sigma": sigma, "canvas_rows": None}
        starts = input_batch.query_start_loc_np[:R][q_lens == L]
        rows = (starts[:, None] + np.arange(L)).reshape(-1)
        return {"sigma": sigma, "canvas_rows": torch.as_tensor(rows, device=self.device)}

    def prepare_dummy_inputs(self, num_reqs, num_tokens):
        return {"sigma": self._sigma_buf[:num_tokens], "canvas_rows": None}


class DuoFusedSampler(DuoSampler):
    def _denoise(self, logits_NV, slots_n):
        """One ancestral step for n canvases with the fused kernel -> (new canvas [n, L], emit [n])."""
        st = self.states
        n = slots_n.shape[0]
        _, alpha_s, alpha_t = st.times(slots_n, self.t_eps, self.noise_eps)
        seed = torch.randint(2**31 - 1, (1,)).item()
        x_nL = flash_sample(logits_NV.view(n, st.L, -1), st.canvas[slots_n], torch.stack([alpha_s, alpha_t], -1),
                            seed)
        x_nL[:, 0] = st.bos_id
        return x_nL, st.step[slots_n] >= st.max_steps[slots_n]
