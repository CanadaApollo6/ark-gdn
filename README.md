# ark-gdn

Research codebase for **Ark v2 (Ark-GDN)**, extending Attention Routing Kernels ([arXiv:2612.06276](https://arxiv.org/abs/2612.06276)) from scalar linear attention to Gated DeltaNet (GDN), RoPE-compatible exponential routing, dynamically paged KV allocation, and frozen-backbone side-adapter distillation of pretrained Hugging Face models for M3TiS.

## Core design

Ark v1 routes each `(layer, kv_head, token)` entry either to a packed exponential KV cache or to a positive linear-attention state (`1 + elu`). Because linear weights are strictly positive, both branches share one scalar partition function `Z = Z_exp + Z_lin` and one probability simplex for KL router distillation.

Gated DeltaNet uses a signed Householder overwrite step `S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`. It has no positive scalar partition function `Z_gdn` and no simplex distribution `P_gdn`. This repository provides two architectures built on the same Triton packed-attention, `fla` GDN, and `PagedLayerKV` primitives:

### 1. Block-Exit Ark-GDN frozen-backbone side-adapter (Path B v2, recommended for pretrained models)

`src/ark_gdn/block_exit.py` converts pretrained RoPE Transformers (Llama, Qwen2, Qwen3, and Gemma 3 text or multimodal backbones) while keeping 100% of base weights (`embed_tokens`, norms, `Q/K/V/O`, MLPs, and `lm_head`) frozen in BF16 or 4-bit NF4 (`--load-in-4bit` with zero-copy backbone sharing). Only a small side-adapter (`23.48 MiB` / `2.01%` on `Qwen/Qwen3-0.6B`, `34.42 MiB` / `1.03%` on `Qwen/Qwen3-1.7B`, `63.40 MiB` / `0.81%` on `Qwen/Qwen3-4B`, `120.92 MiB` / `0.43%` on `Qwen/Qwen3-14B`, `2.19 MiB` / `0.11%` on `unsloth/gemma-3-1b-pt`, and `6.64 MiB` / `0.09%` on `unsloth/gemma-3-4b-pt`) is trained and exported:

1. **Exact disjoint causal partition with FP32 prefill-to-decode parity.** At every position `t`, the exact RoPE softmax set `E(t)` is the union of `S = 4` sink tokens, a `W = 64` local sliding ring (computed in `O(T * (S + W))` memory with zero `O(T^2)` allocation), and promoted global blocks `{j <= t - W : keep[block(j)]}` stored in `PagedLayerKV`. Prefill-to-decode parity is exact in FP32 (`~1e-6` max error; tested to `< 1e-4`) and approximate in BF16 because hard-threshold block decisions can flip on near-threshold blocks under BF16 rounding. For hybrid sliding/global backbones such as Gemma 3, native sliding layers stay frozen in `O(1)` sliding-window ring buffers with zero adapter parameters, and side-adapters attach only to global full-attention layers.
2. **Causal V3 block-exit router (`block_span = 16`, `W_obs = W - block_span = 48`).** Because `W_obs = W - block_span`, every token in a 16-token block completes its local observation window `[j + 4, j + W_obs)` strictly before the block's first token exits the `W`-token local ring. Each block is scored causally from `O(D)` non-RoPE key novelty `1 - cos(k_j, running_mean(k_{<j}))`, realized local window reuse `win_mid`, `log(||v_j||_2)`, layer-wise hidden-state novelty `z_hnov` (`0.5` weight, `O(H)` state per layer), and a causally z-scored `0.6 * z_rp` projection (`router_proj(x_j)`, replacing saturated `0.4 * tanh` from v1). Block scores pool the top-2 tokens per span and pass through a causal running z-score (`z_blk`) so streaming thresholds hold steady across domains and context lengths. Legacy v1 `tanh` adapters remain selectable and backward-compatible on reload.
3. **Complementary `W`-delayed signed-V GDN.** Evicted tokens `D(t) = {S <= j <= t - W : ~keep[block(j)]}` enter a `W`-delayed shared-state GDN (`H_kv` states) with signed values (no `SiLU`), zero-initialized low-rank `q/k/v` adapters (`64/64/32`), and learnable per-channel output scale initialized to `sqrt(head_dim)`.
4. **Decayed effective count merge gate.** Exact attention `(O_E, log Z_E)` and GDN output `O_gdn` merge via `w_E(t) = sigmoid(ms * (log Z_E(t) - log1p(d_eff(t)) - s_gdn(x_t)))` when `d_eff(t) > 1e-6`, else `1.0`, where `d_eff(t) = exp(g_{t-W}) * d_eff(t - 1) + 1[t - W in D]` tracks the effective decayed token count alive inside the GDN state so the gate does not drift with unbounded sequence length.
5. **Two-stage frozen-backbone distillation and tiny sidecar export.** Stage 1 trains the router against oracle peak attention (`max_t P(t, j)`) with shift- and scale-invariant centered BCE (avoiding `router_proj` saturation and letting `w0_knov` adapt in `[0.3, 2.0]`) and fits the complementary GDN to exact evicted attention `O_D` in `O(1)`-layer VRAM. Stage 3 runs pure teacher-KL recovery (`labels=None`) over only the GDN and merge-gate parameters while staging only one backbone on GPU at a time (`student(..., force_routing="all_kv")` reproduces the teacher on the frozen backbone). `BlockExitArkGDNForCausalLM.generate()` projects `lm_head` only on the last prompt token (`last_only=True`) to avoid allocating `[B, T, V]` prompt logits during long-context generation. For BOS-pretrained tokenizers (such as Gemma 3), `scripts/distill_side_adapter.py` prepends `bos_token_id` consistently across training, calibration, perplexity, and streaming NIAH sequences. `export_side_adapter` writes `ark_gdn_adapter.safetensors` and `adapter_config.json` (`m3tis_adapter_version: 2` for V3 z-score/h_nov adapters, `1` for legacy `tanh` exports), and the same file runs elastically at 10% or 15% global KV without retraining.

### 2. From-scratch and full-model Ark-GDN (Path A and Path B v1)

`src/ark_gdn/layer.py` and `src/ark_gdn/model.py` implement from-scratch `ArkGDNForCausalLM` and legacy full-model Path B conversion (`scripts/distill_hf.py`):

1. **Continuous GDN with routed KV overflow (`gdn_exclusive_mask=False` default).** Hard-masking `beta_eff = beta * (1 - keep_mask)` preserves exact decay (`5.96e-8` max FP32 error) and remains selectable via `gdn_exclusive_mask=True` (`ark_gdn_excl` in the bakeoff).
2. **Symmetric branch normalization and length-invariant log-mean-exp gating.** Both branches pass through per-head `RMSNorm` (`exp_branch_norm`, `gdn_branch_norm`) when `use_output_norm=True`. The merge gate compares `lse_excess = lse_exp - log(max(|R(t)|, 1))` against a learned query-conditioned threshold `s_gdn`.
3. **GDN-residual-weighted spike-aware KL router loss.** On `|Q|` sampled queries per sequence, the router minimizes `gdn_weight * KL(P_exp || r_tilde P_exp + (1 - r_tilde) P_bg)` where `P_bg = softmax(0.25 * logits)` shares the positional geometry (RoPE or FoX) of `P_exp`.
4. **Portable Ampere, Ada, and Hopper kernels.** All Triton packed/paged kernels and `fla` GDN paths run on `sm_80`, `sm_86` (RTX 3090), `sm_89` (L4), and `sm_90` (H100).
5. **Step-0 RoPE preservation.** `convert_hf_causal_lm` keeps standard unscaled RoPE and rejects scaled RoPE; `convert_hf_to_block_exit_adapter` supports unscaled, split local/global, and linear-scaled RoPE (Llama, Qwen2, Qwen3, and Gemma 3) and rejects unsupported RoPE or logit softcapping. On `Qwen/Qwen3-0.6B` (`T = 1024`, `force_routing="all_kv"`), step-0 parity is `0.00138` max / `6e-6` mean / `100.0%` argmax in FP32, and `0.0524` mean / `0.00114` KL / `98.34%` argmax under BF16 autocast (close to the teacher's own FP32-vs-BF16 noise floor of `0.0398` mean / `0.00075` KL / `97.5% to 98.0%` argmax). In the saved FineWeb-Edu reports, step-0 `all_kv` parity is `kl = 0.000961` / `99.12%` argmax on `Qwen/Qwen3-4B` (BF16), `kl = 0.000815` / `99.12%` argmax on `Qwen/Qwen3-14B` (4-bit NF4 with BF16 compute), `kl = 0.000570` / `98.83%` argmax on `unsloth/gemma-3-1b-pt` (BF16), and `kl = 0.000864` / `97.36%` argmax on `unsloth/gemma-3-4b-pt` (BF16), with ad hoc FP32 CPU checks on sample text measuring `0.000210` max at `T = 600 > 512` on Gemma 3 1B and `0.000000` max at `T = 128` on Gemma 3 4B.

## Repository layout

| Path | Role |
| --- | --- |
| `src/ark_gdn/block_exit.py` | Path B v2 `BlockExitConfig`, `BlockExitArkCache`, `BlockExitArkGDNLayer`, and `BlockExitArkGDNForCausalLM` frozen-backbone side-adapter. |
| `src/ark_gdn/config.py` | `ArkGDNConfig` presets (`tiny`, `150m`, `400m`) and mixer switcher (`ark_gdn`, `ark_v1`, `gdn_hybrid`, `gdn_only`, `full_attn`). |
| `src/ark_gdn/routing.py` | Causal write-time router, logit thresholding, `RouterStats`, and `AdaptiveBudgetController` (Ark Eq. 9). |
| `src/ark_gdn/packed_attn.py` | Portable Triton packed causal attention with exact forward and backward gradients for both `dO` and `dLSE` (RoPE and FoX). |
| `src/ark_gdn/gdn_branch.py` | GQA shared-state GDN via `fla` (`H_kv` states stored at inference) plus log-space `1 + elu` Ark v1 baseline. |
| `src/ark_gdn/cache.py` | Dynamic `PagedLayerKV` and `PagedArkCache` with Triton paged decode kernel and `ShortConv` ring buffers. |
| `src/ark_gdn/aux_loss.py` | `O(|Q| T)` Ark-GDN residual-KL loss, Ark v1 KL loss, and STE pooled budget penalty. |
| `src/ark_gdn/layer.py` | Unified `ArkGDNLayer` block, `CausalShortConv1d`, `RotaryEmbedding`, and `SwiGLUMLP`. |
| `src/ark_gdn/model.py` | `ArkGDNForCausalLM` with prefill/decode caching, `generate()`, and parameter weight-decay policies. |
| `src/ark_gdn/distill.py` | Path B v2 side-adapter conversion, Stage 1/3 distillation, sequential threshold calibration, and sidecar export, plus Path B v1 full-model distillation. |
| `scripts/distill_side_adapter.py` | Path B v2 CLI to train (BF16 or `--load-in-4bit` NF4), calibrate, evaluate (1K/2K PPL and streaming multi-length NIAH), and export a frozen-backbone side-adapter. |
| `scripts/eval_long_context.py` | Long-context streaming evaluator for exported side-adapters across multi-length single-needle NIAH, RULER Multi-Key NIAH (MK-NIAH), and 3-hop Variable Tracking (VT). |
| `scripts/distill_hf.py` | Legacy Path B v1 CLI for full-model Ark-GDN distillation and M3TiS v2 export. |
| `scripts/bench_multikey.py` | Path A leak-free vectorized multi-key associative recall bakeoff with multi-seed summary, exact no-binding floor, and branch interventions. |
| `scripts/train_lm.py` | Path A FineWeb-Edu streaming LM trainer for Colab A100/H100 and local RTX 3090 with resume and checkpoint rotation. |
| `scripts/bench_cache_vram.py` | Benchmarks `PagedArkCache` and `BlockExitArkCache` real allocated VRAM and eager decode latency vs fair GQA dense SDPA. |
| `notebooks/01_path_a_ark_gdn_colab.ipynb` | Colab notebook for Path A bakeoff, VRAM benchmark, and 150M/400M LM training. |
| `notebooks/02_path_b_distill_qwen_colab.ipynb` | Colab notebook for Path B v2 frozen-backbone side-adapter distillation on pretrained Qwen3 models. |

## Install and verify

On a CUDA machine (Python 3.10+, PyTorch 2.5+, Triton 3.0+, `flash-linear-attention` 0.5 to 0.6):

```bash
pip install -e ".[dev]"
pytest -v
```

The 50-test suite verifies Triton packed causal attention forward and backward parity (including `dLSE`, FoX decay, and multi-K-tile interior fast paths with over 600 retained keys), `BlockExitArkGDN` chunked `O(T * (S + W))` base attention, exact FP32 prefill-to-decode parity (`~1e-6`, asserted `< 1e-4`) across sink, ring, mid-block, and multi-block splits plus BF16 CUDA parity across all routing modes, V3 causal `z_rp` and chunked `z_hnov` prefill-to-decode parity, centered Stage 1 router BCE convergence, legacy v1 and v2 side-adapter config roundtrip, `_decayed_evicted_count` forward and backward finiteness, mixed BF16-backbone / FP32-adapter inference without autocast, zero-copy `share_backbone=True` conversion on Qwen3 and Gemma 3 (including `Gemma3ScaledWordEmbedding` scaling guard), early-depth multi-needle and disjoint single-mention alias-chain synthetic retrieval mixing (with zero eval-template leakage), gradient checkpointing exact gradient parity, training callbacks and atomic checkpoint resume (including BOS-prefixed stream skipping), API guards (cached `topk` rejection, Stage 1 zero-drop safety, side-adapter config and key validation, softcapping rejection), frozen-backbone bit-identity and side-adapter export/reload parity on HF `Qwen3ForCausalLM`, `Gemma3ForCausalLM`, and `Gemma3ForConditionalGeneration` (5:1 sliding/global hybrid, `+1` RMSNorm, `sqrt(H)` embedding scaling, four layer norms, GeGLU, split local/global linear RoPE, and `last_only=True` prefill logits), `BlockExitArkCache` and `PagedArkCache` VRAM compression, `RotaryEmbedding` device-migration cache sizing, `beta = 0` GDN decay exactness, `chunked_logit_kl` parity, and Path B v1 3-stage distillation.

## Measured results

### V3 router upgrade on `Qwen/Qwen3-4B` (`z_rp + z_hnov`, centered Stage 1 BCE, and M3TiS Q4 speed)

Diagnosing the v1 router on `Qwen/Qwen3-4B` exposed two bottlenecks. First, uncentered Stage 1 BCE fought the positive mean of `topk(2)` block scores and pushed `router_proj(x)` into the flat tail of `tanh` (`92.4%` of tokens had `|raw_rp| > 2.5` on FineWeb-Edu). Second, forcing `w0_knov >= 1.0` hurt the `21.5%` of KV heads where key novelty negatively correlates with oracle attention.

The V3 router replaces `0.4 * tanh(router_proj(x))` with causally z-scored `0.6 * z_rp`, adds layer-wise causal hidden-state novelty `0.5 * z_hnov` (`10 KiB` of FP32 state per layer on 4B), trains Stage 1 with shift- and scale-invariant centered BCE with `w0_knov in [0.3, 2.0]`, and pairs this with disjoint single-mention and 2-to-3-hop alias-chain retrieval mixing (`--niah-chain-prob 0.5`). No extra GDN state or adapter tensors are added (`63.40 MiB` sidecar, `13.16 GiB` peak training VRAM on one RTX 3090).

Reproducible on one 24 GB GPU:

```bash
python scripts/distill_side_adapter.py --model Qwen/Qwen3-4B \
	--seq-len 1024 --stage3-seq-len 4096 --grad-checkpointing \
	--stage1-steps 400 --stage3-steps 180 --grad-accum 4 \
	--stage1-niah-mix-prob 0.25 --niah-mix-prob 0.15 --niah-max-needles 3 --niah-chain-prob 0.5 \
	--router-sem-mode zscore --router-sem-scale 0.6 --router-hnov-scale 0.5 \
	--niah-haystack-glob 'src/ark_gdn/*.py' --niah-lengths 2000 4000 8000 16000 \
	--out-dir runs/qwen3_4b_v3_zrp_hnov_s3_4096

python scripts/eval_long_context.py --adapter-dir runs/qwen3_4b_v3_zrp_hnov_s3_4096 \
	--fineweb-haystack --include-teacher --niah-lengths 4000 8000 16000 \
	--ruler-lengths 4000 8000 16000 --threshold-scales 1.0 0.85
```

#### `Qwen/Qwen3-4B` V1 vs V3 router quality (`63.40 MiB` / `0.81%`, streaming `8.3%` to `11.5%` global KV)

| Metric (`Qwen/Qwen3-4B`, BF16) | V1 router (`mix10`, `tanh 0.4`) | V3 router (`z_rp + z_hnov`) | Dense teacher (`100%` KV) |
| --- | ---: | ---: | ---: |
| FineWeb-1K oracle top-10% block recall | `24.2%` | `39.9%` | `100.0%` |
| FineWeb-1K oracle attention mass captured | `51.3%` | `68.5%` | `100.0%` |
| `router_proj` tail saturation (`|raw_rp| > 2.5`) | `92.4%` | `26.3%` | n/a |
| Held-out FineWeb `no_gdn_topk` PPL@2048 (`10%` KV) | `16.052` | `15.464` | `14.170` |
| Held-out FineWeb `ark_gdn_stream` PPL@2048 (`~9%` to `10%` KV) | `14.343` | `14.411` | `14.170` |
| Held-out FineWeb `ark_gdn_elastic15` PPL@2048 (`15%` KV) | `14.230` | `14.181` (`1.0008x`) | `14.170` |
| Prose RULER S-NIAH at 4K / 8K / 16K | n/a | `7/8, 8/8, 8/8` (`23/24`) | `8/8, 8/8, 8/8` (`24/24`) |
| Prose RULER MK-NIAH (4 keys) at 4K / 8K / 16K | `8/8, 8/8`, n/a | `8/8, 8/8, 8/8` (`24/24`) | `8/8, 8/8, 8/8` (`24/24`) |
| Prose RULER 2-hop VT at 4K / 8K | `0/4, 1/4` | `4/4, 4/4` (`8/8`) | `4/4, 4/4` (`8/8`) |
| Prose RULER 3-hop VT at 4K / 8K / 16K | `2/4, 0/4`, n/a | `3/4, 3/4, 1/4` (`7/12`) | `3/4, 4/4, 1/4` (`8/12`) |
| Code haystack MK-NIAH (4 keys) at 4K / 8K | `2/8, 2/8` (`4/16`) | `5/8, 5/8` (`10/16`) | `8/8, 8/8` (`16/16`) |

Notes on the V3 router evaluation:

- **Scope of the Variable Tracking gains.** The 2-hop and 3-hop Variable Tracking gains combine the V3 router architecture (which raises FineWeb oracle top-10% recall by `+15.7 pp` and cuts router-only `no_gdn_topk` PPL by `-0.588` on prose with zero VT prompts) and training on disjoint single-mention alias chains (`--niah-chain-prob 0.5`). Those training chains share no literal text with `eval_variable_tracking`, but they share the same define-copy-query task structure, so the VT scores reflect an in-distribution task shape rather than zero-shot OOD transfer.
- **Haystack separation on code vs prose.** On Python source haystacks (`src/ark_gdn/*.py`), `# TRACE: Copy VAR_B = VAR_A.` competes with roughly 200 real Python assignments, lowering even the `100%`-KV teacher to `2/4` at 4K and `1/4` at 8K (`0/4` for V3). On FineWeb-Edu prose (`--fineweb-haystack`), V3 matches the teacher on 2-hop VT (`4/4` at 4K and 8K), matches the teacher on 3-hop VT at 4K (`3/4`) and 16K (`1/4`), and scores `24/24` on MK-NIAH across 4K to 16K.

#### End-to-end M3TiS RTX 3090 benchmark on `Qwen/Qwen3-4B` Q4 with V3 router (`8K` to `128K`)

Measured end-to-end in M3TiS `DenseRopeEngine` on one NVIDIA RTX 3090 (`sm_86`, `18.28/23.56 GiB` free VRAM at start, Q4 weights `2,158 MiB` dense vs `2,221 MiB` with the `63.3 MiB` V3 side-adapter, interleaved `5 x 128` decode windows, `thr_scale = 1.00`):

| Context | Dense decode (tok/s) | V3 Ark-GDN decode (tok/s) | Decode gain | Prefill gain (Dense vs Ark tok/s) | Dense KV (MiB) | V3 state (MiB) | State gain (Retained) | Passkey NIAH |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| 8,192 | `112.6` | `111.9` | `0.99x` | `1.61x` (`703.4` vs `1,133.0`) | `1,179.0` | `201.9` | `5.84x` (`7.7%`) | Pass (`847291`) |
| 32,768 | `69.5` | `126.0` | `1.81x` | `4.09x` (`267.1` vs `1,092.1`) | `4,710.4` | `785.5` | `6.00x` (`10.4%`) | Pass (`847291`) |
| 65,536 | `40.4` | `102.9` | `2.55x` | `5.55x` (`136.6` vs `758.1`) | `9,318.4` | `1,461.6` | `6.38x` (`10.0%`) | Pass (`847291`) |
| 131,072 | OOM | `63.8` | n/a | `443.1` tok/s | `18,524.8` eq | `3,965.8` | `4.67x` (`14.1%`) | Fail (past 40K RoPE) |

### Path B v2 scaling to `Qwen/Qwen3-14B` (single 24 GB GPU NF4 training, 32K RULER eval, and 256K M3TiS RTX 3090 benchmark)

Trained on one Colab NVIDIA L4 (`sm_89`, `22.5 GiB` VRAM, `4h58m`) with `--load-in-4bit` (frozen bitsandbytes NF4 backbone with BF16 compute and zero-copy backbone sharing), `--grad-checkpointing`, `S = 4`, `W = 64`, `block_span = 16`, `kv_budget = 10%`, `stage1 = 500` steps at `T = 1024`, `stage3 = 200 x 4` steps at `T = 4096`, `--stage1-niah-mix-prob 0.20`, `--niah-mix-prob 0.15`, and `--niah-max-needles 3` (spanning early depths from `0.03 * T` upward). Peak training VRAM was `16.75 GiB`, exporting a `120.92 MiB` (`63.14M` params, `0.43%` of 14.8B across `40/40` layers) side-adapter.

Reproducible on any 24 GB GPU:

```bash
python scripts/distill_side_adapter.py --model Qwen/Qwen3-14B --load-in-4bit \
	--seq-len 1024 --stage3-seq-len 4096 --grad-checkpointing \
	--stage1-steps 500 --stage3-steps 200 --grad-accum 4 \
	--stage1-niah-mix-prob 0.20 --niah-mix-prob 0.15 --niah-max-needles 3 \
	--niah-haystack-glob 'src/ark_gdn/*.py' --niah-lengths 2000 4000 8000 16000 \
	--out-dir runs/qwen3_14b_nf4_s3_4096_mix15_m3

python scripts/eval_long_context.py --adapter-dir runs/qwen3_14b_nf4_s3_4096_mix15_m3 \
	--load-in-4bit --include-teacher --niah-lengths 16000 32000 \
	--ruler-lengths 4000 8000 16000 --threshold-scales 1.0 0.85
```

#### `Qwen/Qwen3-14B` held-out FineWeb-Edu PPL and 2K to 16K NIAH (`120.92 MiB` / `0.43%`, `16.75 GiB` peak train VRAM, `3.95x` cache savings at 2K)

| Mode | Global KV | Held-out PPL@1024 | Held-out PPL@2048 (vs Teacher) | Sparse-KV gap removed (1K / 2K) | 2K / 4K / 8K / 16K NIAH (Total) |
| --- | ---: | ---: | --- | ---: | --- |
| `teacher` (untouched HF NF4) | `100.0%` | `11.026` | `10.076` (`1.000x`) | n/a | `7/8, 8/8, 5/8, 8/8` (`28/32`) |
| `window_only` (`S=4, W=64`) | `0.0%` | `13.052` | `11.963` (`1.187x`) | n/a | `0/8, 0/8, 0/8, 0/8` (`0/32`) |
| `no_gdn_topk` (routed KV only) | `10.0%` | `12.287` | `11.586` (`1.150x`) | `0.0%` / `0.0%` | `4/8, 5/8, 5/8, 6/8` (`20/32`) |
| `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `11.368` | `10.411` (`1.033x`) | `72.9%` / `77.8%` | `6/8, 8/8, 7/8, 8/8` (`29/32`) |
| `ark_gdn_stream` (threshold + GDN) | `9.3%` | `11.370` | `10.422` (`1.034x`) | `72.7%` / `77.1%` | `7/8, 7/8, 8/8, 8/8` (`30/32`) |
| `ark_gdn_elastic15` (same 120.9 MiB file) | `15.0%` | `11.297` | `10.362` (`1.028x`) | `78.5%` / `81.1%` | `8/8, 8/8, 8/8, 8/8` (`32/32`) |

#### `Qwen/Qwen3-14B` streaming OOD 32K NIAH and RULER-style Multi-Key NIAH / Variable Tracking (`eval_long_context.py`)

| Arm | Avg global KV | 16K / 32K S-NIAH | 4K / 8K / 16K MK-NIAH (Total) | 4K / 8K / 16K 3-hop VT (Total) |
| --- | ---: | --- | --- | --- |
| `teacher_all_kv` (NF4 `all_kv`) | `100.0%` | `8/8, 8/8` (`16/16`) | `8/8, 8/8, 8/8` (`24/24`) | `4/4, 3/4, 4/4` (`11/12`) |
| `stream_scale_1.00` (calibrated) | `9.3%` to `10.9%` | `8/8, 8/8` (`16/16`) | `6/8, 5/8, 7/8` (`18/24`, `75.0%`) | `0/4, 0/4, 0/4` (`0/12`) |
| `stream_scale_0.85` (elastic, same file) | `12.2%` to `13.9%` | `7/8, 8/8` (`15/16`) | `6/8, 7/8, 7/8` (`20/24`, `83.3%`) | `0/4, 0/4, 0/4` (`0/12`) |

Across 2K through 32K (8x training length), `stream_scale_1.00` scores `38/40` (`95.0%`) on single-needle NIAH (`24/24` across OOD 8K to 32K) and `18/24` (`75.0%`) on 4-key MK-NIAH (`20/24` or `83.3%` at `scale = 0.85`, up from `2/8` at 4K on `Qwen3-4B` before early-depth and multi-needle mixing). The `0/12` score on 3-hop Variable Tracking exposes a concrete router boundary. Short single-mention statements (`# TRACE: Copy VAR_B = VAR_A.`) have no local token repetition inside `W_obs = 48`, so `win_mid` stays flat and multi-hop chains drop at least one hop.

#### End-to-end M3TiS RTX 3090 benchmark on `Qwen/Qwen3-14B` Q4 (`2K` to `256K`)

Measured end-to-end in M3TiS `DenseRopeEngine` on one NVIDIA RTX 3090 (`sm_86`, `18.37/23.56 GiB` free VRAM at start, Q4 weights `7,506 MiB` dense vs `7,626 MiB` with the `120.8 MiB` `Qwen3-14B` side-adapter, `3 x 128` decode windows, `thr_scale = 1.00`).

| Context | Dense decode (tok/s) | Ark-GDN decode (tok/s) | Decode gain | Prefill gain (Dense vs Ark tok/s) | Dense KV (MiB) | Ark-GDN state (MiB) | State gain (Retained) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 2,048 | `80.3` | `71.5` | `0.89x` | `0.86x` (`1,174.4` vs `1,010.5`) | `350.0` | `131.2` | `2.67x` (`12.7%`) |
| 8,192 | `62.7` | `68.8` | `1.10x` | `1.47x` (`625.0` vs `920.7`) | `1,310.0` | `261.9` | `5.00x` (`10.8%`) |
| 16,384 | `48.3` | `65.3` | `1.35x` | `2.13x` (`386.7` vs `824.1`) | `2,633.8` | `482.7` | `5.46x` (`11.4%`) |
| 32,768 | `33.5` | `59.7` | `1.78x` | `3.17x` (`217.6` vs `688.7`) | `5,193.8` | `762.3` | `6.81x` (`10.2%`) |
| 65,536 | `20.8` | `52.1` | `2.51x` | `4.58x` (`115.9` vs `530.6`) | `10,313.8` | `1,447.6` | `7.12x` (`9.0%`) |
| 131,072 | OOM | `42.7` | n/a | `377.5` tok/s | `20,543.1` eq | `2,530.1` | `8.12x` (`7.8%`) |
| 262,144 | OOM | `31.6` | n/a | `248.4` tok/s | `41,023.1` eq | `3,687.1` | `11.13x` (`5.9%`) |

Notes on the M3TiS Q4 benchmark:

- **End-to-end crossover at 8K and 256K headroom on 24 GB.** Decode breaks even below 8K (`1.10x` at 8K), reaches `2.51x` faster decode and `4.58x` faster prefill at 64K with `7.12x` smaller state, and runs `256K` context at `31.6 tok/s` in `3.60 GiB` total KV plus GDN state on a single RTX 3090 (where dense KV alone would need `40.06 GiB`, plus `7.33 GiB` of Q4 weights).
- **Q4 threshold sensitivity and unscaled RoPE ceiling.** On M3TiS's built-in 6-digit passkey preview (`"is: 847291."`), Q4 at `thr_scale = 1.00` recalled all six digits with an extra colon (`" 84:7291"`) from 2K to 64K (self-correcting at 8K). Lowering `--thr-scale` to `0.85` (`12.1%` to `12.2%` retention) restored exact `" 847291"` output at both 16K (`64.3 tok/s`, `509.7 MiB`, `5.04x` smaller) and 32K (`58.1 tok/s`, `942.3 MiB`, `5.44x` smaller). At 128K and 256K (`3.2x` and `6.4x` past `Qwen3-14B`'s `40,960` unscaled RoPE `max_position_embeddings`), speed and VRAM measurements are valid, while passkey recall degrades without YaRN scaling.

### Path B v2 FineWeb-Edu 4K scaling and retrieval-mix A/B (`Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`)

Measured on one NVIDIA RTX 3090 (`sm_86`, `S = 4`, `W = 64`, `block_span = 16`, `kv_budget = 10%`, `stage1 = 400` steps at `T = 1024`, `--grad-checkpointing`, streaming `HuggingFaceFW/fineweb-edu` `sample-10BT`). `Qwen3-1.7B` ran `stage3 = 250 x 4` steps at `T = 4096` (`34.42 MiB` / `1.03%` sidecar across `28/28` layers, `8.18 GiB` peak VRAM, `~38m` per arm). `Qwen3-4B` ran `stage3 = 180 x 4` steps at `T = 4096` (`63.40 MiB` / `0.81%` sidecar across `36/36` layers, `13.01 GiB` peak VRAM, `~56m` per arm). Reproducible on any 24 GB GPU with `python scripts/distill_side_adapter.py --model Qwen/Qwen3-4B --seq-len 1024 --stage3-seq-len 4096 --grad-checkpointing --stage1-steps 400 --stage3-steps 180 --niah-mix-prob 0.10 --niah-haystack-glob 'src/ark_gdn/*.py' --niah-lengths 2000 4000 8000` (replace `--model` and `--niah-mix-prob` for each arm).

#### `Qwen/Qwen3-1.7B` (`34.42 MiB` / `1.03%`, `8.18 GiB` peak VRAM, `3.98x` cache savings at 2K)

| Arm (`mix`) | Mode | Global KV | Held-out PPL@1024 | Held-out PPL@2048 (vs Teacher) | Sparse-KV gap removed (1K / 2K) | 2K / 4K / 8K NIAH (Total) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| baseline | `teacher` (untouched HF) | `100.0%` | `17.336` | `17.417` (`1.000x`) | n/a | `8/8, 8/8, 8/8` (`24/24`) |
| baseline | `window_only` (`S=4, W=64`) | `0.0%` | `20.550` | `20.581` (`1.182x`) | n/a | `0/8, 0/8, 0/8` (`0/24`) |
| `0.0` | `no_gdn_topk` (routed KV only) | `10.0%` | `19.365` | `19.625` (`1.127x`) | `0.0%` / `0.0%` | `3/8, 5/8, 2/8` (`10/24`) |
| `0.0` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `17.995` | `17.658` (`1.014x`) | `67.5%` / `89.1%` | `4/8, 6/8, 4/8` (`14/24`) |
| `0.0` | `ark_gdn_stream` (threshold + GDN) | `9.3%` | `17.924` | `17.708` (`1.017x`) | `71.0%` / `86.8%` | `4/8, 5/8, 5/8` (`14/24`) |
| `0.0` | `ark_gdn_elastic15` (same 34.4 MiB file) | `15.0%` | `17.830` | `17.500` (`1.005x`) | `75.7%` / `96.2%` | `6/8, 7/8, 5/8` (`18/24`) |
| `0.10` | `no_gdn_topk` (routed KV only) | `10.0%` | `19.357` | `19.637` (`1.127x`) | `0.0%` / `0.0%` | `3/8, 5/8, 4/8` (`12/24`) |
| `0.10` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `18.048` | `17.714` (`1.017x`) | `64.8%` / `86.6%` | `5/8, 7/8, 5/8` (`17/24`) |
| `0.10` | `ark_gdn_stream` (threshold + GDN) | `9.1%` | `17.978` | `17.745` (`1.019x`) | `68.2%` / `85.2%` | `4/8, 7/8, 4/8` (`15/24`) |
| `0.10` | `ark_gdn_elastic15` (same 34.4 MiB file) | `15.0%` | `17.913` | `17.617` (`1.011x`) | `71.4%` / `91.0%` | `6/8, 7/8, 6/8` (`19/24`) |

#### `Qwen/Qwen3-4B` (`63.40 MiB` / `0.81%`, `13.01 GiB` peak VRAM, `3.89x` cache savings at 2K)

| Arm (`mix`) | Mode | Global KV | Held-out PPL@1024 | Held-out PPL@2048 (vs Teacher) | Sparse-KV gap removed (1K / 2K) | 2K / 4K / 8K NIAH (Total) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| baseline | `teacher` (untouched HF) | `100.0%` | `14.661` | `14.170` (`1.000x`) | n/a | `8/8, 8/8, 8/8` (`24/24`) |
| baseline | `window_only` (`S=4, W=64`) | `0.0%` | `17.340` | `16.792` (`1.185x`) | n/a | `0/8, 0/8, 0/8` (`0/24`) |
| `0.0` | `no_gdn_topk` (routed KV only) | `10.0%` | `16.519` | `16.033` (`1.131x`) | `0.0%` / `0.0%` | `4/8, 6/8, 6/8` (`16/24`) |
| `0.0` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `15.083` | `14.453` (`1.020x`) | `77.3%` / `84.8%` | `3/8, 6/8, 6/8` (`15/24`) |
| `0.0` | `ark_gdn_stream` (threshold + GDN) | `10.1%` | `15.034` | `14.447` (`1.020x`) | `79.9%` / `85.1%` | `4/8, 6/8, 6/8` (`16/24`) |
| `0.0` | `ark_gdn_elastic15` (same 63.4 MiB file) | `15.0%` | `14.945` | `14.390` (`1.016x`) | `84.7%` / `88.2%` | `6/8, 8/8, 8/8` (`22/24`) |
| `0.10` | `no_gdn_topk` (routed KV only) | `10.0%` | `16.526` | `16.052` (`1.133x`) | `0.0%` / `0.0%` | `3/8, 7/8, 5/8` (`15/24`) |
| `0.10` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `15.012` | `14.334` (`1.012x`) | `81.2%` / `91.3%` | `4/8, 6/8, 7/8` (`17/24`) |
| `0.10` | `ark_gdn_stream` (threshold + GDN) | `10.2%` | `14.988` | `14.343` (`1.012x`) | `82.5%` / `90.8%` | `5/8, 5/8, 7/8` (`17/24`) |
| `0.10` | `ark_gdn_elastic15` (same 63.4 MiB file) | `15.0%` | `14.886` | `14.230` (`1.004x`) | `87.9%` / `96.8%` | `6/8, 7/8, 8/8` (`21/24`) |

Measured findings across `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`:

- **Scaling shrinks the sidecar and improves retrieval; PPL gap removal improves with scale at `mix = 0.10`.** Moving from `1.7B` to `4B` reduces relative sidecar size (`1.03%` to `0.81%`). At matched `mix = 0.0`, elastic `15%` NIAH rises from `18/24` to `22/24` (`91.7%`, scoring `8/8` at both 4K and OOD 8K with zero synthetic retrieval training), while streaming 2K sparse-KV PPL gap removal is `86.8%` (`1.017x`) on `1.7B` and `85.1%` (`1.020x`) on `4B`. At matched `mix = 0.10`, streaming 2K gap removal improves from `85.2%` (`1.019x`) on `1.7B` to `90.8%` (`1.012x`) on `4B`, and `8K` streaming NIAH rises from `4/8` to `7/8`.
- **Disjoint synthetic retrieval mixing (`--niah-mix-prob 0.10`) improves 10% KV NIAH on both scales.** On `1.7B`, `0.10` mixing raises `ark_gdn_topk` from `14/24` to `17/24`, `ark_gdn_stream` at 4K from `5/8` to `7/8`, and `elastic15` to `19/24` at a `+0.037` streaming `PPL@2048` cost. On `4B`, `0.10` mixing improves both metrics: `ark_gdn_stream` rises to `17/24` (`7/8` at OOD 8K) and tightens streaming `PPL@2048` from `14.447` to `14.343`, while `elastic15` reaches `14.230` (`1.004x` teacher, `+0.060` PPL, `96.8%` gap removed) and `8/8` at 8K.
- **Single-GPU 4K training footprint.** With `--grad-checkpointing` and single-backbone GPU staging, 4K Stage 3 peaks at `8.18 GiB` on `Qwen3-1.7B` and `13.01 GiB` on `Qwen3-4B` on one RTX 3090.

### Cross-family Path B v2 validation on Gemma 3 (`unsloth/gemma-3-1b-pt` and `unsloth/gemma-3-4b-pt`)

Measured on one NVIDIA RTX 3090 (`sm_86`, `S = 4`, `W = 64`, `block_span = 16`, `kv_budget = 10%`, `stage1 = 400` at `T = 1024`, `stage3 = 200 x 4` for 1B and `150 x 4` for 4B at `T = 4096`, `--grad-checkpointing`, `--niah-mix-prob 0.10`, BOS-aligned `FineWeb-Edu` sequences). Gemma 3 uses 5:1 sliding/global attention (`W_slide = 512` on 1B, `1024` on 4B), `+1` `Gemma3RMSNorm`, `sqrt(H)` embedding scaling, four layer norms, GeGLU, `head_dim = 256`, and split local/global RoPE (linear `factor = 8.0` on 4B). Native sliding layers stay frozen and `O(1)`; side-adapters attach only to the `4/26` global layers on 1B (`2.19 MiB` / `0.11%`, `9.46 GiB` peak VRAM, `1.42x` cache savings at 2K, `13m32s`) and `5/34` global layers on 4B (`6.64 MiB` / `0.09%`, `15.40 GiB` peak VRAM, `1.20x` cache savings at 2K, `27m31s`).

| Model (global channels) | Mode | Global KV (adapted layers) | Held-out PPL@1024 | Held-out PPL@2048 (vs Teacher) | Sparse-KV gap removed (1K / 2K) | 2K / 4K / 8K NIAH (Total) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `gemma-3-1b-pt` (`4L x 1 KV = 4` MQA) | `teacher` (untouched HF) | `100.0%` | `12.115` | `11.727` (`1.000x`) | n/a | `8/8, 8/8, 8/8` (`24/24`) |
| `gemma-3-1b-pt` (`2.19 MiB` / `0.11%`) | `window_only` (`S=4, W=64`) | `0.0%` | `13.263` | `12.731` (`1.086x`) | n/a | `0/8, 0/8, 0/8` (`0/24`) |
| `gemma-3-1b-pt` | `no_gdn_topk` (routed KV only) | `10.0%` | `12.936` | `12.472` (`1.064x`) | `0.0%` / `0.0%` | `0/8, 0/8, 0/8` (`0/24`) |
| `gemma-3-1b-pt` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `12.452` | `11.960` (`1.020x`) | `59.0%` / `68.7%` | `0/8, 0/8, 0/8` (`0/24`) |
| `gemma-3-1b-pt` | `ark_gdn_stream` (threshold + GDN) | `8.6%` | `12.500` | `11.960` (`1.020x`) | `53.1%` / `68.7%` | `0/8, 0/8, 0/8` (`0/24`) |
| `gemma-3-1b-pt` | `ark_gdn_elastic15` (same 2.19 MiB file) | `15.0%` | `12.421` | `11.937` (`1.018x`) | `62.7%` / `71.8%` | `0/8, 3/8, 2/8` (`5/24`) |
| `gemma-3-4b-pt` (`5L x 4 KV = 20` GQA) | `teacher` (untouched HF) | `100.0%` | `9.304` | `8.697` (`1.000x`) | n/a | `8/8, 8/8, 8/8` (`24/24`) |
| `gemma-3-4b-pt` (`6.64 MiB` / `0.09%`) | `window_only` (`S=4, W=64`) | `0.0%` | `9.785` | `9.201` (`1.058x`) | n/a | `0/8, 0/8, 0/8` (`0/24`) |
| `gemma-3-4b-pt` | `no_gdn_topk` (routed KV only) | `10.0%` | `9.615` | `9.091` (`1.045x`) | `0.0%` / `0.0%` | `2/8, 2/8, 2/8` (`6/24`) |
| `gemma-3-4b-pt` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `9.456` | `8.829` (`1.015x`) | `51.1%` / `66.5%` | `2/8, 1/8, 2/8` (`5/24`) |
| `gemma-3-4b-pt` | `ark_gdn_stream` (threshold + GDN) | `10.6%` | `9.460` | `8.824` (`1.015x`) | `49.8%` / `67.8%` | `4/8, 1/8, 1/8` (`6/24`) |
| `gemma-3-4b-pt` | `ark_gdn_elastic15` (same 6.64 MiB file) | `15.0%` | `9.438` | `8.825` (`1.015x`) | `56.9%` / `67.5%` | `3/8, 4/8, 3/8` (`10/24`) |

Cross-family findings on Gemma 3:

- **Perplexity recovery transfers directly across families.** Attaching a `0.09%` to `0.11%` Block-Exit Ark-GDN side-adapter only to Gemma 3's global layers removes `67.8%` to `68.7%` of the 2K sparse-KV perplexity gap in true streaming mode (`1.020x` teacher on 1B, `1.015x` teacher on 4B).
- **Pre-hybridized models trade global head redundancy for lower NIAH at 10% global budget.** Unlike Qwen3 (`224` global KV routing channels on 1.7B, `288` on 4B), Gemma 3 already converted `85%` of its layers to sliding windows during pretraining, leaving `4` MQA channels on 1B (`0/24` at 10%, `5/24` at 15%) and `20` GQA channels on 4B (`4/8` at 2K streaming, `10/24` at 15%). Because `29/34` layers on 4B already cap at `1024` tokens, keeping a `15%` to `25%` global budget on the 5 global layers still uses only `~2%` to `4%` of equivalent all-global KV at long context.
- **BOS alignment matters for BOS-pretrained models.** In the two saved `gemma-3-4b-pt` `mix = 0.10` runs (`runs/gemma3_4b_fineweb_s3_4096_mix10` without `<bos>` vs `runs/gemma3_4b_fineweb_s3_4096_bos_mix10` with `<bos>`), omitting `<bos>` at index 0 degrades teacher `PPL@2048` from `8.697` to `12.978` and leaves a train-eval mismatch against BOS-prefixed NIAH prompts. Prepending `bos_token_id` consistently across training, calibration, and eval reduced Stage 3 `teacher_kl` from `0.1739` to `0.0428` at start (`4.1x` lower) and from `0.1124` to `0.0413` at end (`2.7x` lower).

### Path B v2 quick 3-minute local smoke (`Qwen/Qwen3-0.6B` vs `Qwen/Qwen3-1.7B`)

Earlier 3-minute runs on one RTX 3090 (`stage1 = 200`, `stage3 = 80 x 4` at `T = 1024`, ~530K tokens on a held-out local code and markdown split, without `--grad-checkpointing`) comparing model scale:

| Model | Side-adapter size | Peak train VRAM | Train time | Mode | Global KV | PPL@1024 | OOD PPL@2048 | Streaming 2K NIAH |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3-0.6B` (608.3M total) | `12.22M` (`2.01%`, `23.48 MiB`) | `8.34 GiB` | `2m45s` | `teacher` (untouched HF) | `100.0%` | `4.300` | `3.460` | `8/8` |
| `Qwen/Qwen3-0.6B` | `23.48 MiB` | `8.34 GiB` | `2m45s` | `window_only` (`S=4, W=64`) | `0.0%` | `6.926` | `6.756` | `0/8` |
| `Qwen/Qwen3-0.6B` | `23.48 MiB` | `8.34 GiB` | `2m45s` | `no_gdn_topk` (routed KV only) | `10.0%` | `6.188` | `5.654` | `6/8` |
| `Qwen/Qwen3-0.6B` | `23.48 MiB` | `8.34 GiB` | `2m45s` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `5.367` | `4.737` | `6/8` |
| `Qwen/Qwen3-0.6B` | `23.48 MiB` | `8.34 GiB` | `2m45s` | `ark_gdn_stream` (threshold + GDN) | `8.4%` | `5.343` | `4.775` | `4/8` |
| `Qwen/Qwen3-0.6B` | same file | `8.34 GiB` | `0s` | `ark_gdn_elastic15` (topk 15%) | `15.0%` | `5.188` | `4.499` | `5/8` |
| `Qwen/Qwen3-1.7B` (1,738.5M total) | `17.96M` (`1.03%`, `34.42 MiB`) | `11.28 GiB` | `3m15s` | `teacher` (untouched HF) | `100.0%` | `3.903` | `3.178` | `8/8` |
| `Qwen/Qwen3-1.7B` | `34.42 MiB` | `11.28 GiB` | `3m15s` | `window_only` (`S=4, W=64`) | `0.0%` | `5.975` | `5.848` | `0/8` |
| `Qwen/Qwen3-1.7B` | `34.42 MiB` | `11.28 GiB` | `3m15s` | `no_gdn_topk` (routed KV only) | `10.0%` | `5.337` | `4.961` | `3/8` |
| `Qwen/Qwen3-1.7B` | `34.42 MiB` | `11.28 GiB` | `3m15s` | `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `4.373` | `3.884` | `4/8` |
| `Qwen/Qwen3-1.7B` | `34.42 MiB` | `11.28 GiB` | `3m15s` | `ark_gdn_stream` (threshold + GDN) | `8.6%` | `4.356` | `3.919` | `3/8` |
| `Qwen/Qwen3-1.7B` | same file | `11.28 GiB` | `0s` | `ark_gdn_elastic15` (topk 15%) | `15.0%` | `4.249` | `3.649` | `5/8` |

Key measured findings from these two runs:

- **Complementary signed-V GDN removes 42% to 67% of the sparse-KV PPL gap.** On `Qwen/Qwen3-1.7B`, adding the complementary GDN branch removes 67.2% of the gap at 1K (`5.337` to `4.373`, `-0.964`, `1.12x` teacher) and 60.4% at OOD 2K (`4.961` to `3.884`, `-1.077`, `1.22x` teacher), while improving 2K NIAH from `3/8` to `4/8`. On `Qwen/Qwen3-0.6B`, GDN removes 43.5% at 1K and 41.8% at OOD 2K (`5.654` to `4.737`, `-0.917`) while matching `no_gdn_topk` at `6/8` on 2K NIAH.
- **Scaling improves both efficiency and quality.** Moving from `0.6B` to `1.7B` halves relative side-adapter size (`2.01%` to `1.03%`) and narrows the streaming PPL gap to teacher (`1.24x` to `1.12x` at 1K, `1.38x` to `1.23x` at OOD 2K).
- **Single-GPU training footprint.** Offloading the HF teacher to CPU during training keeps peak VRAM at `8.34 GiB` (`0.6B`) and `11.28 GiB` (`1.7B`) without checkpointing at `T = 1024`. Enabling `--grad-checkpointing` drops `0.6B` peak VRAM to `3.91 GiB` even at `--stage3-seq-len 2048`.

### BlockExitArkCache real VRAM and attention-kernel latency vs fair GQA dense KV

Measured on one NVIDIA RTX 3090 (`sm_86`, BF16 KV, FP32 GDN state, `B = 4`, `L = 28`, `16Q / 8KV`, `D = 128` matching `Qwen3-0.6B` and `Qwen3-1.7B`, `S = 4`, `W = 64`, heterogeneous per-head global retention averaging `10%`). Reproducible with `python scripts/bench_cache_vram.py --cache-type block_exit --layers 28 --heads 16 --kv-heads 8 --head-dim 128 --batch-size 4`.

| Context | BlockExitArkCache (MiB) | Dense GQA KV (MiB) | VRAM gain | Attn+GDN kernels ms/L | Dense GQA SDPA ms/L | Kernel gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 227.04 | 896.00 | 3.95x | 0.195 | 0.050 | 0.26x |
| 8,192 | 563.20 | 3,584.00 | 6.36x | 0.178 | 0.164 | 0.92x |
| 16,384 | 1,011.42 | 7,168.00 | 7.09x | 0.175 | 0.317 | 1.81x |
| 32,768 | 1,907.86 | 14,336.00 | 7.51x | 0.243 | 0.618 | 2.54x |
| 65,536 | 3,700.73 | 28,672.00 | 7.75x | 0.468 | 1.223 | 2.61x |

At 64K context and `B = 4`, `BlockExitArkCache` holds all 28 layers in `3.61 GiB` vs `28.0 GiB` for dense GQA KV (`7.75x` compression, saving `24.4 GiB`). The latency column times the attention and GDN decode kernels only (`gdn_decode_step` + sink/ring SDPA + paged global decode, `0.468 ms/L` vs `1.223 ms/L` dense SDPA at 64K); full eager Python `_forward_decode` adds ~`1.6 to 1.9 ms/L` of unfused ring-buffer and router Python overhead, which requires fused C++/CUDA kernels in M3TiS to capture end-to-end.

### PagedArkCache real VRAM vs fair GQA dense KV (Path A 2B geometry)

Measured on one NVIDIA RTX 3090 (`sm_86`, BF16 KV, FP32 GDN state, `B = 4`, `L = 28`, `20Q / 4KV`, `D = 128`, heterogeneous per-head retention averaging `10%`). Reproducible with `python scripts/bench_cache_vram.py`.

| Context | Ark-GDN allocated (MiB) | Dense GQA KV (MiB) | VRAM gain | Ark eager ms/L | Dense GQA SDPA ms/L | Attn gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 84.03 | 448.00 | 5.33x | 0.157 | 0.032 | 0.20x |
| 8,192 | 252.11 | 1,792.00 | 7.11x | 0.155 | 0.092 | 0.59x |
| 16,384 | 476.22 | 3,584.00 | 7.53x | 0.153 | 0.166 | 1.08x |
| 32,768 | 924.44 | 7,168.00 | 7.75x | 0.245 | 0.318 | 1.30x |
| 65,536 | 1,820.88 | 14,336.00 | 7.87x | 0.424 | 0.622 | 1.47x |

### Path A 3-seed leak-free multi-key recall bakeoff (`tiny` 3.1M, 800 steps)

One 3-seed sample (`42, 43, 44`) on RTX 3090 with answer tokens hidden behind a fixed placeholder token in `input_ids` so earlier queries cannot eliminate values for later queries (`T = 128` train with 8 distinct pairs, exact no-binding floor `12.5%`; `T = 256` OOD with 12 distinct pairs, exact floor `8.3%`; `batch = 64`, `lr = 1.5e-3`, `kv_budget = 18%`). Re-run with `python scripts/bench_multikey.py --steps 800 --seeds 42 43 44` (outcomes vary run to run even at a fixed seed due to non-deterministic GPU reductions and grokking variance at 800 steps).

| Arm | Pos | Params | ID Acc per seed (floor 12.5%) | Mean ID | OOD Acc per seed (floor 8.3%) | Mean OOD | KV kept | Needle KV | Noise KV | All-Rec (mean) | All-KV (mean) | Mean time |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ark_gdn` | RoPE | 3.18M | 100.0 / 99.3 / 13.1% | 70.8% | 99.5 / 97.0 / 8.8% | 68.4% | 21.4% | 49.2% | 20.2% | 65.3% | 12.4% | 39.9s |
| `ark_gdn_excl` | RoPE | 3.18M | 18.5 / 99.5 / 12.6% | 43.5% | 14.2 / 96.2 / 8.2% | 39.6% | 22.0% | 37.6% | 23.0% | 39.1% | 11.2% | 41.6s |
| `ark_v1` | FoX | 3.16M | 12.3 / 7.7 / 7.3% | 9.1% | 8.3 / 5.9 / 6.5% | 6.9% | 20.9% | 52.2% | 17.2% | 3.5% | 9.1% | 57.3s |
| `gdn_hybrid` (1:4) | RoPE/GDN | 3.11M | 13.5 / 3.2 / 99.9% | 38.9% | 11.4 / 3.3 / 98.8% | 37.8% | 25.0% | n/a | n/a | n/a | n/a | 24.0s |
| `gdn_only` | GDN | 3.11M | 99.9 / 7.6 / 73.5% | 60.3% | 98.6 / 6.6 / 57.1% | 54.1% | 0.0% | n/a | n/a | n/a | n/a | 25.6s |
| `full_attn` | RoPE | 3.10M | 12.3 / 12.7 / 12.7% | 12.6% | 8.4 / 8.1 / 8.1% | 8.2% | 100.0% | n/a | n/a | n/a | n/a | 18.0s |

Measured observations and limits of this 3.1M smoke run:

- **High run-to-run and seed variance at 800 steps:** every GDN-bearing arm shows binary grokking (`~100%` or floor) and can flip across re-runs even at the same seed, so per-arm means at `n = 3` are noisy and do not rank `ark_gdn`, `ark_gdn_excl`, `gdn_hybrid`, and `gdn_only`. Across repeated 3-seed runs, `ark_v1` and `full_attn` consistently stay at or below the floor at 800 steps.
- **GDN carries most of the 8-pair recall:** whenever `ark_gdn` snaps to `~99% to 100%` ID, forcing `all_recurrent` already retains `91.9% to 99.7%`, while `all_kv` stays near the `12.5%` floor (`12.1% to 12.6%`). Needle-vs-noise KV ratios vary widely across seeds and runs and do not establish selective KV recall on this 8-pair task.
- **Throughput:** `ark_gdn` trains `~1.3x to 1.4x` faster than `ark_v1` on Ampere `sm_86` (`39.9s` vs `57.3s` uncontended above; `39.5s` vs `51.6s` under GPU contention).
- **Open hypothesis for Colab scale:** 8 pairs fit inside GDN's `32 x 32` per-head state (`tiny` `head_dim = 32`) without saturating it. Testing whether routed exponential KV separates `ark_gdn` from `gdn_only` once associative load exceeds GDN state capacity (larger pair counts and 150M/400M FineWeb-Edu plus RULER) is the next step on Colab.

## Colab workflow (Path A and Path B v2)

1. Open `notebooks/02_path_b_distill_qwen_colab.ipynb` on a Colab L4, A100, or H100 runtime to run `scripts/distill_side_adapter.py` on `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-14B` (with `--load-in-4bit`), `unsloth/gemma-3-1b-pt`, or `unsloth/gemma-3-4b-pt` over streaming `HuggingFaceFW/fineweb-edu` with decoupled `--stage3-seq-len 4096`, `--grad-checkpointing`, atomic Drive checkpointing (`--save-every`, `--resume`), V3 router controls (`--router-sem-mode`, `--router-sem-scale`, `--router-hnov-scale`), optional disjoint synthetic retrieval and alias-chain mixing (`--stage1-niah-mix-prob`, `--niah-mix-prob`, `--niah-max-needles`, `--niah-chain-prob`), and multi-length streaming NIAH (`--niah-lengths 2000 4000 8000 16000`), exporting `ark_gdn_adapter.safetensors` + `adapter_config.json` (`m3tis_adapter_version: 2` for V3, `1` for legacy `tanh`) for M3TiS. Run `scripts/eval_long_context.py` afterward for 32K single-needle NIAH and RULER MK-NIAH / VT scoring (with `--fineweb-haystack` for prose RULER).
2. Open `notebooks/01_path_a_ark_gdn_colab.ipynb` on a Colab A100/H100 runtime to run the 3-seed multi-key bakeoff, VRAM benchmark, and 150M/400M FineWeb-Edu training (`B = 4 x grad-accum = 16` uses `~28 GiB` allocated / `~33 GiB` reserved with Qwen's 151K vocab, fitting a 40 GB A100).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
