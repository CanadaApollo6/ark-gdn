# ark-gdn

Research codebase for **Ark v2 (Ark-GDN)**, extending Attention Routing Kernels ([arXiv:2612.06276](https://arxiv.org/abs/2612.06276)) from scalar linear attention to Gated DeltaNet (GDN), RoPE-compatible exponential routing, dynamically paged KV allocation, and frozen-backbone side-adapter distillation of pretrained Hugging Face models for M3TiS.

## Core design

Ark v1 routes each `(layer, kv_head, token)` entry either to a packed exponential KV cache or to a positive linear-attention state (`1 + elu`). Because linear weights are strictly positive, both branches share one scalar partition function `Z = Z_exp + Z_lin` and one probability simplex for KL router distillation.

Gated DeltaNet uses a signed Householder overwrite step `S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`. It has no positive scalar partition function `Z_gdn` and no simplex distribution `P_gdn`. This repository provides two architectures built on the same Triton packed-attention, `fla` GDN, and `PagedLayerKV` primitives:

### 1. Block-Exit Ark-GDN frozen-backbone side-adapter (Path B v2, recommended for pretrained models)

`src/ark_gdn/block_exit.py` converts pretrained RoPE Transformers (Llama, Qwen2, and Qwen3) while keeping 100% of base weights (`embed_tokens`, norms, `Q/K/V/O`, MLPs, and `lm_head`) frozen in BF16. Only a ~1% to 2% side-adapter (`23.48 MiB` on `Qwen/Qwen3-0.6B`, `34.42 MiB` on `Qwen/Qwen3-1.7B`) is trained and exported:

1. **Exact disjoint causal partition with FP32 prefill-to-decode parity.** At every position `t`, the exact RoPE softmax set `E(t)` is the union of `S = 4` sink tokens, a `W = 64` local sliding ring (computed in `O(T * (S + W))` memory with zero `O(T^2)` allocation), and promoted global blocks `{j <= t - W : keep[block(j)]}` stored in `PagedLayerKV`. Prefill-to-decode parity is exact in FP32 (`~1e-6` max error; tested to `< 1e-4`) and approximate in BF16 because hard-threshold block decisions can flip on near-threshold blocks under BF16 rounding.
2. **Causal block-exit router (`block_span = 16`, `W_obs = W - block_span = 48`).** Because `W_obs = W - block_span`, every token in a 16-token block completes its local observation window `[j + 4, j + W_obs)` strictly before the block's first token exits the `W`-token local ring. Each block is scored causally from `O(D)` non-RoPE key novelty `1 - cos(k_j, running_mean(k_{<j}))`, realized local window reuse `win_mid`, `log(||v_j||_2)`, and a bounded `0.4 * tanh(router_proj(x_j))` residual, pooled by top-2 mean and causally running-z-scored (`z_blk`) so streaming thresholds hold steady across domains and context lengths.
3. **Complementary `W`-delayed signed-V GDN.** Evicted tokens `D(t) = {S <= j <= t - W : ~keep[block(j)]}` enter a `W`-delayed shared-state GDN (`H_kv` states) with signed values (no `SiLU`), zero-initialized low-rank `q/k/v` adapters (`64/64/32`), and learnable per-channel output scale initialized to `sqrt(head_dim)`.
4. **Decayed effective count merge gate.** Exact attention `(O_E, log Z_E)` and GDN output `O_gdn` merge via `w_E(t) = sigmoid(ms * (log Z_E(t) - log1p(d_eff(t)) - s_gdn(x_t)))` when `d_eff(t) > 1e-6`, else `1.0`, where `d_eff(t) = exp(g_{t-W}) * d_eff(t - 1) + 1[t - W in D]` tracks the effective decayed token count alive inside the GDN state so the gate does not drift with unbounded sequence length.
5. **Two-stage frozen-backbone distillation and tiny sidecar export.** Stage 1 trains the router against oracle peak attention (`max_t P(t, j)`) and fits the complementary GDN to exact evicted attention `O_D` in `O(1)`-layer VRAM. Stage 3 runs pure teacher-KL recovery (`labels=None`) over only the GDN and merge-gate parameters while parking the HF teacher on CPU (`student(..., force_routing="all_kv")` is exact on the frozen backbone). `export_side_adapter` writes `ark_gdn_adapter.safetensors` and `adapter_config.json` (`m3tis_adapter_version: 1`). The same exported file runs elastically at 10% or 15% global KV without retraining.

### 2. From-scratch and full-model Ark-GDN (Path A and Path B v1)

`src/ark_gdn/layer.py` and `src/ark_gdn/model.py` implement from-scratch `ArkGDNForCausalLM` and legacy full-model Path B conversion (`scripts/distill_hf.py`):

1. **Continuous GDN with routed KV overflow (`gdn_exclusive_mask=False` default).** Hard-masking `beta_eff = beta * (1 - keep_mask)` preserves exact decay (`5.96e-8` max FP32 error) and remains selectable via `gdn_exclusive_mask=True` (`ark_gdn_excl` in the bakeoff).
2. **Symmetric branch normalization and length-invariant log-mean-exp gating.** Both branches pass through per-head `RMSNorm` (`exp_branch_norm`, `gdn_branch_norm`) when `use_output_norm=True`. The merge gate compares `lse_excess = lse_exp - log(max(|R(t)|, 1))` against a learned query-conditioned threshold `s_gdn`.
3. **GDN-residual-weighted spike-aware KL router loss.** On `|Q|` sampled queries per sequence, the router minimizes `gdn_weight * KL(P_exp || r_tilde P_exp + (1 - r_tilde) P_bg)` where `P_bg = softmax(0.25 * logits)` shares the positional geometry (RoPE or FoX) of `P_exp`.
4. **Portable Ampere, Ada, and Hopper kernels.** All Triton packed/paged kernels and `fla` GDN paths run on `sm_80`, `sm_86` (RTX 3090), `sm_89` (L4), and `sm_90` (H100).
5. **Step-0 RoPE preservation.** Both `convert_hf_causal_lm` and `convert_hf_to_block_exit_adapter` keep standard unscaled RoPE and reject unsupported `rope_scaling` types. On `Qwen/Qwen3-0.6B` (`T = 1024`, `force_routing="all_kv"`), step-0 parity is `0.00138` max / `6e-6` mean / `100.0%` argmax in FP32, and `0.0524` mean / `0.00114` KL / `98.34%` argmax under BF16 autocast (close to the teacher's own FP32-vs-BF16 noise floor of `0.0398` mean / `0.00075` KL / `97.5% to 98.0%` argmax).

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
| `scripts/distill_side_adapter.py` | Path B v2 CLI to train, calibrate, evaluate (1K/2K PPL and streaming 2K NIAH), and export a frozen-backbone side-adapter. |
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

The 43-test suite verifies Triton packed causal attention forward and backward parity (including `dLSE`, FoX decay, and multi-K-tile interior fast paths with over 600 retained keys), `BlockExitArkGDN` chunked `O(T * (S + W))` base attention, exact FP32 prefill-to-decode parity (`~1e-6`, asserted `< 1e-4`) across sink, ring, mid-block, and multi-block splits plus BF16 CUDA parity across all routing modes, `_decayed_evicted_count` forward and backward finiteness, mixed BF16-backbone / FP32-adapter inference without autocast, gradient checkpointing exact gradient parity, training callbacks and atomic checkpoint resume, API guards (cached `topk` rejection, Stage 1 zero-drop safety, side-adapter config validation), frozen-backbone bit-identity and side-adapter export/reload parity on HF `Qwen3ForCausalLM`, `BlockExitArkCache` and `PagedArkCache` VRAM compression, `RotaryEmbedding` device-migration cache sizing, `beta = 0` GDN decay exactness, `chunked_logit_kl` parity, and Path B v1 3-stage distillation.

## Measured RTX 3090 results

### Path B v2 FineWeb-Edu 4K scaling on `Qwen/Qwen3-1.7B`

Measured on one NVIDIA RTX 3090 (`sm_86`, `S = 4`, `W = 64`, `block_span = 16`, `kv_budget = 10%`, `stage1 = 400` steps at `T = 1024`, `stage3 = 250 x 4` grad-accum pure-KL steps at `T = 4096` with `--grad-checkpointing`, `niah_mix_prob = 0.0`, ~4.5M streaming `HuggingFaceFW/fineweb-edu` tokens, `34.42 MiB` / `1.03%` sidecar, `8.18 GiB` peak training VRAM, `38m42s` wall time including eval). Reproducible on any 24 GB GPU with `python scripts/distill_side_adapter.py --model Qwen/Qwen3-1.7B --seq-len 1024 --stage3-seq-len 4096 --grad-checkpointing --stage1-steps 400 --stage3-steps 250 --niah-haystack-glob 'src/ark_gdn/*.py' --niah-lengths 2000 4000 8000`.

| Mode | Global KV | Held-out PPL@1024 | vs Teacher | Held-out PPL@2048 | vs Teacher | Sparse-KV gap removed (1K / 2K) | 2K NIAH | 4K NIAH | 8K NIAH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `teacher` (untouched HF) | `100.0%` | `17.336` | `1.000x` | `17.417` | `1.000x` | n/a | `8/8` | `8/8` | `8/8` |
| `window_only` (`S=4, W=64`) | `0.0%` | `20.550` | `1.185x` | `20.581` | `1.182x` | n/a | `0/8` | `0/8` | `0/8` |
| `no_gdn_topk` (routed KV only) | `10.0%` | `19.365` | `1.117x` | `19.625` | `1.127x` | `0%` / `0%` | `3/8` | `5/8` | `2/8` |
| `ark_gdn_topk` (KV + signed-V GDN) | `10.0%` | `17.995` | `1.038x` | `17.658` | `1.014x` | `67.5%` / `89.1%` | `4/8` | `6/8` | `4/8` |
| `ark_gdn_stream` (threshold + GDN) | `9.3%` | `17.924` | `1.034x` | `17.708` | `1.017x` | `71.0%` / `86.8%` | `4/8` | `5/8` | `5/8` |
| `ark_gdn_elastic15` (same 34.4 MiB file) | `15.0%` | `17.830` | `1.028x` | `17.500` | `1.005x` | `75.7%` / `96.2%` | `6/8` | `7/8` | `5/8` |

Key measured findings from the 4K FineWeb-Edu run:

- **Near-teacher perplexity at 9% to 15% global KV.** Complementary signed-V GDN removes `89.1%` of the sparse-KV PPL gap at 2K (`19.625` to `17.658`, `1.014x` teacher) in `topk` mode and `86.8%` (`17.708`, `1.017x` teacher) in true streaming threshold mode (`9.3%` global KV). Raising the runtime budget of the same `34.42 MiB` file to `15%` reaches `17.500` (`1.005x` teacher, `+0.083` PPL, `96.2%` of the gap removed).
- **GDN improves multi-length streaming NIAH without synthetic retrieval training.** With `niah_mix_prob = 0.0`, `ark_gdn_topk` and `ark_gdn_stream` both beat `no_gdn_topk` at every evaluated length (`14/24` vs `10/24` across 2K, 4K, and OOD 8K; `ark_gdn_stream` scores `5/8` vs `2/8` at 8K), and elastic `15%` reaches `18/24` (`7/8` at 4K).
- **Single-GPU 4K training footprint.** With `--grad-checkpointing` and CPU teacher offload, 4K Stage 3 on `Qwen/Qwen3-1.7B` peaks at `8.18 GiB` allocated VRAM on one RTX 3090.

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
- **Next scaling experiments.** Testing `--niah-mix-prob 0.10` A/B runs on `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`, plus cross-family validation on Gemma models, are the next experiments before porting the fused `BlockExitArkGDN` decode kernel into M3TiS.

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

1. Open `notebooks/02_path_b_distill_qwen_colab.ipynb` on a Colab L4, A100, or H100 runtime to run `scripts/distill_side_adapter.py` on `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, or `Qwen/Qwen3-4B` over streaming `HuggingFaceFW/fineweb-edu` with decoupled `--stage3-seq-len 2048` or `4096`, `--grad-checkpointing`, atomic Drive checkpointing (`--save-every`, `--resume`), optional disjoint synthetic retrieval mixing (`--niah-mix-prob`), and multi-length streaming NIAH (`--niah-lengths 2000 4000 8000`), exporting `ark_gdn_adapter.safetensors` + `adapter_config.json` (`m3tis_adapter_version: 1`) for M3TiS.
2. Open `notebooks/01_path_a_ark_gdn_colab.ipynb` on a Colab A100/H100 runtime to run the 3-seed multi-key bakeoff, VRAM benchmark, and 150M/400M FineWeb-Edu training (`B = 4 x grad-accum = 16` uses `~28 GiB` allocated / `~33 GiB` reserved with Qwen's 151K vocab, fitting a 40 GB A100).

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
