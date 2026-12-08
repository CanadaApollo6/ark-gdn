# ark-gdn

Research codebase for **Ark v2 (Ark-GDN)**, extending Attention Routing Kernels ([arXiv:2612.06276](https://arxiv.org/abs/2612.06276)) from scalar linear attention to Gated DeltaNet (GDN), RoPE-compatible exponential routing, dynamically paged KV allocation, and 3-stage post-training distillation of pretrained Hugging Face models for M3TiS.

## Core design findings

Ark v1 routes each `(layer, kv_head, token)` entry either to a packed exponential KV cache or to a positive linear-attention state (`1 + elu`). Because linear weights are strictly positive, both branches share one scalar partition function `Z = Z_exp + Z_lin` and one probability simplex for KL router distillation.

Gated DeltaNet uses a signed Householder overwrite step `S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`. It has no positive scalar partition function `Z_gdn` and no simplex distribution `P_gdn`. This repository addresses that with five changes:

1. **Continuous GDN with routed KV overflow (`gdn_exclusive_mask=False` default).** Hard-masking `beta_eff = beta * (1 - keep_mask)` works for exact decay (`5.96e-8` max FP32 error) and stays available via `gdn_exclusive_mask=True`, but punching holes in GDN's non-commutative state trajectory stalled multi-key recall at the `12.5%` no-binding floor (`12.1%` ID / `8.1%` OOD). Letting GDN process all tokens continuously while routing ~10 to 20% of tokens to packed RoPE KV jumped the same 800-step run to `99.9%` ID / `98.5%` OOD and removed the extra unmasked GDN pass from the router loss.
2. **Symmetric branch normalization and length-invariant log-mean-exp gating.** Both branches pass through per-head `RMSNorm` (`exp_branch_norm`, `gdn_branch_norm`) when `use_output_norm=True` so neither drowns out the other. The merge gate compares `lse_excess = lse_exp - log(max(|R(t)|, 1))` against a learned query-conditioned threshold `s_gdn`. `lse_excess` equals `0.0` under null attention at any context length and spikes only when a retained key matches the query.
3. **GDN-residual-weighted spike-aware KL router loss.** On `|Q|` sampled queries per sequence, the router minimizes `gdn_weight * KL(P_exp || r_tilde P_exp + (1 - r_tilde) P_bg)` where `P_bg = softmax(0.25 * logits)` shares the positional geometry (RoPE or FoX) of `P_exp`, and `gdn_weight` is the mean-normalized detached GDN output error.
4. **Portable Ampere/Ada/Hopper kernels and true paged KV.** All prefill and decode kernels run on `sm_80`, `sm_86` (RTX 3090), `sm_89` (L4), and `sm_90` (H100). `PagedArkCache` allocates fixed-size KV blocks lazily per `(batch, kv_head)` instead of preallocating 100% of `max_seq_len` like `StaticArkCache`.
5. **RoPE preservation for Path B distillation.** Dropping the positive linear simplex keeps standard RoPE on the exponential branch, so `convert_hf_causal_lm` initializes directly from pretrained HF Llama, Qwen2, and Qwen3 weights (FP32 master weights under BF16 autocast) with `< 1e-4` step-0 logit error under `force_routing="all_kv"`.

## Repository layout

| Path | Role |
| --- | --- |
| `src/ark_gdn/config.py` | `ArkGDNConfig` presets (`tiny`, `150m`, `400m`) and mixer switcher (`ark_gdn`, `ark_v1`, `gdn_hybrid`, `gdn_only`, `full_attn`). |
| `src/ark_gdn/routing.py` | Causal write-time router, logit thresholding, `RouterStats`, and `AdaptiveBudgetController` (Ark Eq. 9). |
| `src/ark_gdn/packed_attn.py` | Portable Triton packed causal attention with exact forward and backward gradients w.r.t. both `dO` and `dLSE` (RoPE and FoX). |
| `src/ark_gdn/gdn_branch.py` | GQA shared-state GDN via `fla` (`H_kv` states stored at inference) plus log-space `1 + elu` Ark v1 baseline. |
| `src/ark_gdn/cache.py` | Dynamic `PagedLayerKV` and `PagedArkCache` with Triton paged decode kernel and `ShortConv` ring buffers. |
| `src/ark_gdn/aux_loss.py` | `O(|Q| T)` Ark-GDN residual-KL loss, Ark v1 KL loss, and STE pooled budget penalty. |
| `src/ark_gdn/layer.py` | Unified `ArkGDNLayer` block, `CausalShortConv1d`, RoPE, and SwiGLU MLP. |
| `src/ark_gdn/model.py` | `ArkGDNForCausalLM` with prefill/decode caching, `generate()`, and parameter weight-decay policies. |
| `src/ark_gdn/distill.py` | Path B converter (`convert_hf_causal_lm`), 3-stage MOHAWK/RAD distillation, and M3TiS safetensors export. |
| `scripts/bench_multikey.py` | Path A leak-free vectorized multi-key associative recall bakeoff with exact no-binding floor and Table 12 interventions. |
| `scripts/train_lm.py` | Path A FineWeb-Edu streaming LM trainer for Colab A100/H100 and local RTX 3090 with resume and checkpoint rotation. |
| `scripts/distill_hf.py` | Path B CLI to convert HF Llama, Qwen2, or Qwen3 models into Ark-GDN and export for M3TiS. |
| `scripts/bench_cache_vram.py` | Benchmarks `PagedArkCache` allocated VRAM and eager decode latency vs fair GQA dense SDPA. |
| `notebooks/01_path_a_ark_gdn_colab.ipynb` | Colab notebook for Path A bakeoff, VRAM benchmark, and 150M/400M LM training. |
| `notebooks/02_path_b_distill_qwen_colab.ipynb` | Colab notebook for Path B 3-stage distillation of pretrained Qwen3 models. |

## Install and verify

On a CUDA machine (Python 3.10+, PyTorch 2.5+, Triton 3.0+, `flash-linear-attention` 0.5 to 0.6):

```bash
pip install -e ".[dev]"
pytest -v
```

The 22-test suite verifies Triton packed causal attention forward and backward parity (including `dLSE`, FoX decay, and multi-K-tile interior fast paths with over 600 retained keys), prefill-to-decode parity across all five mixer modes and across Ark v1's 64-token chunk boundary (150-token prefill), `beta = 0` GDN decay exactness, router vs backbone gradient isolation, `PagedArkCache` parity and VRAM compression, scaled-RoPE rejection, and BF16-teacher to FP32-master-weight 3-stage distillation on HF `Qwen3ForCausalLM`.

## Measured RTX 3090 results

### PagedArkCache real VRAM vs fair GQA dense KV

Measured on one NVIDIA RTX 3090 (`sm_86`, BF16 KV, FP32 GDN state, `B = 4`, `L = 28`, `20Q / 4KV`, `D = 128`, heterogeneous per-head retention averaging `10%`). Reproducible with `python scripts/bench_cache_vram.py`.

| Context | Ark-GDN allocated (MiB) | Dense GQA KV (MiB) | VRAM gain | Ark eager ms/L | Dense GQA SDPA ms/L | Attn gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 84.03 | 448.00 | 5.33x | 0.157 | 0.032 | 0.20x |
| 8,192 | 252.11 | 1,792.00 | 7.11x | 0.155 | 0.092 | 0.59x |
| 16,384 | 476.22 | 3,584.00 | 7.53x | 0.153 | 0.166 | 1.08x |
| 32,768 | 924.44 | 7,168.00 | 7.75x | 0.245 | 0.318 | 1.30x |
| 65,536 | 1,820.88 | 14,336.00 | 7.87x | 0.424 | 0.622 | 1.47x |

At 64K context and `B = 4`, `PagedArkCache` saves `12.5 GiB` of real VRAM compared to dense GQA KV. Decode latency above is eager PyTorch/Triton without split-K or CUDA Graphs.

### Path A leak-free multi-key recall bakeoff (`tiny` 3.1M, 1,000 steps)

Measured on RTX 3090 with answer tokens hidden behind a fixed placeholder token in `input_ids` so earlier queries cannot eliminate values for later queries (`T = 128` train with 8 distinct pairs, exact no-binding floor `12.5%`; `T = 256` OOD with 12 distinct pairs, exact floor `8.3%`; `batch = 64`, `lr = 1.5e-3`, `kv_budget = 18%`). Reproducible with `python scripts/bench_multikey.py --steps 1000`.

| Model | Pos | Params | ID Acc (floor 12.5%) | OOD Acc (floor 8.3%) | KV kept | Needle KV | Noise KV | All-Rec | All-KV | Train time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ark_gdn` | RoPE | 3.18M | 36.6% | 32.3% | 19.0% | 54.5% | 16.2% | 28.3% | 12.2% | 59.9s |
| `ark_v1` | FoX | 3.16M | 12.6% | 8.1% | 22.7% | 64.5% | 12.5% | 3.3% | 12.5% | 85.1s |
| `gdn_hybrid` (1:4) | RoPE/GDN | 3.11M | 99.8% | 97.8% | 100% (1/4L) | n/a | n/a | n/a | n/a | 38.0s |
| `gdn_only` | GDN | 3.11M | 76.3% | 51.5% | 0% | n/a | n/a | n/a | n/a | 40.7s |
| `full_attn` | RoPE | 3.10M | 11.9% | 8.1% | 100% | n/a | n/a | n/a | n/a | 29.1s |

Key takeaways from this smoke run and the `gdn_exclusive_mask` ablation:

- `ark_gdn` trains `1.42x` faster than `ark_v1` on Ampere `sm_86`, learns `3.4x` needle enrichment (`54.5%` needle vs `16.2%` distractor KV), and outperforms both of its own single-branch interventions (`36.6%` learned vs `28.3%` all-recurrent and `12.2%` all-KV).
- Induction-head snap-in timing is sensitive to step budget on 3.1M models: at 800 steps with a faster warmup schedule, continuous `ark_gdn` (RoPE) snapped to `99.9%` ID / `98.5%` OOD (`48.2s`), while at 1,200 steps `ark_v1` snapped to `100.0%` ID / `100.0%` OOD. Longer-horizon FineWeb-Edu + RULER training at 150M and 400M on Colab is the next milestone.

## Colab workflow (Path A to Path B)

1. Push this repository to GitHub (or copy it to Google Drive).
2. Open `notebooks/01_path_a_ark_gdn_colab.ipynb` on a Colab A100/H100 runtime to run the multi-key bakeoff, VRAM benchmark, and 150M/400M FineWeb-Edu training (`B = 4 x grad-accum = 16` fits 40 GB A100 with Qwen's 151K vocab).
3. Open `notebooks/02_path_b_distill_qwen_colab.ipynb` to run 3-stage distillation on `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B` and export `config.json` + `model.safetensors` (`m3tis_export_version: 1`) for M3TiS.
