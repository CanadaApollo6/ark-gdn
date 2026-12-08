# ark-gdn

Research codebase for **Ark v2 (Ark-GDN)**, extending Attention Routing Kernels ([arXiv:2612.06276](https://arxiv.org/abs/2612.06276)) from scalar linear attention to Gated DeltaNet (GDN), RoPE-compatible exponential routing, dynamically paged KV allocation, and 3-stage post-training distillation of pretrained Hugging Face models for M3TiS.

## Why Ark-GDN needs a different merge and router loss

Ark v1 routes each `(layer, kv_head, token)` entry either to a packed exponential KV cache or to a positive linear-attention state (`1 + elu`). Because linear weights are strictly positive, both branches share one scalar partition function `Z = Z_exp + Z_lin` and one probability simplex for KL router distillation.

Gated DeltaNet uses a signed Householder erase step `S_t = exp(g_t) S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`. It has no positive scalar partition function `Z_gdn` and no simplex distribution `P_gdn`. This repository solves that in four concrete ways:

1. **Exclusive GDN routing via `beta` masking.** Setting `beta_eff = beta * (1 - keep_mask)` in `fla.ops.gated_delta_rule` gives exact temporal decay `S_t = exp(g_t) S_{t-1}` on retained tokens with zero write and zero erase (`5.96e-8` max FP32 error vs closed form).
2. **Length-invariant log-mean-exp branch gating.** Instead of raw `lse_exp` (which grows as `log(|R(t)|)` and starves GDN at long context), the gate compares `lse_excess = lse_exp - log(max(|R(t)|, 1))` against a learned query-conditioned threshold `s_gdn`. `lse_excess` equals `0.0` under null attention at any context length and spikes only when a retained key matches the query.
3. **GDN-residual-weighted spike-aware KL router loss.** On `|Q|` sampled queries per sequence, the router minimizes `gdn_weight * KL(P_exp || r_tilde P_exp + (1 - r_tilde) P_bg)` where `P_bg = softmax(0.25 * logits)` shares the exact positional geometry (RoPE or FoX) of `P_exp`, and `gdn_weight` is the mean-normalized detached GDN output error.
4. **Portable Ampere/Ada/Hopper kernels and true paged KV.** All prefill and decode kernels run on `sm_80`, `sm_86` (RTX 3090), `sm_89` (L4), and `sm_90` (H100). `PagedArkCache` allocates fixed-size KV blocks lazily per `(batch, kv_head)` instead of preallocating 100% of `max_seq_len` like `StaticArkCache`.

Dropping the positive linear simplex also restores **RoPE** on the exponential branch, enabling post-training conversion of existing RoPE Transformers and MoEs (Path B).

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
| `scripts/bench_multikey.py` | Path A vectorized multi-key associative recall bakeoff with needle vs distractor KV retention and Table 12 interventions. |
| `scripts/train_lm.py` | Path A FineWeb-Edu streaming LM trainer for Colab A100/H100 and local RTX 3090. |
| `scripts/distill_hf.py` | Path B CLI to convert HF Llama, Qwen2, or Qwen3 models into Ark-GDN and export for M3TiS. |
| `scripts/bench_cache_vram.py` | Benchmarks `PagedArkCache` allocated VRAM and eager decode latency vs fair GQA dense SDPA. |
| `notebooks/01_path_a_ark_gdn_colab.ipynb` | Colab notebook for Path A bakeoff, VRAM benchmark, and 150M/400M LM training. |
| `notebooks/02_path_b_distill_qwen_colab.ipynb` | Colab notebook for Path B 3-stage distillation of pretrained Qwen3 models. |

## Install and verify

On a CUDA machine (Python 3.10+, PyTorch 2.4+, Triton 3.0+, `flash-linear-attention`):

```bash
pip install -e ".[dev]"
pytest -v
```

The 18-test suite verifies Triton packed causal attention forward and backward parity (including `dLSE` and FoX decay), prefill-to-decode parity across all five mixer modes (`3.5e-6` max FP32 diff on 4-layer `gdn_hybrid`), `beta = 0` GDN decay exactness, router vs backbone gradient isolation, `PagedArkCache` parity and VRAM compression, and step-0 RoPE exactness plus 3-stage distillation on HF `Qwen3ForCausalLM`.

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

### Path A multi-key recall smoke bakeoff (`tiny` 3.1M, 900 steps)

Measured on RTX 3090 (`T = 256` train with 16 pairs / 16 queries, `T = 512` OOD with 24 pairs, `batch = 64`, `lr = 1e-3`, `kv_budget = 15%`). Reproducible with `python scripts/bench_multikey.py`.

| Model | Pos | Params | ID Acc | OOD Acc | KV kept | All-Rec | All-KV | Train time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ark_gdn` | FoX | 3.18M | 26.9% | 14.1% | 19.6% | 3.5% | 8.8% | 96.6s |
| `ark_gdn` | RoPE | 3.18M | 25.9% | 10.5% | 18.2% | 3.3% | 11.2% | 97.8s |
| `ark_v1` | FoX | 3.16M | 26.9% | 14.3% | 18.2% | 5.1% | 19.2% | 171.5s |
| `gdn_hybrid` (1:4) | RoPE/GDN | 3.11M | 27.0% | 13.9% | 100% (1/4L) | n/a | n/a | 56.6s |
| `gdn_only` | GDN | 3.11M | 26.9% | 14.1% | 0% | n/a | n/a | 61.7s |
| `full_attn` | RoPE | 3.10M | 26.6% | 8.3% | 100% | n/a | n/a | 41.4s |

Observations from this 3.1M smoke run:

- `ark_gdn` relies on both memories (forcing all-recurrent drops accuracy from `26.9%` to `3.5%`; forcing all-KV drops it to `8.8%`) and trains `1.78x` faster than `ark_v1` on Ampere `sm_86`.
- `ark_gdn` with FoX decay matches `ark_v1` (`14.1%` vs `14.3%`) and beats `full_attn` (`8.3%`) on 2x-length OOD recall.
- Open question for Colab scale-up (150M/400M at 2K to 8K context): at 16 pairs over 256 tokens, GDN with `ShortConv` handles much of the task in its recurrent state, so `ark_gdn` needle selectivity (`20.6%` needle vs `20.1%` noise) is weaker than `ark_v1` (`72.0%` vs `0.0%`). Testing higher pair counts that saturate GDN's `D x D` state capacity on Colab A100/H100 is the next experiment.

## Colab workflow (Path A -> Path B)

1. Push this repository to GitHub (or copy it to Google Drive).
2. Open `notebooks/01_path_a_ark_gdn_colab.ipynb` on a Colab A100/H100 runtime to scale the multi-key bakeoff and train 150M or 400M models on FineWeb-Edu.
3. Open `notebooks/02_path_b_distill_qwen_colab.ipynb` to run 3-stage distillation on `Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B` and export `config.json` + `model.safetensors` (`m3tis_export_version: 1`) for M3TiS.
