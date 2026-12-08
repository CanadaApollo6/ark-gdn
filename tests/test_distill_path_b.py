import pytest
import torch

from ark_gdn.config import ArkGDNConfig
from ark_gdn.distill import (
    chunked_logit_kl,
    convert_hf_causal_lm,
    export_for_m3tis,
    stage1_gdn_transfer,
    stage2_router_calibration,
    stage3_e2e_recovery,
)
from ark_gdn.model import ArkGDNForCausalLM

transformers = pytest.importorskip("transformers")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_path_b_qwen3_conversion_exactness_and_3stage_distill(tmp_path) -> None:
    """Convert a tiny HF Qwen3 model -> Ark-GDN: verify step-0 RoPE parity, 3 stages, and M3TiS export."""
    torch.manual_seed(0)
    hf_cfg = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10_000.0,
        tie_word_embeddings=True,
    )
    teacher = transformers.Qwen3ForCausalLM(hf_cfg).to(DEVICE).eval()
    student = convert_hf_causal_lm(teacher, target_kv_budget=0.15, gdn_lora_rank=16)

    # 1. Step-0 exact RoPE + QK-RMSNorm parity under force_routing='all_kv'
    sample = torch.randint(0, 256, (2, 48), device=DEVICE)
    with torch.no_grad():
        t_logits = teacher(sample).logits.float()
        s_logits = student(sample, force_routing="all_kv").logits.float()
    max_diff = (t_logits - s_logits).abs().max().item()
    assert max_diff < 1e-4, f"Step-0 RoPE parity failed: max_diff={max_diff}"

    # 2. Run all 3 distillation stages on synthetic batches
    def batch_gen(n: int):
        g = torch.Generator(device=DEVICE).manual_seed(123)
        for _ in range(n):
            yield torch.randint(0, 256, (2, 48), device=DEVICE, generator=g)

    m1 = stage1_gdn_transfer(student, batch_gen(12), lr=1e-2, max_steps=12)
    assert m1.end_loss < m1.start_loss, f"Stage 1 did not reduce GDN transfer MSE: {m1}"

    m2 = stage2_router_calibration(student, batch_gen(12), lr=1e-2, max_steps=12)
    assert m2.steps == 12

    m3 = stage3_e2e_recovery(student, batch_gen(8), teacher=teacher, lr=1e-3, max_steps=8)
    assert m3.steps == 8

    # 3. Export for M3TiS and reload cleanly
    out_dir = export_for_m3tis(student, tmp_path / "m3tis_export")
    assert (out_dir / "config.json").exists()
    assert (out_dir / "model.safetensors").exists() or (out_dir / "model.pt").exists()

    # Reload weights into a fresh ArkGDNForCausalLM and verify identical logits
    meta = (out_dir / "config.json").read_text()
    assert '"m3tis_export_version": 2' in meta
    cfg_dict = __import__("json").loads(meta)
    for extra in ("architectures", "model_type", "m3tis_export_version"):
        cfg_dict.pop(extra, None)
    reloaded = ArkGDNForCausalLM(ArkGDNConfig(**cfg_dict)).to(DEVICE).eval()
    if (out_dir / "model.safetensors").exists():
        from safetensors.torch import load_file

        sd = load_file(str(out_dir / "model.safetensors"), device=str(DEVICE))
    else:
        sd = torch.load(out_dir / "model.pt", map_location=DEVICE, weights_only=True)
    reloaded.load_state_dict(sd, strict=False)
    student.eval()
    with torch.no_grad():
        a = student(sample).logits
        b = reloaded(sample).logits
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_path_b_rejects_scaled_rope_and_keeps_fp32_master_weights_from_bf16_teacher() -> None:
    """S1 & S3: BF16 teacher yields FP32 master weights that update under AMP; scaled RoPE is rejected."""
    scaled_cfg = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
    )
    scaled_teacher = transformers.LlamaForCausalLM(scaled_cfg)
    with pytest.raises(ValueError, match="unsupported HF rope_type"):
        convert_hf_causal_lm(scaled_teacher)

    if DEVICE.type != "cuda":
        return

    torch.manual_seed(5)
    hf_cfg = transformers.Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        rope_theta=10_000.0,
        tie_word_embeddings=True,
    )
    bf16_teacher = transformers.Qwen3ForCausalLM(hf_cfg).to(device=DEVICE, dtype=torch.bfloat16).eval()
    student = convert_hf_causal_lm(bf16_teacher, target_kv_budget=0.15, gdn_lora_rank=16)
    assert next(student.parameters()).dtype == torch.float32

    before_norm = student.layers[0].attn_norm.weight.detach().clone()
    before_qnorm = student.layers[0].mixer.q_norm.weight.detach().clone()
    before_alog = student.layers[0].mixer.A_log.detach().clone()

    def batches(n: int):
        g = torch.Generator(device=DEVICE).manual_seed(7)
        for _ in range(n):
            yield torch.randint(0, 256, (2, 32), device=DEVICE, generator=g)

    stage3_e2e_recovery(student, batches(10), teacher=bf16_teacher, lr=2e-4, max_steps=10, amp_dtype=torch.bfloat16)
    assert (student.layers[0].attn_norm.weight - before_norm).abs().max().item() > 0.0
    assert (student.layers[0].mixer.q_norm.weight - before_qnorm).abs().max().item() > 0.0
    assert (student.layers[0].mixer.A_log - before_alog).abs().max().item() > 0.0


def test_chunked_logit_kl_matches_exact_kl_forward_and_backward() -> None:
    torch.manual_seed(11)
    s1 = torch.randn(2, 37, 113, device=DEVICE, requires_grad=True)
    s2 = s1.detach().clone().requires_grad_(True)
    t = torch.randn(2, 37, 113, device=DEVICE)
    labels = torch.randint(0, 113, (2, 37), device=DEVICE)
    labels[0, 5] = -100

    ref_kl = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(s1.float(), dim=-1),
        torch.nn.functional.softmax(t.float(), dim=-1),
        reduction="batchmean",
    ) / s1.shape[1]
    ref_ce = torch.nn.functional.cross_entropy(
        s1[:, :-1, :].reshape(-1, 113), labels[:, 1:].reshape(-1), ignore_index=-100
    )
    ref = 0.5 * ref_kl + ref_ce
    got = chunked_logit_kl(s2, t, labels=labels, kl_weight=0.5, chunk_tokens=16)

    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5)
    ref.backward()
    got.backward()
    assert s1.grad is not None and s2.grad is not None
    assert torch.allclose(s2.grad, s1.grad, atol=1e-6, rtol=1e-5)
