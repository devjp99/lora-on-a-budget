"""E4 profiling helpers: fixed input, timing summary, LoRA merge equivalence, storage sizes. Offline."""

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("profile_banking77", ROOT / "scripts" / "profile_banking77.py")
prof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prof)
from lora_budget.models.roberta import build_model  # noqa: E402


def test_fixed_input_is_fixed_and_unpadded():
    a, b = prof.fixed_input(128), prof.fixed_input(128)
    assert a["input_ids"].shape == (1, 128)
    assert torch.equal(a["input_ids"], b["input_ids"])
    assert a["input_ids"][0, 0] == 0 and a["input_ids"][0, -1] == 2
    assert int(a["attention_mask"].sum()) == 128


def test_summarize_times():
    s = prof.summarize_times([float(i) for i in range(1, 101)])
    assert s["n"] == 100 and s["median_ms"] == 50.5 and s["min_ms"] == 1 and s["max_ms"] == 100
    assert 95 <= s["p95_ms"] <= 96


def test_merged_lora_matches_unmerged():
    model = build_model("lora", seed=3, rank=4, alpha=8, offline_random_init=True)
    with torch.no_grad():  # B starts at zero; make the adapter actually change something
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))
    batch = [prof.fixed_input(32)]
    before = prof.fp32_logits(model, batch, "cpu")
    merged = prof.merge_lora(model)
    after = prof.fp32_logits(merged, batch, "cpu")
    assert not any("lora_" in n for n, _ in merged.named_parameters())
    assert (before - after).abs().max() < 1e-4


def test_time_forward_runs_on_cpu_and_freezes_all_weights():
    # Every setup must be timed with all weights frozen; otherwise autocast caches fp16 copies of
    # trainable weights and full fine-tuning looks faster than the same network frozen.
    model = build_model("full_ft", seed=0, offline_random_init=True)
    times, mem = prof.time_forward(model, prof.fixed_input(16), "cpu", use_amp=False, warmup=1, reps=3)
    assert len(times) == 3 and all(t > 0 for t in times) and mem == {}
    assert not any(p.requires_grad for p in model.parameters())


def test_dir_bytes_weights_only(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x" * 1000)
    (tmp_path / "tune_preds.json").write_bytes(b"y" * 500)
    assert prof.dir_bytes(tmp_path) == 1500
    assert prof.dir_bytes(tmp_path, weights_only=True) == 1000
