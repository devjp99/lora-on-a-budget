import gc
import json
import math
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from lora_budget.data.billsum import encode_example, load_split
from lora_budget.models.qwen import build_model

out = Path(__file__).resolve().parent
root = Path("results/billsum/week4/vast-confirm")
gpu = torch.cuda.get_device_name(0)
assert torch.cuda.device_count() == 1 and "T4" in gpu, gpu
prompt = None

def generate(model):
    return model.generate(
        input_ids=prompt, attention_mask=mask, do_sample=False, num_beams=1,
        use_cache=True, min_new_tokens=64, max_new_tokens=64,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
    )

@torch.inference_mode()
def profile(label, model, metadata):
    print("START", label, flush=True)
    times = []
    with torch.autocast("cuda", dtype=torch.float16):
        for i in range(120):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = generate(model)
            torch.cuda.synchronize()
            ms = 1000 * (time.perf_counter() - start)
            assert result.shape == (1, 576)
            if i >= 20:
                times.append(ms)
            if (i + 1) % 20 == 0:
                print(label, f"{i+1}/120", flush=True)
    report = dict(metadata, configuration=label, gpu=gpu, prompt_id=bill_id,
                  prompt_tokens=512, output_tokens=64, batch_size=1,
                  warmups=20, timed_calls=100, latency_ms=times,
                  median_ms=statistics.median(times),
                  p95_ms=sorted(times)[math.ceil(.95 * len(times)) - 1],
                  p95_method="nearest rank")
    temp = out / (label + ".tmp")
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(out / (label + ".json"))
    print("SAVED", label, flush=True)

for method in ("full_ft", "lora", "dora", "qlora"):
    r = json.loads((root / f"confirm-vast-{method}-s44.json").read_text())
    assert r["status"] == "completed" and r["reload_passed"]
    ckpt = Path(r["best_checkpoint"])
    cfg = r["config"]
    tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
    tok.pad_token = tok.eos_token
    if prompt is None:
        rows = load_split("tune", cfg["data"]["raw_dir"], cfg["data"]["manifest_dir"])
        for row in rows:
            ids = encode_example(row, tok, 512, 256)["prompt_ids"]
            if len(ids) == 512:
                bill_id = row["id"]
                prompt = torch.tensor([ids], device="cuda")
                mask = torch.ones_like(prompt)
                break
        assert prompt is not None, "No 512-token prompt found"
    print("LOADING", method, flush=True)
    model = build_model(method, cfg["model"]["revision"], 44,
                        cfg["model"]["name"], checkpoint=str(ckpt)).eval()
    meta = dict(run_id=r["run_id"], checkpoint=str(ckpt),
                checkpoint_bytes=r["checkpoint_bytes"])
    profile("lora_unmerged" if method == "lora" else method, model, meta)
    if method == "lora":
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            before = model(input_ids=prompt, attention_mask=mask).logits[:, -1].float().cpu()
            tokens_before = generate(model).cpu()
        model = model.merge_and_unload().eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            after = model(input_ids=prompt, attention_mask=mask).logits[:, -1].float().cpu()
            tokens_after = generate(model).cpu()
        meta["max_abs_last_logit_diff"] = (before - after).abs().max().item()
        meta["identical_generated_tokens_on_probe"] = torch.equal(tokens_before, tokens_after)
        profile("lora_merged", model, meta)
    del model
    gc.collect()
    torch.cuda.empty_cache()
print("PROFILE COMPLETE", flush=True)
