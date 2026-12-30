"""Controlled baseline vs adapter vs inference-optimization benchmark."""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import tempfile
import time

import torch
from .data import balanced_subset, dataset_digest, read_dataset
from .metrics import classification_metrics, latency_metrics
from .modeling import load_base, load_adapter, load_tokenizer, predict, resolve_device


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def state_size_bytes(model) -> int:
    """Serialized state_dict size, not disk checkpoint or RSS/VRAM usage."""
    with tempfile.TemporaryFile() as stream:
        torch.save(model.state_dict(), stream)
        return stream.tell()


def run_variant(model, tokenizer, examples, device: str, max_length: int, candidate_batch_size: int) -> dict:
    model.eval()
    for record in examples[:2]:
        predict(model, tokenizer, record["text"], max_length, candidate_batch_size)
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elapsed, predictions = [], []
    for record in examples:
        synchronize(device)
        started = time.perf_counter()
        label = predict(model, tokenizer, record["text"], max_length, candidate_batch_size)
        synchronize(device)
        elapsed.append(time.perf_counter() - started)
        predictions.append(label)
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return {
        **classification_metrics([r["label"] for r in examples], predictions),
        **latency_metrics(elapsed),
        "candidate_batch_size": candidate_batch_size,
        "serialized_state_bytes": state_size_bytes(model),
        "peak_cuda_allocated_bytes": peak,
        "predictions": [{"id": r["id"], "actual": r["label"], "prediction": p}
                        for r, p in zip(examples, predictions, strict=True)],
    }


def evaluate(adapter_dir: str, data_dir: str, output: str, *, device: str = "auto",
             limit: int | None = None, threads: int = 2, local_only: bool = False) -> dict:
    report = json.loads((Path(adapter_dir) / "training_report.json").read_text())
    cfg = report["config"]
    device = resolve_device(device)
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    data = read_dataset(data_dir)
    digest = dataset_digest(data)
    if digest != report["dataset_sha256"]:
        raise ValueError("Evaluation dataset does not match the training dataset")
    examples = balanced_subset(data["test"], limit)
    tokenizer = load_tokenizer(cfg["model_id"], report["resolved_revision"], local_only)
    qlora = cfg["mode"] == "qlora"
    if qlora and device != "cuda":
        raise RuntimeError("Evaluate QLoRA on CUDA to compare the same NF4 base with and without the adapter.")
    variants = {
        "baseline_nf4" if qlora else "baseline_fp32": (False, False, 5),
        "qlora_nf4" if qlora else "lora_fp32": (True, False, 5),
        "qlora_nf4_sequential" if qlora else "lora_fp32_sequential": (True, False, 1),
    }
    if not qlora and device == "cpu":
        variants["lora_merged_fp32"] = (True, False, 5)
        variants["lora_merged_dynamic_int8"] = (True, True, 5)
    results = {}
    for name, (with_adapter, int8, batch_size) in variants.items():
        model = load_base(cfg["model_id"], report["resolved_revision"], device,
                          four_bit=qlora, local_only=local_only)
        if with_adapter:
            model = load_adapter(model, adapter_dir)
            if not qlora:
                # Both FP32 adapter modes use the same unmerged weights; quantization is
                # applied only after merging so LoRA changes survive replacement of Linear layers.
                if int8 or name == "lora_merged_fp32":
                    model = model.merge_and_unload().eval()
                if int8:
                    model = torch.ao.quantization.quantize_dynamic(
                        model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
                    ).eval()
        result = run_variant(model, tokenizer, examples, device, cfg["max_length"], batch_size)
        results[name] = result
        print(json.dumps({"variant": name, "accuracy": result["accuracy"], "macro_f1": result["macro_f1"],
                          "p50_ms": result["p50_ms"], "state_MiB": result["serialized_state_bytes"] / 2**20}), flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    base_name = next(iter(results))
    fine_name = list(results)[1]
    baseline, fine = results[base_name], results[fine_name]
    comparison = {
        "accuracy_change_pp": 100 * (fine["accuracy"] - baseline["accuracy"]),
        "macro_f1_change_pp": 100 * (fine["macro_f1"] - baseline["macro_f1"]),
        "batched_vs_sequential_p50_speedup": results[list(results)[2]]["p50_ms"] / fine["p50_ms"],
    }
    if "lora_merged_dynamic_int8" in results:
        quant = results["lora_merged_dynamic_int8"]
        merged = results["lora_merged_fp32"]
        comparison["int8_vs_merged_fp32_state_size_reduction_percent"] = 100 * (
            1 - quant["serialized_state_bytes"] / merged["serialized_state_bytes"])
        comparison["int8_vs_merged_fp32_macro_f1_change_pp"] = 100 * (quant["macro_f1"] - merged["macro_f1"])
        comparison["int8_vs_merged_fp32_p50_speedup"] = merged["p50_ms"] / quant["p50_ms"]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "synthetic IT ticket classification",
        "base_model": cfg["model_id"], "revision": report["resolved_revision"],
        "dataset_sha256": digest, "test_samples": len(examples), "full_test_samples": len(data["test"]),
        "evaluation_ids": [r["id"] for r in examples], "training_mode": cfg["mode"],
        "device": device, "threads": threads, "torch_version": torch.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "methodology": {
            "classification": "candidate labels ranked by mean conditional token log-probability; not unconstrained generation",
            "latency": "warmup excluded; single-ticket end-to-end prediction including tokenization; no model load; synchronized CUDA",
            "size": "serialized model state_dict; not resident memory or actual deployment artifact",
            "int8": "CPU dynamic weight quantization of Linear layers after merging LoRA; embeddings and other layers remain floating point",
            "limitation": "synthetic held-out scenarios; not evidence of real-world performance",
        },
        "variants": results, "comparison": comparison,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
