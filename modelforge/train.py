"""PyTorch training loop; select a checkpoint using validation, never test data."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from .config import TrainConfig
from .data import read_dataset, dataset_digest, balanced_subset
from .modeling import (
    Collator, create_adapter, device_of, load_base, load_tokenizer, make_example,
    resolve_device, seed_everything,
)


@torch.inference_mode()
def validation_loss(model, dataloader) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for item in dataloader:
        item = {k: v.to(device_of(model)) for k, v in item.items()}
        output = model(**item)
        n = int(item["labels"][:, 1:].ne(-100).sum().item())
        if not torch.isfinite(output.loss):
            raise FloatingPointError("Non-finite validation loss")
        total += float(output.loss.item()) * n
        tokens += n
    return total / tokens


def train(cfg: TrainConfig) -> dict:
    cfg.validate()
    seed_everything(cfg.seed)
    torch.set_num_threads(cfg.threads)
    device = resolve_device(cfg.device)
    if cfg.mode == "qlora" and device != "cuda":
        raise RuntimeError("QLoRA needs CUDA; use configs/lora.json for CPU.")
    splits = read_dataset(cfg.data_dir)
    selected = balanced_subset(splits["train"], cfg.train_limit)
    validation = balanced_subset(splits["validation"], cfg.validation_limit)
    base = load_base(cfg.model_id, cfg.revision, device, four_bit=cfg.mode == "qlora", local_only=cfg.local_only)
    resolved_revision = getattr(base.config, "_commit_hash", None) or cfg.revision
    tokenizer = load_tokenizer(cfg.model_id, resolved_revision, cfg.local_only)
    model = create_adapter(base, cfg)
    train_rows = [make_example(tokenizer, r["text"], r["label"], cfg.max_length) for r in selected]
    val_rows = [make_example(tokenizer, r["text"], r["label"], cfg.max_length) for r in validation]
    collator = Collator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_rows, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator,
                              generator=torch.Generator().manual_seed(cfg.seed))
    val_loader = DataLoader(val_rows, batch_size=cfg.batch_size, shuffle=False, collate_fn=collator)
    parameters = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in parameters)
    # 4-bit layers store packed representations; PEFT accounts for logical base parameters.
    n_trainable, n_all = model.get_nb_trainable_parameters()
    if n_trainable <= 0 or n_all <= n_trainable:
        raise RuntimeError("Expected frozen base weights and trainable adapter parameters")
    optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate)
    best_loss = math.inf
    output_path = Path(cfg.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    history = []
    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    optimizer_steps = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, total_tokens = 0.0, 0
        group_tokens = 0
        # Token-weighted gradient accumulation correctly handles partial final groups.
        for i, item in enumerate(train_loader, 1):
            item = {k: v.to(device_of(model)) for k, v in item.items()}
            loss = model(**item).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at batch {i}")
            n = int(item["labels"][:, 1:].ne(-100).sum().item())
            total_loss += float(loss.detach().item()) * n
            total_tokens += n
            group_tokens += n
            (loss * n).backward()
            if i % cfg.grad_accum == 0 or i == len(train_loader):
                for p in parameters:
                    if p.grad is not None:
                        p.grad.div_(group_tokens)
                torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                group_tokens = 0
                optimizer_steps += 1
        val_loss = validation_loss(model, val_loader)
        row = {"epoch": epoch, "train_loss": total_loss / total_tokens, "validation_loss": val_loss}
        history.append(row)
        if val_loss < best_loss:
            best_loss = val_loss
            model.save_pretrained(output_path, safe_serialization=True)
            tokenizer.save_pretrained(output_path)
        print(json.dumps(row), flush=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg), "resolved_revision": resolved_revision,
        "dataset_sha256": dataset_digest(splits),
        "device": device, "train_samples": len(selected), "validation_samples": len(validation),
        "trainable_parameters": n_trainable, "total_parameters": n_all,
        "trainable_percent": 100 * n_trainable / n_all, "optimizer_steps": optimizer_steps,
        "duration_seconds": time.perf_counter() - start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "best_epoch": min(history, key=lambda item: item["validation_loss"])["epoch"],
        "best_validation_loss": best_loss, "history": history,
    }
    (output_path / "training_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
