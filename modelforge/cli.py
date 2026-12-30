"""Command line interface for preparing, training and evaluating models."""
import argparse
import json
from pathlib import Path
from .data import write_dataset
from .config import TrainConfig


def main(argv=None):
    parser = argparse.ArgumentParser(prog="modelforge")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("prepare-data", help="generate versioned synthetic dataset")
    data.add_argument("--out", default="data/generated")
    data.add_argument("--seed", type=int, default=42)

    train = sub.add_parser("train", help="run LoRA or QLoRA supervised training")
    train.add_argument("--config", required=True)
    train.add_argument("--local-only", action="store_true")

    evaluate = sub.add_parser("evaluate", help="compare baseline, adapter and optimized inference")
    evaluate.add_argument("--adapter", required=True)
    evaluate.add_argument("--data", default="data/generated")
    evaluate.add_argument("--out", default="artifacts/comparison.json")
    evaluate.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.add_argument("--threads", type=int, default=2)
    evaluate.add_argument("--local-only", action="store_true")

    pred = sub.add_parser("predict", help="classify one ticket with the trained adapter")
    pred.add_argument("--adapter", required=True)
    pred.add_argument("--text", required=True)
    pred.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pred.add_argument("--threads", type=int, default=2)
    pred.add_argument("--local-only", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "prepare-data":
        result = write_dataset(args.out, args.seed)
    elif args.command == "train":
        from .train import train as run
        cfg = TrainConfig.load(args.config)
        if args.local_only:
            cfg.local_only = True
        result = run(cfg)
    elif args.command == "evaluate":
        from .evaluate import evaluate as run
        result = run(args.adapter, args.data, args.out, device=args.device, limit=args.limit,
                     threads=args.threads, local_only=args.local_only)
        result = {"test_samples": result["test_samples"], "comparison": result["comparison"],
                  "report": args.out}
    elif args.command == "predict":
        import torch
        from .modeling import load_adapter, load_base, load_tokenizer, resolve_device, score_candidates
        report = json.loads((Path(args.adapter) / "training_report.json").read_text())
        cfg = report["config"]
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        device = resolve_device(args.device)
        base = load_base(cfg["model_id"], report["resolved_revision"], device,
                         four_bit=cfg["mode"] == "qlora", local_only=args.local_only)
        model = load_adapter(base, args.adapter)
        tokenizer = load_tokenizer(cfg["model_id"], report["resolved_revision"], args.local_only)
        scores = score_candidates(model, tokenizer, args.text, cfg["max_length"])
        result = {"prediction": max(scores, key=scores.get), "candidate_mean_logp": scores,
                  "note": "Scores are relative model evidence, not calibrated probabilities."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
