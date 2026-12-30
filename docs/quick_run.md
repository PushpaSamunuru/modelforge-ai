# Quick-run results — real local CPU experiment

This smoke experiment demonstrates that the training, adapter loading, held-out evaluation and optimization paths run end to end. It is not a claim of useful classifier quality.

- Base: `HuggingFaceTB/SmolLM2-135M-Instruct`, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Train/validation/test: 20/10/10 selected tickets; full dataset 400/60/100.
- One epoch; 3 optimizer steps; 47.43 s training and validation time.
- Trainable parameters: 921,600 / 135,436,608 (0.680%).
- Train loss: 2.1696; validation loss: 1.7227.
- Device: CPU; PyTorch 2.5.1+cpu; two Torch intra-op threads.

| Variant | Accuracy | Macro F1 | p50 (ms) | p95 (ms) | State (MiB) |
|---|---:|---:|---:|---:|---:|
| Pretrained baseline FP32 | 10% | 0.036 | 2991 | 3820 | 513.2 |
| LoRA FP32 (batched) | 20% | 0.067 | 3202 | 4094 | 516.9 |
| LoRA FP32 (sequential) | 20% | 0.067 | 3313 | 4638 | 516.9 |
| Merged LoRA FP32 | 20% | 0.067 | 2784 | 3071 | 513.2 |
| Merged LoRA dynamic INT8 | 10% | 0.067 | 1048 | 1249 | 236.6 |

## Interpretation

- On ten tickets, LoRA improved accuracy by 10 percentage points (one additional correct prediction); this is insufficient evidence of generalizable improvement.
- Candidate batching changed median latency by a factor of 1.03x relative to sequential scoring; both modes obtained the same accuracy.
- Relative to the matched merged FP32 control, dynamic INT8 reduced serialized state size by 53.9% and yielded 2.66x higher median inference speed. Accuracy declined from 20% to 10%; do not infer quality preservation from the nearly equal macro-F1.
- Five classes are represented by two tickets each; a uniform random classifier would have 20% expected accuracy. The smoke result therefore does not establish useful performance.
- Timings are exploratory, single-run, device-specific measurements; no repeated trial confidence intervals are provided.
- QLoRA was implemented, but GPU training and memory benchmarking have not been executed.

Evidence: see the raw training report and comparison JSON under artifacts. The quick adapter is provided in the project archive. The external base model must be downloaded separately.

Automated verification: 16 tests passed locally, including a tiny offline end-to-end training, adapter reload and INT8 evaluation test.
