# Full LoRA CPU experiment

Verified GitHub Actions run: [52702653913](https://github.com/PushpaSamunuru/modelforge-ai/actions/runs/52702653913).
The full training and held-out evaluation completed successfully. Evidence archive SHA-256:
`e8030d52c5c2b6b33ce20ad39e45b7a674368c8e843ff87f476495bd6af75048`.

## Results

- Pinned SmolLM2-135M-Instruct; 400 train, 60 validation, and 100 held-out test tickets.
- 3 epochs; 75 optimizer updates; 921,600 trainable parameters (0.6805%); training and validation 453.62 seconds.
- Validation loss decreased from 0.5149 after epoch 1 to 0.4551 after epoch 3.
- Dataset: 50 training, 15 validation, and 20 distinct test scenario groups.

| Variant | Accuracy | Macro F1 | Median latency | p95 latency | Serialized state |
|---|---:|---:|---:|---:|---:|
| Pretrained baseline FP32 | 16% | 0.057 | 737 ms | 769 ms | 513.2 MiB |
| LoRA FP32 (batched) | 34% | 0.287 | 760 ms | 777 ms | 516.9 MiB |
| LoRA FP32 (sequential) | 34% | 0.287 | 864 ms | 886 ms | 516.9 MiB |
| Merged LoRA FP32 | 34% | 0.287 | 655 ms | 677 ms | 513.2 MiB |
| Merged LoRA dynamic INT8 | 24% | 0.189 | 357 ms | 379 ms | 236.6 MiB |

The adapter improved accuracy by 18 percentage points and macro-F1 by 0.230.
The matched merged FP32/INT8 comparison yielded a 53.9% state-size reduction and
1.83x faster median inference, **with a 10 percentage-point loss in accuracy**.
The full-set experiment is reproducible but accuracy remains too low for production.
Test tickets share synthetic scenario construction; this is not a representative
real-world dataset.

Raw evidence: [training](full_training_report.json), [evaluation](full_comparison.json),
[dataset manifest](full_dataset_manifest.json). These are the verified report files
from the completed GitHub Actions artifact.

## Deployment

The exported ONNX model uses one shared base, gated LoRA layers, and conditional
candidate scoring. Dynamic INT8 quantization of the ONNX graph is a separate
runtime from the measured PyTorch variants above. Do not equate ONNX results
with the PyTorch benchmark. The demo displays measured live latency and scores.
