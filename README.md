# ModelForge AI — Deep Learning & Fine-Tuning

An end-to-end, reproducible experiment for adapting a Hugging Face causal language
model to IT-support ticket classification. Train LoRA adapters with PyTorch,
optionally train QLoRA on CUDA, and measure quality, latency, and model-state size
against controlled baselines.

**Current milestone:** completed, independently verified full CPU LoRA experiment.
The CUDA QLoRA path is implemented; GPU execution remains a follow-up experiment.
Performance on synthetic tickets is experimental and not production-ready.

## What it does

- Reproducible 400/60/100 train/validation/test synthetic tickets across five classes.
- Pinned pretrained **HuggingFaceTB/SmolLM2-135M-Instruct** base model.
- PyTorch training loop: answer-only loss, gradient accumulation, clipping, validation
  checkpoint selection, adapter-only persistence.
- PEFT LoRA and optional 4-bit NF4 QLoRA with double quantization on CUDA.
- Closed-set classification: rank fixed labels by mean conditional token log-probability.
- Same-test-set comparison of pretrained baseline, fine-tuned adapter, batching,
  merged FP32 control, and CPU dynamic INT8.
- Machine-readable training/benchmark reports, tests, GitHub Actions CI configuration,
  and a Dockerfile.

## Architecture

```mermaid
flowchart LR
    D["Synthetic tickets"] --> S["Scenario-disjoint splits"]
    S --> TR["Training set"]
    S --> VA["Validation set"]
    S --> TE["Held-out test set"]
    B["Pinned pretrained LLM"] --> L["LoRA: frozen base + trainable adapters"]
    B --> Q["QLoRA: NF4 base + adapters (CUDA)"]
    TR --> L
    TR --> Q
    VA --> C["Choose best adapter by validation loss"]
    L --> C
    Q --> C
    TE --> E["Shared candidate-label scoring and benchmark"]
    B --> E
    C --> E
    C --> M["Merge adapter into FP32 base"]
    M --> E
    M --> I["Dynamic INT8 Linear weights (CPU)"]
    I --> E
    E --> R["Accuracy • macro-F1 • latency • state size"]
```

## Start locally (Python 3.10–3.12)

For CPU-only installations:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
python -m pip install -e ".[dev]"
python -m modelforge prepare-data
python -m pytest -q
```

The first real-model load downloads the pinned pretrained model (weights are not
bundled). Hugging Face access and sufficient disk space are required. Once cached,
pass `--local-only` to load without contacting the Hub.

### Quick end-to-end CPU run

```bash
python -m modelforge train --config configs/quick.json
python -m modelforge evaluate --adapter artifacts/quick --device cpu --limit 10 --out artifacts/quick_comparison.json
python -m modelforge predict --adapter artifacts/quick --device cpu --text "An unfamiliar email asks me to enter my password."
```

This intentionally trains on only 20 tickets, validates on 10 and evaluates on
10 held-out tickets. Small-sample results are not full-model performance claims.

### Full LoRA experiment

```bash
python -m modelforge train --config configs/lora.json
python -m modelforge evaluate --adapter artifacts/lora --device cpu --out artifacts/lora_comparison.json
```

This uses all 400 train and 60 validation examples for three epochs and all 100
test examples, unless you explicitly change limits in the config. CPU execution
may take substantially longer than the quick run. `device: auto` uses CUDA when it
is available and CPU otherwise.

### QLoRA experiment (requires supported CUDA GPU)

In a **fresh environment with CUDA-compatible PyTorch 2.5.1**, install the GPU extra:

```bash
python -m pip install -e ".[gpu,dev]"
python -m modelforge prepare-data
python -m modelforge train --config configs/qlora.json
python -m modelforge evaluate --adapter artifacts/qlora --device cuda --out artifacts/qlora_comparison.json
```

QLoRA uses bitsandbytes NF4 loading and PEFT k-bit training preparation. It is
explicitly not a CPU fallback. The GPU path is implemented but has not been
executed in the CPU-only development environment.

## Evaluation protocol

For each variant, use the same pinned model, test IDs and tokenizer. Score the five
class label sequences using length-normalized conditional token log-probabilities;
this is constrained classification, not free-form generation nor calibrated probability.

| Variant | Purpose |
| --- | --- |
| Baseline FP32 | Original pretrained checkpoint, no learned task adapter |
| LoRA FP32 | Task adapter, five candidate labels batched |
| LoRA FP32 sequential | Same weights, one candidate per forward pass |
| Merged LoRA FP32 | FP32 merge control for quantization |
| Merged LoRA dynamic INT8 | CPU Linear-layer weight quantization; other layers remain floating point |
| Baseline NF4 / QLoRA NF4 | Same 4-bit base compared without/with adapter (CUDA suite) |

Report accuracy, macro-F1, per-class precision/recall/F1, confusion matrix,
p50 and nearest-rank p95 latency, tickets/second, serialized model-state bytes,
and GPU peak allocated bytes where applicable. Latency excludes model load
and warmup; includes ticket tokenization, forward pass, and scoring. No results
from different devices should be directly compared as hardware-independent speed.

The dataset is synthetic and scenario variations are correlated. Test data is
held out at the scenario level, but the evaluation does **not** establish
performance on real support tickets, adversarial inputs, or other domains.

## Verified full CPU experiment

The [full GitHub Actions run](https://github.com/PushpaSamunuru/modelforge-ai/actions/runs/52702653913)
completed on 400 training, 60 validation and 100 held-out synthetic tickets.

| Measure | Baseline FP32 | LoRA FP32 |
|---|---:|---:|
| Accuracy | 16% | 34% |
| Macro F1 | 0.057 | 0.287 |

LoRA trained 921,600 parameters (0.6805%) in three epochs. The merged dynamic INT8
variant reduced serialized state size by 53.9% and improved median latency by
1.83x, but its accuracy fell to 24% versus the merged FP32 adapter's 34%.
See [full results](docs/full_run.md) and the raw evidence.

## Live inference demo

**[Open the live ModelForge AI demo](https://modelforge-ai-y4wu.onrender.com)** · [CPU release v0.2.0](https://github.com/PushpaSamunuru/modelforge-ai/releases/tag/v0.2.0)

The hosted API was verified with a fictional sign-in support ticket: the baseline
predicted BILLING and the trained adapter predicted ACCESS. Free hosting can
introduce cold starts and higher inference latency than the local benchmark.

The deployment-specific ONNX scorer holds one base model and gated LoRA layers.
It supports real baseline and adapted candidate scoring using a single model
session. Its dynamic INT8 runtime is separate from the PyTorch benchmark.
To run locally after downloading the v0.2.0 deployment assets:

```bash
python -m pip install -r demo/requirements.txt
python demo/fetch_model.py
python -m uvicorn demo.service:app --host 127.0.0.1 --port 8000
```

For the CUDA experiment, use the [isolated cloud GPU notebook](https://colab.research.google.com/github/PushpaSamunuru/modelforge-ai/blob/main/notebooks/qlora_cloud.ipynb) or the [Kaggle workflow](docs/cloud_gpu.md). The runner provisions an isolated Python 3.11 environment on the cloud machine and keeps the test gate; no dependencies need to be installed on your personal computer. A supported GPU must be assigned before running it. GPU execution remains unverified.

## Verified quick-run results

See [quick-run benchmark](docs/quick_run.md) for the actual baseline, adapter,
sequential and quantized measures. The quick test is intentionally limited to ten
examples and does not establish meaningful model quality.

## Reports & artifacts

- `data/generated/manifest.json`: counts, split groups, seed, dataset SHA-256.
- `artifacts/<run>/training_report.json`: optimizer steps, losses, trainable
  parameters, best epoch, runtime and resolved model revision.
- `artifacts/*_comparison.json`: quality metrics, latency, comparison deltas,
  test IDs and predictions.
- `artifacts/<run>/adapter_model.safetensors`: adapter checkpoint (not full model).
- `docs/experiment_protocol.md`: controls, interpretation, follow-up experiments.

The public source repository includes the measured quick-run JSON reports under
`docs/`, not model checkpoints, caches, or the generated dataset. Regenerate the
data and adapter with the commands above. The base model is downloaded from
Hugging Face. The original project archive includes the experimental quick adapter.

## Automated experiments

- **Offline model pipeline** runs the 19 engineering and evidence-integrity tests on pushes
  and pull requests, including a tiny local model integration test.
- **Full CPU LoRA benchmark** runs the full 400/60/100 experiment with a standard
  GitHub-hosted CPU runner. It starts on introduction or modification of the
  benchmark workflow and can be started manually from Actions. It uploads the
  measured training report, comparison JSON, dataset manifest, and adapter
  checkpoint as a short-retention workflow artifact. It does not claim results
  before successful completion. To reproduce locally, use the full experiment above.

## Docker

```bash
docker build -t modelforge-ai .
docker run --rm -v "$PWD/data:/app/data" modelforge-ai prepare-data
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" modelforge-ai train --config configs/quick.json
```

## Verification

Run `python -m pytest -q`. The suite includes dataset integrity, deterministic
generation, metrics, training-label masking, batch-equivalent scores, frozen
base weights, and an offline tiny Llama train/adapter-reload/quantized evaluation
integration test. The tiny randomly initialized model is for engineering validation
only, not a meaningful accuracy benchmark.

## References

- [SmolLM2-135M-Instruct (upstream model card)](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [Hugging Face bitsandbytes quickstart](https://huggingface.co/docs/bitsandbytes/quickstart)
- [PyTorch dynamic quantization documentation](https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.quantize_dynamic.html)

## Scope and limitations

This is a portfolio research project, not a production classifier. It uses
synthetic examples, not employer or patient data. The full CPU experiment is complete; CUDA QLoRA verification and independent
real-world evaluation remain separate milestones. Do not claim measured QLoRA memory improvements until a matched GPU
experiment has been completed.
