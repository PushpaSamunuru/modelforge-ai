## Verified full CPU release

- Full training: 400 examples, 60 validation examples, 3 epochs; 100 held-out test examples.
- Accuracy: baseline FP32 16%, LoRA FP32 34% (18 percentage-point gain).
- Dynamic INT8: 53.9% smaller serialized state and 1.83x faster median inference than merged FP32, with accuracy decreasing from 34% to 24%.
- Includes the trained LoRA adapter and authentic reports, plus a deployment-specific ONNX INT8 model with a switchable LoRA adapter.
- CPU CI passed; model quality on this synthetic benchmark remains experimental.

The deployment runtime is not the exact PyTorch INT8 variant benchmarked above.
Source base model: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
(Apache-2.0). The trained adapter and converted model derive from this model.
The GPU QLoRA path is implemented and a Colab notebook is provided, but CUDA
benchmark results have not yet been independently verified. This is v0.2.0,
not the final v1.0 release.
