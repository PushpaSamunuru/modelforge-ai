# Cloud-only GPU experiment

The CPU benchmark, automated tests and public inference demo are already verified. The separate QLoRA training experiment still needs a real NVIDIA GPU. A Python virtual environment on a personal computer does not supply GPU hardware or avoid disk use. All development files can be edited in [GitHub's web editor](https://github.dev/PushpaSamunuru/modelforge-ai); GitHub Actions runs the CPU test suite.

## Kaggle
1. Sign in at [Kaggle Code](https://www.kaggle.com/code) and create a new notebook.
2. In notebook settings, choose a **T4 GPU** accelerator and enable internet. Available accelerators and free quota can vary.
3. Paste and run this one Python cell:

```python
import subprocess, sys
from pathlib import Path
repo = Path("/kaggle/working/modelforge-ai")
if not repo.exists():
    subprocess.run(["git", "clone", "https://github.com/PushpaSamunuru/modelforge-ai.git", str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
with subprocess.Popen([sys.executable, "-u", str(repo / "scripts/run_qlora_cloud.py"), "--out", "/kaggle/working/ModelForge_QLoRA_evidence.zip"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError("Inspect the full command error above.")
```

Download `ModelForge_QLoRA_evidence.zip` from the notebook output after the run succeeds. It contains training, evaluation, adapter and environment evidence.

Alternatively open the [isolated Colab notebook](https://colab.research.google.com/github/PushpaSamunuru/modelforge-ai/blob/main/notebooks/qlora_cloud.ipynb). The runner uses a disposable Python 3.11 environment and pinned project libraries; it does not change the notebook's preinstalled Torch, torchvision or Python versions. It preserves the existing tests and full held-out evaluation. No local PyTorch installation is required.

The runner is also usable on an authorized Linux CUDA GPU VM:
`python scripts/run_qlora_cloud.py --out /tmp/ModelForge_QLoRA_evidence.zip`.

Do not start paid compute without approval. Do not claim the CUDA experiment has completed without the returned evidence.
