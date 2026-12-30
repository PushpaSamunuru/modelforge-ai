"""Run the real QLoRA benchmark in an isolated, disposable Linux GPU environment."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = (
    "artifacts/qlora/training_report.json",
    "artifacts/qlora/adapter_config.json",
    "artifacts/qlora/adapter_model.safetensors",
    "artifacts/qlora_comparison.json",
    "data/generated/manifest.json",
)


def run(args, *, env, capture=False):
    command = [str(arg) for arg in args]
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=True,
                          text=True, capture_output=capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "ModelForge_QLoRA_evidence.zip")
    args = parser.parse_args()
    out = args.out.resolve()
    if sys.platform != "linux":
        parser.error("Use a Linux cloud runtime with CUDA (Kaggle, Colab, or GPU VM).")
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONUNBUFFERED="1")
    gpu = run(["nvidia-smi"], env=env, capture=True).stdout
    print(gpu, flush=True)
    with tempfile.TemporaryDirectory(prefix="modelforge-gpu-") as work:
        work = Path(work)
        bootstrap = work / "bootstrap"
        venv = work / "venv"
        # uv supplies a compatible Python without mutating the notebook kernel.
        run([sys.executable, "-m", "pip", "install", "--no-cache-dir",
             "--target", bootstrap, "uv"], env=env)
        uv_env = {**env, "PYTHONPATH": str(bootstrap)}
        run([sys.executable, "-m", "uv", "venv", "--python", "3.11", "--seed", venv],
            env=uv_env)
        py = venv / "bin" / "python"
        run([py, "-m", "pip", "install", "--no-cache-dir", "--index-url",
             "https://download.pytorch.org/whl/cu124", "torch==2.5.1"], env=env)
        run([py, "-m", "pip", "install", "--no-cache-dir", "-e", ".[gpu,dev]",
             "numpy==1.26.4"], env=env)
        run([py, "-c",
             "import torch, bitsandbytes, peft; from transformers import LlamaForCausalLM; "
             "assert torch.cuda.is_available(), 'CUDA unavailable'; "
             "print(torch.__version__, torch.cuda.get_device_name(0))"], env=env)
        # Do not bypass failed tests or train/evaluate on changed data.
        run([py, "-m", "pytest", "-q"], env=env)
        run([py, "-m", "modelforge", "prepare-data"], env=env)
        run([py, "-m", "modelforge", "train", "--config", "configs/qlora.json"], env=env)
        run([py, "-m", "modelforge", "evaluate", "--adapter", "artifacts/qlora",
             "--device", "cuda", "--out", "artifacts/qlora_comparison.json"], env=env)
        train = json.loads((ROOT / EVIDENCE[0]).read_text())
        report = json.loads((ROOT / EVIDENCE[3]).read_text())
        if ((train["train_samples"], train["validation_samples"], report["test_samples"])
            != (400, 60, 100) or train["device"] != "cuda" or report["device"] != "cuda"
            or train["config"]["mode"] != "qlora" or report["training_mode"] != "qlora"
            or train["dataset_sha256"] != report["dataset_sha256"]):
            raise RuntimeError("Evidence failed expected GPU experiment checks")
        provenance = {
            "commit": run(["git", "rev-parse", "HEAD"], env=env, capture=True).stdout.strip(),
            "python": run([py, "--version"], env=env, capture=True).stdout.strip(),
            "nvidia_smi": gpu,
            "pip_freeze": run([py, "-m", "pip", "freeze"], env=env, capture=True).stdout,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        temp_out = out.with_suffix(".partial.zip")
        with zipfile.ZipFile(temp_out, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in EVIDENCE:
                archive.write(ROOT / name, name)
            archive.writestr("cloud_environment.json", json.dumps(provenance, indent=2))
        temp_out.replace(out)
        print("QLoRA comparison:", json.dumps(report["comparison"], indent=2), flush=True)
        print("GPU:", report["gpu"], "Evidence:", out, flush=True)


if __name__ == "__main__":
    main()
