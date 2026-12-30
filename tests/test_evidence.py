"""Check the committed full-run evidence and static explorer are consistent."""
import json
from pathlib import Path
from modelforge.data import dataset_digest, split_data

ROOT=Path(__file__).resolve().parents[1]


def test_full_benchmark_matches_synthetic_dataset():
    r=json.loads((ROOT/"docs/full_comparison.json").read_text())
    t=json.loads((ROOT/"docs/full_training_report.json").read_text())
    d=split_data(t["config"]["seed"])
    assert r["dataset_sha256"]==t["dataset_sha256"]==dataset_digest(d)
    assert (t["train_samples"],t["validation_samples"],r["test_samples"])==(400,60,100)
    assert set(r["evaluation_ids"])=={x["id"] for x in d["test"]}
    for variant in r["variants"].values():
        predictions=variant["predictions"]
        assert [p["id"] for p in predictions]==r["evaluation_ids"]
        assert sum(p["actual"]==p["prediction"] for p in predictions)/len(predictions)==variant["accuracy"]


def test_demo_replay_data_is_measured_evidence():
    r=json.loads((ROOT/"docs/full_comparison.json").read_text())
    d=json.loads((ROOT/"demo/static/benchmark.json").read_text())
    assert d["comparison"]==r
    assert [x["id"] for x in d["tickets"]]==r["evaluation_ids"]
    for v in r["variants"].values():
        assert [p["actual"] for p in v["predictions"]]==[t["label"] for t in d["tickets"]]


def test_notebook_requires_cuda_and_exports_evidence():
    nb=json.loads((ROOT/"notebooks/qlora_gpu.ipynb").read_text())
    assert nb["nbformat"]==4
    code="".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    assert "nvidia-smi" in code and "configs/qlora.json" in code
    assert "artifacts/qlora_comparison.json" in code
    assert "files.download" in code
