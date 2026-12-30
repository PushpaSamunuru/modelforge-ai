"""Resource-conscious, real inference demo. No torch at runtime."""
from __future__ import annotations
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from jinja2 import Environment
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from modelforge.data import LABELS, DEFINITIONS, dataset_digest, prompt_message, split_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("MODELFORGE_MODEL_DIR", ROOT/"artifacts/deployment"))
DOCS = ROOT/"docs"
app = FastAPI(title="ModelForge AI",version="0.2.0")
lock = Lock()
_engine = None


class Request(BaseModel):
    text: str = Field(min_length=5,max_length=600)


class Engine:
    def __init__(self, path: Path):
        self.manifest=json.loads((path/"deployment_manifest.json").read_text())
        self.tokenizer=Tokenizer.from_file(str(path/"tokenizer/tokenizer.json"))
        config=json.loads((path/"tokenizer/tokenizer_config.json").read_text())
        self.template=Environment(trim_blocks=True,lstrip_blocks=True).from_string(config["chat_template"])
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=int(os.environ.get("MODELFORGE_THREADS","1"))
        opts.inter_op_num_threads=1
        opts.enable_cpu_mem_arena=False
        opts.enable_mem_pattern=False
        # Keep CPU memory use bounded; no model copies in simultaneous sessions.
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.add_session_config_entry("session.disable_prepacking","1")
        self.session=ort.InferenceSession(str(path/"scorer_int8.onnx"),opts,providers=["CPUExecutionProvider"])

    def prompt_ids(self,text):
        prompt=self.template.render(messages=[{"role":"user","content":prompt_message(text)}],add_generation_prompt=True)
        return self.tokenizer.encode(prompt,add_special_tokens=False).ids

    def compare(self,text):
        prompt=self.prompt_ids(text)
        answers={label:self.tokenizer.encode(label,add_special_tokens=False).ids for label in LABELS}
        if len(prompt)+max(map(len,answers.values()))>256:
            raise ValueError("Ticket is too long for the 256-token model context; shorten it.")
        result={}
        for mode,scale in (("baseline",0.0),("lora",1.0)):
            start=perf_counter();scores={}
            for label,answer in answers.items():
                ids=np.array([prompt+answer],dtype=np.int64)
                values={
                    "input_ids":ids,"attention_mask":np.ones_like(ids),
                    "answer_positions":np.arange(len(prompt)-1,len(prompt)+len(answer)-1,dtype=np.int64),
                    "target_ids":np.array([answer],dtype=np.int64),
                    "adapter_scale":np.array([scale],dtype=np.float32)
                }
                score=float(self.session.run(["score"],values)[0][0])
                if not np.isfinite(score):
                    raise RuntimeError("Non-finite model result")
                scores[label]=score
            result[mode]={"category":max(scores,key=scores.get),"scores":scores,
                          "latency_ms":round((perf_counter()-start)*1000)}
        return result


def get_engine():
    global _engine
    if _engine is None:
        _engine=Engine(MODEL_DIR)
    return _engine


@app.get("/healthz")
def health():
    # Fast liveness probe. Actual inference readiness is separately exposed.
    ready=all((MODEL_DIR/name).exists() for name in ("scorer_int8.onnx","deployment_manifest.json","tokenizer/tokenizer.json"))
    return {"status":"ok","model_files_present":ready,"model_loaded":_engine is not None}


@app.get("/api/benchmark")
def benchmark():
    report=json.loads((DOCS/"full_comparison.json").read_text())
    train=json.loads((DOCS/"full_training_report.json").read_text())
    splits=split_data(train["config"]["seed"])
    if dataset_digest(splits)!=report["dataset_sha256"]:
        raise HTTPException(500,"Dataset evidence mismatch")
    data={r["id"]:r for r in splits["test"]}
    selected=[data[r] for r in report["evaluation_ids"]]
    return {"comparison":report,"training":train,"tickets":selected,"definitions":DEFINITIONS}


@app.post("/api/predict")
def predict(request: Request):
    text=request.text.strip()
    if len(text)<5:
        raise HTTPException(422,"Please enter a ticket with at least five characters.")
    try:
        with lock:
            model=get_engine()
            result=model.compare(text)
        return {"models":result,"quantization":model.manifest["quantization"],"base_model":model.manifest["base_model"],
                "warning":"Experimental synthetic-task classifier; mean log-probability scores are not calibrated confidence."}
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    except (OSError,RuntimeError) as exc:
        raise HTTPException(503,"Live model is currently unavailable. The verified benchmark remains accessible.") from exc


app.mount("/",StaticFiles(directory=Path(__file__).parent/"static",html=True),name="static")
