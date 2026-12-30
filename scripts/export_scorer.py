"""Export one ONNX Llama scorer with a switchable trained LoRA adapter.

The ONNX graph returns the exact candidate mean log probability before
quantization. A scalar selects baseline (0) or fine-tuned adapter (1).
The optional deployment quantization is separate from the PyTorch benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from peft.tuners.lora.layer import LoraLayer

from modelforge.modeling import load_base, load_adapter, load_tokenizer, encode_prompt, encode_label, score_candidates


class GatedLoRA(nn.Module):
    def __init__(self, layer: LoraLayer):
        super().__init__()
        self.base = layer.get_base_layer()
        if not isinstance(self.base, nn.Linear):
            raise TypeError("Exporter supports Linear attention adapters")
        self.a = layer.lora_A["default"]
        self.b = layer.lora_B["default"]
        self.scaling = float(layer.scaling["default"])
        self.scale = torch.ones(1)

    def forward(self, x):
        return self.base(x) + self.b(self.a(x)) * self.scaling * self.scale


def replace_adapters(module):
    gates = []
    for name, child in list(module.named_children()):
        if isinstance(child, LoraLayer):
            new = GatedLoRA(child)
            setattr(module, name, new)
            gates.append(new)
        else:
            gates.extend(replace_adapters(child))
    return gates


class CandidateScorer(nn.Module):
    def __init__(self, causal_lm, gates):
        super().__init__()
        self.backbone = causal_lm.model
        self.head = causal_lm.lm_head
        # Gates are already registered beneath backbone.
        self.gates = tuple(gates)

    def forward(self, input_ids, attention_mask, answer_positions, target_ids, adapter_scale):
        for gate in self.gates:
            gate.scale = adapter_scale
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               use_cache=False, return_dict=True).last_hidden_state
        selected = torch.index_select(hidden, 1, answer_positions)
        log_probs = torch.log_softmax(self.head(selected).float(), dim=-1)
        return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1).mean(dim=-1)


def example_inputs(tokenizer, text, label, scale):
    prompt, answer = encode_prompt(tokenizer, text), encode_label(tokenizer, label)
    values = torch.tensor([prompt + answer], dtype=torch.long)
    return values, torch.ones_like(values), torch.arange(len(prompt)-1, len(prompt)+len(answer)-1), torch.tensor([answer]), torch.tensor([scale], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="artifacts/lora")
    parser.add_argument("--out", default="artifacts/deployment")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    from onnxruntime.quantization import quantize_dynamic, QuantType
    import onnxruntime as ort
    source = Path(args.adapter)
    report = json.loads((source/"training_report.json").read_text())
    cfg = report["config"]
    if cfg["mode"] != "lora":
        raise ValueError("Export a standard LoRA adapter; QLoRA deployment requires a separate conversion")
    model = load_base(cfg["model_id"], report["resolved_revision"], "cpu")
    tokenizer = load_tokenizer(cfg["model_id"], report["resolved_revision"])
    model = load_adapter(model, source)
    base = model.get_base_model()
    base.config._attn_implementation = "eager"
    probe_text="The user cannot sign in to the account."
    original_tuned=score_candidates(model,tokenizer,probe_text,cfg["max_length"],1)["ACCESS"]
    with model.disable_adapter():
        original_base=score_candidates(model,tokenizer,probe_text,cfg["max_length"],1)["ACCESS"]
    gates = replace_adapters(base)
    if not gates:
        raise RuntimeError("No active LoRA layers found")
    scorer = CandidateScorer(base, gates).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(out/"tokenizer")
    # One candidate at a time, dynamic sequence and answer lengths.
    inputs = example_inputs(tokenizer, "The user cannot sign in to the account.", "ACCESS", 1)
    names = ["input_ids","attention_mask","answer_positions","target_ids","adapter_scale"]
    with torch.inference_mode():
        expected = scorer(*inputs).numpy()
        torch.onnx.export(scorer, inputs, str(out/"scorer_fp32.onnx"),
                          input_names=names, output_names=["score"], opset_version=17,
                          dynamic_axes={"input_ids":{1:"sequence"},"attention_mask":{1:"sequence"},
                                        "answer_positions":{0:"answer_length"},"target_ids":{1:"answer_length"}})
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.threads
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.disable_prepacking","1")
    session=ort.InferenceSession(str(out/"scorer_fp32.onnx"),options,providers=["CPUExecutionProvider"])
    observed=session.run(None,{name:value.numpy() for name,value in zip(names,inputs)})[0]
    if abs(float(expected[0])-float(observed[0])) > 0.01:
        raise RuntimeError(f"FP32 export parity check failed: {expected} vs {observed}")
    zero_inputs=example_inputs(tokenizer,"The user cannot sign in to the account.","ACCESS",0)
    baseline=session.run(None,{name:value.numpy() for name,value in zip(names,zero_inputs)})[0]
    if abs(float(baseline[0])-original_base)>0.01 or abs(float(observed[0])-original_tuned)>0.01:
        raise RuntimeError("ONNX scorer differs from the original baseline or trained adapter")
    if abs(float(baseline[0])-float(observed[0]))<1e-5:
        raise RuntimeError("Adapter switch did not change scores")
    del session
    quantize_dynamic(str(out/"scorer_fp32.onnx"),str(out/"scorer_int8.onnx"),
                     weight_type=QuantType.QInt8,op_types_to_quantize=["MatMul","Gather"],
                     per_channel=False)
    q=ort.InferenceSession(str(out/"scorer_int8.onnx"),options,providers=["CPUExecutionProvider"])
    qs=q.run(None,{name:value.numpy() for name,value in zip(names,inputs)})[0]
    qb=q.run(None,{name:value.numpy() for name,value in zip(names,zero_inputs)})[0]
    if not all(torch.isfinite(torch.as_tensor(x)).all() for x in (qs,qb)):
        raise RuntimeError("Invalid quantized scores")
    out.joinpath("deployment_manifest.json").write_text(json.dumps({
        "base_model":cfg["model_id"], "revision":report["resolved_revision"],
        "dataset_sha256":report["dataset_sha256"],"adapter_training_samples":report["train_samples"],
        "quantization":"ONNX Runtime dynamic INT8 MatMul/Gather quantization (distinct from PyTorch benchmark)",
        "fp32_parity_absolute_error":abs(float(expected[0])-float(observed[0])),
        "original_baseline_parity_absolute_error":abs(float(baseline[0])-original_base),
        "original_adapter_parity_absolute_error":abs(float(observed[0])-original_tuned),
        "fp32_export_bytes":(out/"scorer_fp32.onnx").stat().st_size,
        "int8_export_bytes":(out/"scorer_int8.onnx").stat().st_size,
        "probe_fp32_baseline":float(baseline[0]),"probe_fp32_adapter":float(observed[0]),
        "probe_int8_baseline":float(qb[0]),"probe_int8_adapter":float(qs[0]),
        "probe_text":"The user cannot sign in to the account.","probe_label":"ACCESS",
        "gated_layers":len(gates)
    },indent=2)+"\n")
    print(out.joinpath("deployment_manifest.json").read_text(),flush=True)


if __name__ == "__main__":
    main()
