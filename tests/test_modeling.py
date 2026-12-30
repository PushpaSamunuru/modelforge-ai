"""Offline tests with a randomly initialized tiny Llama and a local tokenizer."""
import json
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from modelforge.config import TrainConfig
from modelforge.data import LABELS, split_data, write_dataset
from modelforge.modeling import (
    Collator, create_adapter, make_example, score_candidates, prompt_message, seed_everything,
)
from modelforge.train import train
from modelforge.evaluate import evaluate


@pytest.fixture
def tiny_model(tmp_path):
    seed_everything(17)
    pre = Whitespace()
    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "[BOS]": 3}
    for split in split_data().values():
        for record in split:
            for token, _ in pre.pre_tokenize_str(prompt_message(record["text"])):
                if token not in vocab:
                    vocab[token] = len(vocab)
    for label in LABELS:
        if label not in vocab:
            vocab[label] = len(vocab)
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                        pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]")
    config = LlamaConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=1,
        max_position_embeddings=256, pad_token_id=1, bos_token_id=3, eos_token_id=2,
    )
    model = LlamaForCausalLM(config)
    folder = tmp_path / "tiny-model"
    model.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    return model, tokenizer, folder


def test_prompt_is_masked_and_pad_is_ignored(tiny_model):
    _, tokenizer, _ = tiny_model
    a = make_example(tokenizer, "I cannot sign in.", "ACCESS", 256)
    b = make_example(tokenizer, "The laptop fell on the floor and its screen broke.", "HARDWARE", 256)
    batch = Collator(tokenizer.pad_token_id)([a, b])
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    assert (batch["labels"] != -100).sum().item() == 4
    assert a["labels"][-1] == tokenizer.eos_token_id
    assert all(x == -100 for x in a["labels"][:-2])


def test_candidate_batching_is_equivalent(tiny_model):
    model, tokenizer, _ = tiny_model
    model.eval()
    a = score_candidates(model, tokenizer, "I cannot log in.", 256, 1)
    b = score_candidates(model, tokenizer, "I cannot log in.", 256, 5)
    assert set(a) == set(LABELS)
    for key in LABELS:
        assert a[key] == pytest.approx(b[key], abs=1e-5)


def test_only_adapter_parameters_are_trainable(tiny_model):
    model, _, _ = tiny_model
    model = create_adapter(model, TrainConfig())
    active = [name for name, param in model.named_parameters() if param.requires_grad]
    assert active and all("lora_" in name for name in active)


@pytest.mark.integration
def test_offline_train_and_compare(tiny_model, tmp_path):
    _, _, base = tiny_model
    data_dir, adapter_dir = tmp_path / "data", tmp_path / "adapter"
    write_dataset(data_dir)
    cfg = TrainConfig(model_id=str(base), revision="main", device="cpu",
                      data_dir=str(data_dir), output_dir=str(adapter_dir),
                      epochs=1, batch_size=2, grad_accum=2, train_limit=5,
                      validation_limit=5, local_only=True, threads=1)
    r = train(cfg)
    assert r["optimizer_steps"] == 2
    assert r["trainable_parameters"] < r["total_parameters"]
    assert (adapter_dir / "adapter_model.safetensors").exists()
    metrics = evaluate(str(adapter_dir), str(data_dir), str(tmp_path / "compare.json"),
                       device="cpu", limit=5, local_only=True, threads=1)
    assert metrics["test_samples"] == 5
    assert set(metrics["variants"]) == {
        "baseline_fp32", "lora_fp32", "lora_fp32_sequential", "lora_merged_fp32", "lora_merged_dynamic_int8"
    }
    assert "int8_vs_merged_fp32_state_size_reduction_percent" in metrics["comparison"]
    for row in metrics["variants"].values():
        assert 0 <= row["accuracy"] <= 1
        assert row["p50_ms"] > 0
