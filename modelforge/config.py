from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class TrainConfig:
    model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    revision: str = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    mode: str = "lora"
    data_dir: str = "data/generated"
    output_dir: str = "artifacts/lora"
    seed: int = 42
    epochs: int = 3
    batch_size: int = 4
    grad_accum: int = 4
    learning_rate: float = 0.0002
    max_length: int = 256
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    train_limit: int | None = None
    validation_limit: int | None = None
    device: str = "auto"
    threads: int = 2
    local_only: bool = False

    def validate(self) -> None:
        if self.mode not in {"lora", "qlora"}:
            raise ValueError("mode must be lora or qlora")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if min(self.epochs, self.batch_size, self.grad_accum, self.rank, self.alpha, self.threads) < 1:
            raise ValueError("Training counts and thread count must be positive")
        if self.learning_rate <= 0 or not 0 <= self.dropout < 1 or self.max_length < 32:
            raise ValueError("Invalid learning rate, dropout, or max_length")
        if not self.targets or not all(isinstance(t, str) and t for t in self.targets):
            raise ValueError("Specify at least one LoRA target module")
        for limit in (self.train_limit, self.validation_limit):
            if limit is not None and limit < 5:
                raise ValueError("Data limits must be at least five")

    @classmethod
    def load(cls, filename: str | Path) -> "TrainConfig":
        cfg = cls(**json.loads(Path(filename).read_text()))
        cfg.validate()
        return cfg
