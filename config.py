from dataclasses import dataclass, field
from typing import List

from data.labels import DEFAULT_MULTI_LABEL_CLASS_WEIGHTS


@dataclass
class ExperimentConfig:
    model_name: str
    label_mode: str
    transform_name: str
    base_dir: str
    save_dir: str

    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 50
    patience: int = 5
    seed: int = 42

    use_amp: bool = True
    use_recon_loss: bool = False
    recon_weight: float = 0.1

    multi_label_class_weights: List[float] = field(
        default_factory=lambda: list(DEFAULT_MULTI_LABEL_CLASS_WEIGHTS)
    )

    scheduler_factor: float = 0.8
    scheduler_patience: int = 5
