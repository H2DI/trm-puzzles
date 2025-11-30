from dataclasses import dataclass, field


@dataclass
class DataConfig:
    train_file: str = "data/mate_in_1.npz"
    val_file: str = "data/mate_in_1_val.npz"
    batch_size: int = 32


@dataclass
class ModelConfig:
    dim: int = 256
    H_cycles: int = 3
    L_cycles: int = 6


@dataclass
class TrainConfig:
    lr: float = 1e-4
    weight_decay: float = 0.1
    epochs: int = 20

    log_interval: int = 32
    val_interval: int = 64
    val_batches: int = 32
    log_dir: str = "runs/trm_puzzle"

    checkpoint_steps: int = 512
    checkpoint_dir: str = "checkpoints"
    supervision_N = 4


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
