"""Configuration management for Nano-GPT."""

import yaml
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """Model architecture parameters."""
    n_layers: int = 6
    n_heads: int = 6
    embedding_dim: int = 384
    context_window: int = 256
    vocab_size: int = 50257
    n_parameters: int = 10_000_000

@dataclass
class TrainingConfig:
    """Training loop parameters."""
    batch_size: int = 32
    learning_rate: float = 6e-4
    max_epochs: int = 10
    eval_interval: int = 500
    eval_iters: int = 200
    weight_decay: float = 1e-1
    warmup_steps: int = 1000

@dataclass
class HardwareConfig:
    """Hardware-specific settings."""
    device: str = "mps"  # Metal Performance Shaders for M1
    dtype: str = "float32"

@dataclass
class DataConfig:
    """Data loading parameters."""
    dataset: str = "tinyshakespeare"
    data_dir: str = "./data"
    split_ratio: float = 0.9

@dataclass
class LoggingConfig:
    """Logging parameters."""
    use_wandb: bool = False
    log_interval: int = 100
    checkpoint_dir: str = "./checkpoints"

@dataclass
class Config:
    """Master configuration."""
    model: ModelConfig
    training: TrainingConfig
    hardware: HardwareConfig
    data: DataConfig
    logging: LoggingConfig

    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "Config":
        """Load configuration from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**data["model"]),
            training=TrainingConfig(**data["training"]),
            hardware=HardwareConfig(**data["hardware"]),
            data=DataConfig(**data["data"]),
            logging=LoggingConfig(**data["logging"]),
        )

    @classmethod
    def default(cls) -> "Config":
        """Return default configuration."""
        return cls(
            model=ModelConfig(),
            training=TrainingConfig(),
            hardware=HardwareConfig(),
            data=DataConfig(),
            logging=LoggingConfig(),
        )
