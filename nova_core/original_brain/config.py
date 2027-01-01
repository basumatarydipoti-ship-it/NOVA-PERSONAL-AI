"""Configuration for the isolated NOVA Original Brain project."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class BrainConfig:
    """Runtime-independent settings; no external model API is configured."""

    project_name: str = "NOVA Original Brain"
    mode: str = "research"
    model_directory: str = "nova_core/original_brain/models"
    dataset_directory: str = "nova_core/original_brain/datasets"
    checkpoint_directory: str = "nova_core/original_brain/checkpoints"
    training_enabled: bool = False
    auto_promote_models: bool = False

    @classmethod
    def from_environment(cls) -> "BrainConfig":
        """Read safe operational switches without exposing secret values."""
        return cls(
            mode=os.getenv("NOVA_BRAIN_MODE", "research").strip().lower(),
            training_enabled=os.getenv(
                "NOVA_BRAIN_TRAINING_ENABLED", "false"
            ).strip().lower() == "true",
            auto_promote_models=os.getenv(
                "NOVA_BRAIN_AUTO_PROMOTE", "false"
            ).strip().lower() == "true",
        )
