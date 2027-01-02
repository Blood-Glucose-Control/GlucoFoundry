"""
Sundial configuration classes.
"""

from ..base import ModelConfig, TrainingBackend


class SundialConfig(ModelConfig):
    """Configuration class for Sundial models.

    Sundial has no ``model_path`` setting: the model always loads
    ``thuml/sundial-base-128m`` at a pinned revision.
    """

    def __init__(self, **kwargs):
        if kwargs.get("model_path") is not None:
            raise TypeError(
                "SundialConfig takes no model_path: Sundial always loads "
                "thuml/sundial-base-128m at a pinned revision. Remove "
                "model_path from the settings or the saved config."
            )
        sundial_specific_params = {"num_samples"}

        # Filter out Sundial-specific params from kwargs for parent class
        base_kwargs = {
            k: v for k, v in kwargs.items() if k not in sundial_specific_params
        }
        # Sundial is used zero-shot only.
        base_kwargs.setdefault("training_mode", "zero_shot")
        base_kwargs.setdefault("freeze_backbone", True)

        # Call parent with filtered kwargs
        super().__init__(**base_kwargs)

        # Set Sundial-specific defaults
        self.model_type = "sundial"
        self.training_backend = TrainingBackend.TRANSFORMERS
        self.num_samples = kwargs.get("num_samples", 50)
