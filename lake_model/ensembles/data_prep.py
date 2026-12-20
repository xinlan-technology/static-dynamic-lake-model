"""Normalization check before ensemble inference."""

from lake_model.checkpoints import compare_normalization_stats
from lake_model.config import ENCODER_TYPES


def require_training_normalization(observation_stats, checkpoints):
    """Raise ValueError if observation_stats differ from the normalization statistics of the base models."""
    matches, largest = compare_normalization_stats(
        observation_stats, checkpoints[ENCODER_TYPES[0]]['normalization_stats'],
    )
    if not matches:
        raise ValueError(
            "Observation normalization statistics differ from those of base-model training "
            f"(largest absolute difference {largest:.3g})"
        )
