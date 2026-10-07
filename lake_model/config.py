"""Paths, data dimensions and training settings."""

from pathlib import Path
import os
from dataclasses import dataclass, field
from typing import List

ENCODER_TYPES = ('lstm', 'transformer', 'cnn_lstm', 'attention_lstm')

@dataclass
class FixedConfig:
    """States, data dimensions, paths, lookback, date ranges and months."""

    states: List[str] = field(default_factory=lambda: [
        'MN', 'WI', 'MI', 'IL', 'IN', 'IA', 'SD', 'ND', 'MO', 'AR'
    ])

    max_n_depths: int = 47  # layers of the depth grid, 0-70 m

    met_features: int = 7
    static_features: int = 13
    embedding_dim: int = 64

    base_path: Path = Path('/content/drive/MyDrive/Vertical Lake Temperature Data/')
    embedding_path: Path = Path('/content/drive/MyDrive/Lake_Embedding_Results/embeddings/')
    nldas_path: Path = Path('/content/drive/MyDrive/NLDAS_Daily_US/')
    output_path: Path = Path('/content/drive/MyDrive/Lake_Temperature_Models_Paper/')
    hydrolakes_path: Path = Path('/content/drive/MyDrive/Lake_HydroLAKES_Matched/lakes_matched_hydrolakes.csv')
    observations_path: Path = Path('/content/drive/MyDrive/Lake_Temperature_ObsDepth_70pct_NoInterp/observations_filtered.csv')

    lookback_days: int = 30

    data_range: tuple = ('2016-10-01', '2021-12-31')  # GLM simulations
    analysis_range: tuple = ('2017-01-01', '2021-12-31')  # observations

    analysis_months: tuple = (6, 7, 8, 9, 10)

@dataclass
class TrainingConfig:
    """Loader workers, search trials, epoch limits, GLM sampling rate and seed."""
    num_workers: int = 2  # capped at the CPU count
    search_trials: int = 50

    pretrain_epochs: int = 200
    finetune_epochs: int = 400

    glm_sampling_rate: float = 0.1

    seed: int = 42

class Config:
    """Settings of a run; environment variables such as LAKE_OUTPUT_PATH override the default paths."""

    def __init__(self):
        self.fixed = FixedConfig()
        for field_name in ('base_path', 'embedding_path', 'nldas_path', 'output_path',
                           'hydrolakes_path', 'observations_path'):
            value = os.environ.get('LAKE_' + field_name.upper())
            if value:
                setattr(self.fixed, field_name, Path(value))
        self.training = TrainingConfig()
