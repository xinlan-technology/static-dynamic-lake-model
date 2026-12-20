"""Paths, data dimensions and training settings."""

from pathlib import Path
import os
from dataclasses import dataclass, field
from typing import List

ENCODER_TYPES = ('lstm', 'transformer', 'cnn_lstm', 'attention_lstm')


@dataclass
class FixedConfig:
    """States, data dimensions, paths, lookback, date ranges and months."""

    # States of the GLM files, read in this order (it fixes the order of the GLM samples)
    states: List[str] = field(default_factory=lambda: [
        'MN', 'WI', 'MI', 'IL', 'IN', 'IA', 'SD', 'ND', 'MO', 'AR'
    ])

    max_n_depths: int = 47  # layers of the depth grid, 0-70 m

    # Input sizes; they must match MET_FEATURES, HYDROLAKES_FEATURES and the 64 embedding columns
    met_features: int = 7
    static_features: int = 13
    embedding_dim: int = 64

    # Colab defaults; the environment variables LAKE_<FIELD>, e.g. LAKE_BASE_PATH, override them
    base_path: Path = Path('/content/drive/MyDrive/Vertical Lake Temperature Data/')
    embedding_path: Path = Path('/content/drive/MyDrive/Lake_Embedding_Results/embeddings/')
    nldas_path: Path = Path('/content/drive/MyDrive/NLDAS_Daily_US/')
    output_path: Path = Path('/content/drive/MyDrive/Lake_Temperature_Models_Paper/')
    hydrolakes_path: Path = Path('/content/drive/MyDrive/Lake_HydroLAKES_Matched/lakes_matched_hydrolakes.csv')
    observations_path: Path = Path('/content/drive/MyDrive/Lake_Temperature_ObsDepth_70pct_NoInterp/'
                                   'observations_filtered.csv')

    lookback_days: int = 30  # days in the weather window, which ends on the sample date

    data_range: tuple = ('2016-10-01', '2021-12-31')  # GLM dates; only the embedding years 2017-2021 are used
    analysis_range: tuple = ('2017-01-01', '2021-12-31')  # observation dates

    analysis_months: tuple = (6, 7, 8, 9, 10)  # June-October, for GLM, observation and product dates


@dataclass
class TrainingConfig:
    """Loader workers, search trials, epoch limits, GLM sampling rate and seed."""

    # Workers of the GLM loaders, capped at the CPU count (observation loaders use 0). Any value
    # above 0 gives the same GLM shuffles; 0 changes them.
    num_workers: int = 2
    search_trials: int = 50  # completed trials with a finite value, per encoder

    # Epoch limits of the two stages of a fit; the search uses 50 and 100
    pretrain_epochs: int = 200
    finetune_epochs: int = 400

    glm_sampling_rate: float = 0.1  # primary rate; prepare stops unless it is 0.10

    seed: int = 42


class Config:
    """Settings of a run; environment variables such as LAKE_OUTPUT_PATH override the default paths."""

    def __init__(self):
        self.fixed = FixedConfig()
        for field_name in ('base_path', 'embedding_path', 'nldas_path', 'output_path', 'hydrolakes_path',
                           'observations_path'):
            value = os.environ.get('LAKE_' + field_name.upper())
            if value:
                setattr(self.fixed, field_name, Path(value))
        self.training = TrainingConfig()
