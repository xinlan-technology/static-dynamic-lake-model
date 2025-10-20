"""
Configuration management for Minnesota lake temperature prediction
Using 30-day lookback period for meteorological data
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class FixedConfig:
    """Fixed parameters that should not be tuned"""
    # Minnesota specific
    state: str = 'MN'
    n_depths: int = 57  # Minnesota has 57 depth layers
    
    # Data dimensions
    met_features: int = 7
    static_features: int = 13
    embedding_dim: int = 64
    
    # Paths
    base_path: Path = Path('/content/drive/MyDrive/Vertical Lake Temperature Data/')
    embedding_path: Path = Path('/content/drive/MyDrive/Lake_Embedding_Results/embeddings/')
    nldas_path: Path = Path('/content/drive/MyDrive/NLDAS_Daily_US/')
    output_path: Path = Path('/content/drive/MyDrive/Lake_Temperature_Models/')
    hydrolakes_path: Path = Path('/content/drive/MyDrive/Lake_HydroLAKES_Matched/lakes_matched_hydrolakes.csv')
    
    # Time configuration
    lookback_days: int = 30  # Using 30 days of historical weather
    
    # Data range
    data_range: tuple = ('2016-12-01', '2020-12-31')  # 1 month buffer for lookback period
    analysis_range: tuple = ('2017-01-01', '2020-12-31')  # Prediction range

    # Summer months for filtering
    summer_months: tuple = (6, 7, 8)  # June, July, August

@dataclass
class HyperParameters:
    """Tunable hyperparameters with defaults"""
    # Model architecture
    lstm_hidden_dim: int = 128
    lstm_num_layers: int = 2
    bidirectional: bool = True
    fusion_dim: int = 256
    decoder_hidden_dim: int = 128
    
    # Regularization
    dropout: float = 0.1
    weight_decay: float = 1e-5
    
    # Training
    batch_size: int = 32
    learning_rate: float = 1e-3
    grad_clip_norm: float = 1.0
    
    # Optimizer
    optimizer: str = 'adamw'
    activation: str = 'relu'

class HyperparameterSearch:
    """Define search space for Optuna"""
    
    @staticmethod
    def get_search_space():
        """Define the search space for each hyperparameter"""
        return {
            'lstm_hidden_dim': ('categorical', [64, 128, 256]),
            'lstm_num_layers': ('int', 1, 3),
            'fusion_dim': ('categorical', [128, 256, 512]),
            'decoder_hidden_dim': ('categorical', [64, 128, 256]),
            'dropout': ('float', 0.1, 0.3),  # Narrower range for stability
            'weight_decay': ('loguniform', 1e-6, 1e-3),
            'batch_size': ('categorical', [32, 64, 128, 256]),
            'learning_rate': ('loguniform', 5e-5, 5e-3),
            'grad_clip_norm': ('float', 0.5, 2.0),
        }
    
    @staticmethod
    def suggest_params(trial):
        """Suggest hyperparameters for Optuna trial"""
        params = {}
        search_space = HyperparameterSearch.get_search_space()
        
        for name, config in search_space.items():
            if config[0] == 'categorical':
                params[name] = trial.suggest_categorical(name, config[1])
            elif config[0] == 'int':
                params[name] = trial.suggest_int(name, config[1], config[2])
            elif config[0] == 'float':
                params[name] = trial.suggest_float(name, config[1], config[2])
            elif config[0] == 'loguniform':
                params[name] = trial.suggest_loguniform(name, config[1], config[2])
        
        return params

@dataclass
class TrainingConfig:
    """Training configuration"""
    # Hardware
    device: str = 'cuda'
    num_workers: int = 4
    
    # Training control
    max_epochs: int = 400
    
    # Two-stage training
    pretrain_epochs: int = 200
    finetune_epochs: int = 400
    
    # Data split
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    test_ratio: float = 0.1

    # GLM sampling rate
    glm_sampling_rate: float = 0.1
    
    # Paths
    checkpoint_dir: Path = Path('./checkpoints/')
    log_dir: Path = Path('./logs/')
    
    # Random seed
    seed: int = 42

class Config:
    """Main configuration class"""
    
    def __init__(self, hyperparams: Dict[str, Any] = None):
        self.fixed = FixedConfig()
        self.hp = HyperParameters()
        self.training = TrainingConfig()
        
        if hyperparams:
            for key, value in hyperparams.items():
                if hasattr(self.hp, key):
                    setattr(self.hp, key, value)
        
        # Create directories
        self.training.checkpoint_dir.mkdir(exist_ok=True, parents=True)
        self.training.log_dir.mkdir(exist_ok=True, parents=True)
        self.fixed.output_path.mkdir(exist_ok=True, parents=True) 
    
    def get_model_config(self):
        """Get model configuration dictionary"""
        return {
            'n_depths': self.fixed.n_depths,
            'met_input_dim': self.fixed.met_features,
            'static_dim': self.fixed.static_features,
            'embedding_dim': self.fixed.embedding_dim,
            'lstm_hidden_dim': self.hp.lstm_hidden_dim,
            'lstm_num_layers': self.hp.lstm_num_layers,
            'bidirectional': self.hp.bidirectional,
            'fusion_dim': self.hp.fusion_dim,
            'decoder_hidden_dim': self.hp.decoder_hidden_dim,
            'dropout': self.hp.dropout,
            'activation': self.hp.activation,
            'lookback_days': self.fixed.lookback_days,
        }