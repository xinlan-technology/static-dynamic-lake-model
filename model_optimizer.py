"""
Hyperparameter optimization using Optuna
Searches for best model configuration for each encoder type
Supports 4 encoder types: lstm, transformer, cnn_lstm, attention_lstm
"""

import optuna
import torch
import numpy as np
from typing import Dict, Any
from pathlib import Path
import json

from config import Config
from model import LakeTemperatureModel
from dataset import DatasetBuilder, create_dataloaders
from trainer import Trainer
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor


class HyperparameterOptimizer:
    """Optimize hyperparameters using Optuna for a specific encoder type"""
    
    def __init__(self, config, encoder_type='lstm', n_trials=50, device='cuda'):
        """
        Initialize optimizer
        
        Args:
            config: Configuration object
            encoder_type: Type of encoder ('lstm', 'transformer', 'cnn_lstm', 'attention_lstm')
            n_trials: Number of optimization trials
            device: Device to use for training
        """
        self.config = config
        self.encoder_type = encoder_type
        self.n_trials = n_trials
        self.device = device
        
        print(f"Optimizing hyperparameters for {encoder_type.upper()} encoder")
        
        # Load data once
        print("Loading data...")
        loader = MultiStateDataLoader(config)
        self.data = loader.load_all_data()
        
        # Setup preprocessor
        self.preprocessor = NLDASProcessor(config, self.data['metadata'])
        self.preprocessor.build_site_mapping(self.data['common_lakes'])
        
        # Create dataset builder
        self.builder = DatasetBuilder(config, self.data, self.preprocessor)
        
        # Prepare datasets
        self._prepare_datasets()
        
    def _prepare_datasets(self):
        """Prepare GLM and observation datasets"""
        print("Preparing datasets...")
        
        # GLM samples for pretraining - two-way split
        print("Creating GLM samples with sampling...")
        glm_samples = self.builder.create_glm_samples()
        glm_splits = self.builder.split_samples(glm_samples, split_type='two_way')
        
        # Observation samples for fine-tuning - three-way split  
        print("Creating observation samples...")
        obs_samples = self.builder.create_observation_samples()
        obs_splits = self.builder.split_samples(obs_samples, split_type='three_way')
        
        # Print data balance
        print(f"\nData balance:")
        print(f"  GLM samples (after {self.config.training.glm_sampling_rate*100:.0f}% sampling): {len(glm_samples)}")
        print(f"  Observation samples: {len(obs_samples)}")
        if len(obs_samples) > 0:
            print(f"  Ratio: {len(glm_samples)/len(obs_samples):.1f}:1")
        
        # Store splits
        self.glm_splits = glm_splits
        self.obs_splits = obs_splits
    
    def create_model_config(self, trial):
        """
        Create model configuration from trial suggestions
        
        Note: Structural parameters (nhead, num_layers, etc.) are fixed
        because encoder architectures are already defined in model.py
        """
        return {
            # Fixed parameters (architecture is predefined)
            'n_depths': self.config.fixed.max_n_depths,
            'met_input_dim': 7,
            'static_dim': 13,
            'embedding_dim': 64,
            'bidirectional': False,
            'lstm_num_layers': 2,  # Only used by TransformerEncoder
            'lookback_days': 30,
            
            # Tunable parameters (affect training and capacity)
            'lstm_hidden_dim': trial.suggest_categorical('lstm_hidden_dim', [32, 64, 128]),
            'fusion_dim': trial.suggest_categorical('fusion_dim', [128, 256]),
            'decoder_hidden_dim': trial.suggest_categorical('decoder_hidden_dim', [64, 128]),
            'dropout': trial.suggest_float('dropout', 0.3, 0.5, step=0.1),
            'activation': 'relu'  # Fixed (uses default from config)
        }
    
    def create_training_config(self, trial):
        """Create training configuration from trial suggestions"""
        return {
            'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256]),
            'learning_rate': trial.suggest_loguniform('learning_rate', 1e-4, 1e-3), 
            'weight_decay': trial.suggest_loguniform('weight_decay', 1e-4, 1e-2), 
            'grad_clip_norm': trial.suggest_float('grad_clip_norm', 0.5, 1.5),
            'pretrain_epochs': 50,   # Fixed for hyperopt
            'finetune_epochs': 100,  # Fixed for hyperopt
        }
    
    def objective(self, trial):
        """Objective function for Optuna"""
        # Create configurations
        model_config = self.create_model_config(trial)
        training_config = self.create_training_config(trial)
        
        # Update config with trial parameters
        self.config.hp.learning_rate = training_config['learning_rate']
        self.config.hp.weight_decay = training_config['weight_decay']
        self.config.hp.grad_clip_norm = training_config['grad_clip_norm']
        
        # Create dataloaders with trial batch size
        batch_size = training_config['batch_size']
        
        glm_loaders = create_dataloaders(self.config, self.glm_splits, batch_size)
        obs_loaders = create_dataloaders(self.config, self.obs_splits, batch_size)
        
        try:
            # Create model with specific encoder type
            model = LakeTemperatureModel(model_config, encoder_type=self.encoder_type)
            
            # Create trainer
            trainer = Trainer(model, self.config, self.device)
            
            # Stage 1: Pretrain
            pretrain_loss = trainer.pretrain(
                glm_loaders['train'], 
                glm_loaders['val'],
                epochs=training_config['pretrain_epochs']
            )
            
            # Stage 2: Finetune
            finetune_loss = trainer.finetune(
                obs_loaders['train'],
                obs_loaders['val'],
                epochs=training_config['finetune_epochs']
            )
            
            # Return final validation loss
            return finetune_loss
            
        except Exception as e:
            print(f"Trial failed: {e}")
            return float('inf')
    
    def optimize(self):
        """Run hyperparameter optimization"""
        print("\n" + "="*60)
        print(f"Starting Hyperparameter Optimization for {self.encoder_type.upper()}")
        print(f"Number of trials: {self.n_trials}")
        print("="*60)
        
        # Create study
        study = optuna.create_study(
            direction='minimize',
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10)
        )
        
        # Optimize
        study.optimize(self.objective, n_trials=self.n_trials)
        
        # Print results
        print("\n" + "="*60)
        print("Optimization Complete")
        print("="*60)
        
        print(f"\nBest trial:")
        trial = study.best_trial
        print(f"  Value: {trial.value:.4f}")
        
        print("\nBest params:")
        for key, value in trial.params.items():
            print(f"  {key}: {value}")
        
        # Save results with encoder type
        results = {
            'encoder_type': self.encoder_type,
            'best_value': trial.value,
            'best_params': trial.params,
            'n_trials': len(study.trials)
        }
        
        results_file = f'best_params_{self.encoder_type}.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_file}")
        
        return study.best_params
    
    def train_best_model(self, best_params=None):
        """Train model with best parameters"""
        if best_params is None:
            # Load from file
            results_file = f'best_params_{self.encoder_type}.json'
            with open(results_file, 'r') as f:
                results = json.load(f)
                best_params = results['best_params']
        
        print("\n" + "="*60)
        print(f"Training {self.encoder_type.upper()} with Best Parameters")
        print("="*60)
        
        # Create model config
        model_config = {
            'n_depths': self.config.fixed.max_n_depths,
            'met_input_dim': 7,
            'static_dim': 13,
            'embedding_dim': 64,
            'bidirectional': False,
            'lstm_num_layers': 2,  # Only used by TransformerEncoder
            'lookback_days': 30,
            'lstm_hidden_dim': best_params['lstm_hidden_dim'],
            'fusion_dim': best_params['fusion_dim'],
            'decoder_hidden_dim': best_params['decoder_hidden_dim'],
            'dropout': best_params['dropout'],
            'activation': 'relu'
        }
        
        # Update training config
        self.config.hp.learning_rate = best_params['learning_rate']
        self.config.hp.weight_decay = best_params['weight_decay']
        self.config.hp.grad_clip_norm = best_params['grad_clip_norm']
        
        # Create full dataloaders
        batch_size = best_params['batch_size']
        glm_loaders = create_dataloaders(self.config, self.glm_splits, batch_size)
        obs_loaders = create_dataloaders(self.config, self.obs_splits, batch_size)
        
        # Train model with specific encoder type
        model = LakeTemperatureModel(model_config, encoder_type=self.encoder_type)
        trainer = Trainer(model, self.config, self.device)
        
        # Full training with more epochs
        trainer.pretrain(glm_loaders['train'], glm_loaders['val'], 
                        epochs=self.config.training.pretrain_epochs, save_history=True)
        trainer.finetune(obs_loaders['train'], obs_loaders['val'],
                        epochs=self.config.training.finetune_epochs, save_history=True)
        
        # Test
        test_results = trainer.test(obs_loaders['test'])

        # Save best model with encoder type in filename
        model_path = self.config.fixed.output_path / f'model_{self.encoder_type}.pth'
        torch.save({
            'encoder_type': self.encoder_type,
            'model_state_dict': model.state_dict(),
            'model_config': model_config,
            'best_params': best_params,
            'test_results': test_results,
            'normalization_stats': obs_loaders['stats']
        }, model_path)
        
        print(f"\nBest {self.encoder_type.upper()} model saved to {model_path}")
        
        return model, trainer, test_results