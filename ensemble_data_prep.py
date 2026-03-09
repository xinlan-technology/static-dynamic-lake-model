"""
Ensemble Data Preparation for Multi-State Lake Temperature Prediction
Collects predictions from 4 trained base models and prepares ensemble training data
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
from tqdm import tqdm

from config import Config
from model import LakeTemperatureModel
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor
from dataset import DatasetBuilder, create_dataloaders


class EnsembleDataPreparator:
    """Prepare ensemble training data from base model predictions"""
    
    def __init__(self, config, device='cuda'):
        """
        Initialize data preparator
        
        Args:
            config: Configuration object
            device: Device to use for inference
        """
        self.config = config
        self.device = device
        self.base_models = {}
        self.encoder_types = ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']
        
    def load_base_model(self, encoder_type: str) -> Tuple[LakeTemperatureModel, Dict]:
        """
        Load a single trained base model
        
        Args:
            encoder_type: Type of encoder ('lstm', 'transformer', 'cnn_lstm', 'attention_lstm')
            
        Returns:
            Tuple of (model, checkpoint_info)
        """
        model_path = self.config.fixed.output_path / f'model_{encoder_type}.pth'
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load checkpoint
        print(f"Loading {encoder_type.upper()} model from {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Create model
        model_config = checkpoint['model_config']
        model = LakeTemperatureModel(model_config, encoder_type=encoder_type)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"✓ {encoder_type.upper()} model loaded successfully")
        print(f"  Test RMSE: {checkpoint['test_results']['rmse']:.4f}°C")
        
        return model, checkpoint
    
    def load_all_base_models(self) -> Dict[str, LakeTemperatureModel]:
        """
        Load all 4 trained base models
        
        Returns:
            Dictionary mapping encoder_type to model
        """
        print("\n" + "="*60)
        print("Loading Base Models")
        print("="*60)
        
        models = {}
        
        for encoder_type in self.encoder_types:
            try:
                model, checkpoint = self.load_base_model(encoder_type)
                models[encoder_type] = model
            except FileNotFoundError as e:
                print(f"Warning: {e}")
                print(f"Skipping {encoder_type.upper()} model")
        
        if len(models) == 0:
            raise RuntimeError("No base models found! Please train base models first.")
        
        print(f"\n✓ Successfully loaded {len(models)}/4 base models")
        
        return models
    
    def collect_predictions(self, models: Dict, dataloader, desc="Collecting predictions") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collect predictions from all base models on a dataloader
        
        Args:
            models: Dictionary of base models
            dataloader: DataLoader to collect predictions from
            desc: Description for progress bar
            
        Returns:
            Tuple of (ensemble_inputs, targets, masks)
            - ensemble_inputs: [N, num_models * num_depths]
            - targets: [N, num_depths]
            - masks: [N, num_depths] boolean mask for valid depths
        """
        all_ensemble_inputs = []
        all_targets = []
        all_masks = []
        
        print(f"\n{desc}...")
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=desc):
                # Move batch to device
                batch_device = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()
                }
                
                # Collect predictions from each model
                model_predictions = []
                for encoder_type in self.encoder_types:
                    if encoder_type in models:
                        pred = models[encoder_type](batch_device)
                        model_predictions.append(pred.cpu())
                
                # Stack predictions: [batch_size, num_models, num_depths]
                # Then reshape to: [batch_size, num_models * num_depths]
                if model_predictions:
                    stacked = torch.stack(model_predictions, dim=1)
                    batch_size, num_models, num_depths = stacked.shape
                    ensemble_input = stacked.reshape(batch_size, num_models * num_depths)
                    
                    all_ensemble_inputs.append(ensemble_input)
                    all_targets.append(batch['target_temps'].cpu())
                    all_masks.append(batch['temp_mask'].cpu())
        
        # Concatenate all batches
        ensemble_inputs = torch.cat(all_ensemble_inputs, dim=0)
        targets = torch.cat(all_targets, dim=0)
        masks = torch.cat(all_masks, dim=0)
        
        print(f"✓ Collected {len(ensemble_inputs)} samples")
        print(f"  Ensemble input shape: {ensemble_inputs.shape}")
        print(f"  Target shape: {targets.shape}")
        print(f"  Mask shape: {masks.shape}")
        
        return ensemble_inputs, targets, masks
    
    def prepare_ensemble_data(self) -> Dict:
        """
        Main function to prepare ensemble training data
        
        Returns:
            Dictionary containing:
            - 'train_X', 'train_y': Training data
            - 'val_X', 'val_y': Validation data
            - 'test_X', 'test_y': Test data
            - 'num_models': Number of base models
            - 'num_depths': Number of depth layers
        """
        print("\n" + "="*60)
        print("Preparing Ensemble Data")
        print("="*60)
        
        # Load data
        print("\nLoading data...")
        loader = MultiStateDataLoader(self.config)
        data = loader.load_all_data()
        
        # Setup preprocessor
        print("Setting up preprocessor...")
        preprocessor = NLDASProcessor(self.config, data['metadata'])
        preprocessor.build_site_mapping(data['common_lakes'])
        
        # Create dataset builder
        print("Creating datasets...")
        builder = DatasetBuilder(self.config, data, preprocessor)
        
        # Create observation samples and split
        obs_samples = builder.create_observation_samples()
        obs_splits = builder.split_samples(obs_samples, split_type='three_way')
        
        # Create dataloaders
        batch_size = 64  # Larger batch for inference
        obs_loaders = create_dataloaders(self.config, obs_splits, batch_size)
        
        print(f"\nDataset sizes:")
        print(f"  Train: {len(obs_splits['train'])} samples")
        print(f"  Val:   {len(obs_splits['val'])} samples")
        print(f"  Test:  {len(obs_splits['test'])} samples")
        
        # Load all base models
        models = self.load_all_base_models()
        
        # Collect predictions on train/val/test sets
        train_X, train_y, train_mask = self.collect_predictions(
            models, obs_loaders['train'], 
            desc="Collecting training predictions"
        )
        
        val_X, val_y, val_mask = self.collect_predictions(
            models, obs_loaders['val'],
            desc="Collecting validation predictions"
        )
        
        test_X, test_y, test_mask = self.collect_predictions(
            models, obs_loaders['test'],
            desc="Collecting test predictions"
        )
        
        # Get dimensions
        num_models = len(models)
        num_depths = self.config.fixed.max_n_depths
        
        print("\n" + "="*60)
        print("Ensemble Data Preparation Complete")
        print("="*60)
        print(f"Number of base models: {num_models}")
        print(f"Number of depth layers: {num_depths}")
        print(f"Ensemble input dimension: {num_models * num_depths}")
        
        return {
            'train_X': train_X,
            'train_y': train_y,
            'train_mask': train_mask,
            'val_X': val_X,
            'val_y': val_y,
            'val_mask': val_mask,
            'test_X': test_X,
            'test_y': test_y,
            'test_mask': test_mask,
            'num_models': num_models,
            'num_depths': num_depths,
            'encoder_types': [et for et in self.encoder_types if et in models],
            'depth_grid': data['depth_grid']
        }


def main():
    """Test data preparation"""
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    preparator = EnsembleDataPreparator(config, device)
    ensemble_data = preparator.prepare_ensemble_data()
    
    # Save prepared data
    save_path = config.fixed.output_path / 'ensemble_data.pth'
    torch.save(ensemble_data, save_path)
    print(f"\n✓ Ensemble data saved to {save_path}")


if __name__ == "__main__":
    main()