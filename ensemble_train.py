"""
Train Depth-wise Ensemble for Multi-State Lake Temperature Prediction
Simplified version: No early stopping, no plotting
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from pathlib import Path

from config import Config
from ensemble import DepthWiseEnsemble, set_seed
from ensemble_data_prep import EnsembleDataPreparator


class EnsembleTrainer:
    """Train and evaluate depth-wise ensemble model"""
    
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_rmse': []
        }
    
    def create_dataloaders(self, ensemble_data: dict, batch_size: int = 32) -> dict:
        """
        Create DataLoaders from ensemble data
        
        Args:
            ensemble_data: Dictionary with train/val/test data
            batch_size: Batch size for training
            
        Returns:
            Dictionary of DataLoaders
        """
        # Create datasets (include mask)
        train_dataset = TensorDataset(
            ensemble_data['train_X'],
            ensemble_data['train_y'],
            ensemble_data['train_mask'].float()
        )
        val_dataset = TensorDataset(
            ensemble_data['val_X'],
            ensemble_data['val_y'],
            ensemble_data['val_mask'].float()
        )
        test_dataset = TensorDataset(
            ensemble_data['test_X'],
            ensemble_data['test_y'],
            ensemble_data['test_mask'].float()
        )
        
        # Create loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }
    
    def train_epoch(self, model, dataloader, criterion, optimizer):
        """Train for one epoch"""
        model.train()
        total_loss = 0
        n_batches = 0
        
        for X_batch, y_batch, mask_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            mask_batch = mask_batch.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            predictions = model(X_batch)
            
            # Masked loss: only compute loss on valid depths
            squared_errors = (predictions - y_batch) ** 2
            masked_errors = squared_errors * mask_batch
            loss = masked_errors.sum() / mask_batch.sum()
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches if n_batches > 0 else float('inf')
    
    def validate(self, model, dataloader, criterion):
        """Validate model"""
        model.eval()
        total_loss = 0
        total_squared_error = 0
        total_valid_points = 0
        n_batches = 0
        
        with torch.no_grad():
            for X_batch, y_batch, mask_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                mask_batch = mask_batch.to(self.device)
                
                predictions = model(X_batch)
                
                # Masked loss
                squared_errors = (predictions - y_batch) ** 2
                masked_errors = squared_errors * mask_batch
                loss = masked_errors.sum() / mask_batch.sum()
                
                total_loss += loss.item()
                n_batches += 1
                
                # Accumulate for RMSE calculation
                total_squared_error += masked_errors.sum().item()
                total_valid_points += mask_batch.sum().item()
        
        avg_loss = total_loss / n_batches if n_batches > 0 else float('inf')
        rmse = np.sqrt(total_squared_error / total_valid_points) if total_valid_points > 0 else float('inf')
        
        return avg_loss, rmse
    
    def train(self, model, dataloaders, epochs=400, learning_rate=0.001, 
              weight_decay=1e-5, patience=999999):
        """
        Train ensemble model
        
        Args:
            model: DepthWiseEnsemble model
            dataloaders: Dictionary of train/val/test loaders
            epochs: Maximum number of epochs
            learning_rate: Learning rate
            weight_decay: Weight decay
            patience: Early stopping patience (default very large = no early stopping)
            
        Returns:
            Trained model
        """
        print("\n" + "="*60)
        print("Training Depth-wise Ensemble")
        print("="*60)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-7
        )
        
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            # Train
            train_loss = self.train_epoch(
                model, dataloaders['train'], criterion, optimizer
            )
            
            # Validate
            val_loss, val_rmse = self.validate(
                model, dataloaders['val'], criterion
            )
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Logging
            if epoch % 10 == 0 or epoch == 1:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val RMSE: {val_rmse:.4f}°C, "
                      f"LR: {current_lr:.2e}")
            
            # Early stopping check
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
        
        # Load best model
        if best_model_state:
            model.load_state_dict(best_model_state)
            print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
        
        return model
    
    def evaluate(self, model, test_loader):
        """Evaluate on test set"""
        criterion = nn.MSELoss()
        test_loss, test_rmse = self.validate(model, test_loader, criterion)
        
        print("\n" + "="*60)
        print("Test Set Evaluation")
        print("="*60)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}°C")
        
        return {'loss': test_loss, 'rmse': test_rmse}


def main():
    """Main training pipeline - Simplified"""
    
    # Set random seed
    set_seed(42)
    
    # Setup
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Step 1: Prepare ensemble data
    print("="*60)
    print("Preparing Ensemble Data")
    print("="*60)
    preparator = EnsembleDataPreparator(config, device)
    ensemble_data = preparator.prepare_ensemble_data()
    
    # Step 2: Create ensemble model
    print("\n" + "="*60)
    print("Creating Ensemble Model")
    print("="*60)
    num_models = ensemble_data['num_models']
    num_depths = ensemble_data['num_depths']
    
    ensemble_model = DepthWiseEnsemble(
        num_models=num_models,
        num_depths=num_depths,
        equal_init=True
    ).to(device)
    
    print(f"Number of base models: {num_models}")
    print(f"Number of depth layers: {num_depths}")
    
    # Step 3: Train ensemble
    print("\n" + "="*60)
    print("Training Ensemble")
    print("="*60)
    trainer = EnsembleTrainer(config, device)
    dataloaders = trainer.create_dataloaders(ensemble_data, batch_size=32)
    
    ensemble_model = trainer.train(
        ensemble_model,
        dataloaders,
        epochs=400,
        learning_rate=0.001,
        weight_decay=1e-5,
        patience=999999  # No early stopping
    )
    
    # Step 4: Evaluate
    test_results = trainer.evaluate(ensemble_model, dataloaders['test'])
    
    # Step 5: Show learned weights
    learned_weights = ensemble_model.get_weights()
    print("\n" + "="*60)
    print("Learned Weights")
    print("="*60)
    print("Depth  | " + " | ".join(f"{et:12s}" for et in ensemble_data['encoder_types']))
    print("-" * 60)
    depth_grid = ensemble_data['depth_grid']
    for depth_idx in range(num_depths):
        depth_value = depth_grid[depth_idx]
        weights_str = " | ".join(f"{w:.4f}" for w in learned_weights[depth_idx])
        print(f"{depth_value:6.2f}m | {weights_str}")
    
    # Step 6: Save results
    output_dir = config.fixed.output_path / 'ensemble_results'
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Save model
    torch.save({
            'model_state_dict': ensemble_model.state_dict(),
            'num_models': num_models,
            'num_depths': num_depths,
            'encoder_types': ensemble_data['encoder_types'],
            'learned_weights': learned_weights,
            'test_results': test_results,
            'depth_grid': ensemble_data['depth_grid']
        }, output_dir / 'ensemble_model.pth')
    
    # Save weights CSV
    import pandas as pd
    depth_grid = ensemble_data['depth_grid']
    weights_df = pd.DataFrame(
        learned_weights,
        columns=ensemble_data['encoder_types'],
        index=[f"{depth_grid[i]:.2f}m" for i in range(num_depths)]
    )
    weights_df.to_csv(output_dir / 'learned_weights.csv')
    
    print(f"\n{'='*60}")
    print("Ensemble Training Complete!")
    print('='*60)
    print(f"Final Test RMSE: {test_results['rmse']:.4f}°C")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()