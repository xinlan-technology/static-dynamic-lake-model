"""
Training logic for lake temperature model
Handles two-stage training: GLM pretraining and observation fine-tuning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import matplotlib.pyplot as plt


class Trainer:
    """Model trainer with two-stage training support"""
    
    def __init__(self, model, config, device='cuda'):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'val_rmse': []}
        
    def train_epoch(self, dataloader, criterion, optimizer, grad_clip_norm=1.0):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        n_batches = 0
        
        for batch in dataloader:
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            optimizer.zero_grad()
            predictions = self.model(batch)
            loss = criterion(predictions, batch['target_temps'], batch['temp_mask'])
            
            # Skip if loss is invalid
            if torch.isnan(loss) or loss.item() == 0:
                continue
                
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
            
            # Update weights
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
        return total_loss / n_batches if n_batches > 0 else float('inf')
    
    def validate(self, dataloader, criterion):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        total_mse = 0
        n_samples = 0
        n_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Forward pass
                predictions = self.model(batch)
                loss = criterion(predictions, batch['target_temps'], batch['temp_mask'])
                
                if not torch.isnan(loss) and loss.item() > 0:
                    total_loss += loss.item()
                    n_batches += 1
                    
                    # Calculate RMSE on valid points
                    mask = batch['temp_mask']
                    if mask.any():
                        valid_preds = predictions[mask]
                        valid_targets = batch['target_temps'][mask]
                        mse = ((valid_preds - valid_targets) ** 2).mean().item()
                        total_mse += mse * mask.sum().item()
                        n_samples += mask.sum().item()
        
        avg_loss = total_loss / n_batches if n_batches > 0 else float('inf')
        rmse = np.sqrt(total_mse / n_samples) if n_samples > 0 else float('inf')
        
        return avg_loss, rmse
    
    def pretrain(self, train_loader, val_loader, epochs=None, lr=None, save_history=False, patience=30):
        """Stage 1: Pretrain on GLM data"""
        print("\n" + "="*50)
        print("Stage 1: GLM Pretraining")
        print("="*50)
        
        epochs = epochs or self.config.training.pretrain_epochs
        lr = lr or self.config.hp.learning_rate
        
        # Setup
        from model import MaskedMSELoss
        criterion = MaskedMSELoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, 
                               weight_decay=self.config.hp.weight_decay)
        
        # Use cosine annealing scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-7
        )

        # Start index for saving history
        start_idx = len(self.history['train_loss'])
        
        best_val_loss = float('inf')
        best_model_state = None
        best_epoch = 0

        # Early stopping counter
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            # Train
            train_loss = self.train_epoch(train_loader, criterion, optimizer,
                                         self.config.hp.grad_clip_norm)
            
            # Validate
            val_loss, val_rmse = self.validate(val_loader, criterion)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            
            # Learning rate scheduling
            scheduler.step()
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping check
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
            
            # Logging
            if epoch % 10 == 0 or epoch == epochs:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val RMSE: {val_rmse:.4f}°C, "
                      f"LR: {current_lr:.2e}")
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
            print(f"Pretraining complete. Best val loss: {best_val_loss:.4f} at epoch {best_epoch}")
        
        # Save pretraining history
        if save_history:
            actual_epochs = len(self.history['train_loss']) - start_idx 
            pretrain_df = pd.DataFrame({
            'epoch': range(1, actual_epochs + 1),
            'train_loss': self.history['train_loss'][start_idx:], 
            'val_loss': self.history['val_loss'][start_idx:],     
            'val_rmse': self.history['val_rmse'][start_idx:]       
        })
            
            output_path = self.config.fixed.output_path / 'pretrain_history.csv'
            pretrain_df.to_csv(output_path, index=False)
            print(f"Pretraining history saved to {output_path}")
            
        return best_val_loss
    
    def finetune(self, train_loader, val_loader, epochs=None, lr=None, save_history=False, patience=50):
        """Stage 2: Fine-tune on observation data"""
        print("\n" + "="*50)
        print("Stage 2: Observation Fine-tuning")
        print("="*50)
        
        epochs = epochs or self.config.training.finetune_epochs
        lr = lr or (self.config.hp.learning_rate * 0.3)
        
        # Setup
        from model import MaskedMSELoss
        criterion = MaskedMSELoss()

        # First evaluate pretrained model on observation data
        initial_val_loss, initial_rmse = self.validate(val_loader, criterion)
        print(f"\nPretrained model baseline on observation data:")
        print(f"  Initial Val Loss: {initial_val_loss:.4f}")
        print(f"  Initial Val RMSE: {initial_rmse:.4f}°C")

        optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                               weight_decay=self.config.hp.weight_decay)
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=30,
            min_lr=1e-7
        )
        
        # Start index for saving history
        start_idx = len(self.history['train_loss'])
        
        best_val_loss = initial_val_loss
        best_model_state = self.model.state_dict().copy()
        best_epoch = 0

        # Early stopping counter
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):

            # Train
            train_loss = self.train_epoch(train_loader, criterion, optimizer,
                                         self.config.hp.grad_clip_norm)
            
            # Validate
            val_loss, val_rmse = self.validate(val_loader, criterion)
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_rmse'].append(val_rmse)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping check
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break
            
            # Logging
            if epoch % 10 == 0 or epoch == epochs:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val RMSE: {val_rmse:.4f}°C,"
                      f"LR: {current_lr:.2e}")
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
            print(f"Fine-tuning complete. Best val loss: {best_val_loss:.4f} at epoch {best_epoch}")
        
        # Save finetuning history
        if save_history:
            actual_epochs = len(self.history['train_loss']) - start_idx
            finetune_df = pd.DataFrame({
                'epoch': range(1, actual_epochs + 1),
                'train_loss': self.history['train_loss'][start_idx:],
                'val_loss': self.history['val_loss'][start_idx:],
                'val_rmse': self.history['val_rmse'][start_idx:]
            })
            
            output_path = self.config.fixed.output_path / 'finetune_history.csv'
            finetune_df.to_csv(output_path, index=False)
            print(f"Fine-tuning history saved to {output_path}")
            
        return best_val_loss
    
    def test(self, test_loader):
        """Test model performance"""
        from model import MaskedMSELoss
        criterion = MaskedMSELoss()
        test_loss, test_rmse = self.validate(test_loader, criterion)
        
        print(f"\nTest Results:")
        print(f"  Test Loss: {test_loss:.4f}")
        print(f"  Test RMSE: {test_rmse:.4f}°C")
        
        return {'loss': test_loss, 'rmse': test_rmse}