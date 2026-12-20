"""Two-stage training: GLM pretraining, then fine-tuning on observations."""

import random

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from lake_model.io_utils import print_banner, write_csv_atomic
from lake_model.models.lake_temperature import MaskedMSELoss


def set_global_seed(seed):
    """Seed Python's random module, NumPy's global RNG and the PyTorch CPU and CUDA generators.

    Also selects deterministic cuDNN algorithms and turns off cuDNN benchmarking for the whole process;
    torch.use_deterministic_algorithms is not set.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move_batch(batch, device):
    """Move the tensors of one batch dictionary to a device."""
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def masked_mse(batches):
    """Return observation-weighted MSE and RMSE over (predictions, targets, mask) batches."""
    total_squared_error = 0.0
    total_valid_points = 0
    for predictions, targets, mask in batches:
        mask = mask.bool()
        squared_error = (predictions[mask] - targets[mask]).square().sum().item()
        if not np.isfinite(squared_error):
            raise FloatingPointError("Non-finite validation error detected")
        total_squared_error += squared_error
        total_valid_points += mask.sum().item()
    if total_valid_points == 0:
        raise RuntimeError("Validation data contain no valid observations")
    mean_squared_error = total_squared_error / total_valid_points
    return mean_squared_error, np.sqrt(mean_squared_error)


class Trainer:
    """Two-stage trainer that restores the best validation state of each stage."""

    def __init__(self, model, device, learning_rate, weight_decay, grad_clip_norm, history_dir=None):
        """history_dir: folder of the per-epoch history files; none are written when omitted."""
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.grad_clip_norm = grad_clip_norm
        self.history_dir = history_dir
        self.criterion = MaskedMSELoss()

    @staticmethod
    def _clone_model_state(model):
        """Return a detached CPU copy of the model state."""
        return {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }

    def train_epoch(self, dataloader, optimizer):
        """Train for one epoch and return the mean loss of the updating batches (inf if there are none)."""
        self.model.train()
        total_loss = 0
        n_batches = 0

        for batch in dataloader:
            batch = move_batch(batch, self.device)
            optimizer.zero_grad()
            loss = self.criterion(self.model(batch), batch['target_temps'], batch['temp_mask'])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss detected")
            if loss.item() == 0:
                continue  # too few valid points for the loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches if n_batches > 0 else float('inf')

    def validate(self, dataloader):
        """Return validation MSE and RMSE over all valid observations."""
        self.model.eval()
        batches = (move_batch(batch, self.device) for batch in dataloader)
        with torch.no_grad():
            return masked_mse(
                (self.model(batch), batch['target_temps'], batch['temp_mask'])
                for batch in batches
            )

    def _run_stage(self, stage, train_loader, val_loader, epochs, optimizer,
                   step_scheduler, patience, initial=None):
        """Train one stage and restore the state with the lowest validation loss.

        The stage stops early after patience consecutive epochs without a lower validation loss.
        initial: the validation (MSE, RMSE) of the starting state, which then counts as epoch 0.
        """
        if initial is None:
            rows, best_model_state = [], None
            best_val_loss = best_val_rmse = float('inf')
        else:
            rows, best_model_state = [(0, np.nan, *initial)], self._clone_model_state(self.model)
            best_val_loss, best_val_rmse = initial
        best_epoch = patience_counter = 0

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss, val_rmse = self.validate(val_loader)
            rows.append((epoch, train_loss, val_loss, val_rmse))
            step_scheduler(val_loss)

            if val_loss < best_val_loss:
                best_val_loss, best_val_rmse, best_epoch = val_loss, val_rmse, epoch
                best_model_state = self._clone_model_state(self.model)
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

            if epoch % 10 == 0 or epoch == epochs:
                print(f"Epoch {epoch}/{epochs} - "
                      f"Train Loss: {train_loss:.4f}, "
                      f"Val Loss: {val_loss:.4f}, "
                      f"Val RMSE: {val_rmse:.4f}°C, "
                      f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        self.model.load_state_dict(best_model_state)
        print(
            f"{stage.capitalize()} complete at epoch {epoch}. Restored epoch "
            f"{best_epoch} with validation RMSE {best_val_rmse:.4f}°C"
        )

        if self.history_dir is not None:
            output_path = self.history_dir / f'{stage}_history.csv'
            history = pd.DataFrame(rows, columns=['epoch', 'train_loss', 'val_loss', 'val_rmse'])
            write_csv_atomic(history, output_path)
            print(f"{stage.capitalize()} history saved to {output_path}")

    def pretrain(self, train_loader, val_loader, epochs, patience=30):
        """Stage 1: pretrain on GLM data with a cosine learning-rate schedule."""
        print_banner("Stage 1: GLM Pretraining")
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
        self._run_stage(
            'pretrain', train_loader, val_loader, epochs, optimizer,
            lambda val_loss: scheduler.step(), patience,
        )

    def finetune(self, train_loader, val_loader, epochs, patience=50):
        """Stage 2: fine-tune on observations at 0.3 times the learning rate.

        The starting state counts as epoch 0, so it is restored if no epoch lowers the validation loss.
        """
        print_banner("Stage 2: Observation Fine-tuning")
        initial = self.validate(val_loader)
        print(f"Initial validation loss: {initial[0]:.4f}, RMSE: {initial[1]:.4f}°C")
        optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate * 0.3,
                                weight_decay=self.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=30, min_lr=1e-7,
        )
        self._run_stage(
            'finetune', train_loader, val_loader, epochs, optimizer,
            scheduler.step, patience, initial,
        )
