"""
Generate publication figures for model performance analysis
  - Sample distribution by depth (train/val/test) - Line plot
  - Ensemble weights by depth (4 models) - Line plot
  - RMSE by depth for all models - Line plot
  - Lake characteristics vs RMSE (6 scatter plots)
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from config import Config
from model import LakeTemperatureModel
from ensemble import DepthWiseEnsemble
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor
from dataset import DatasetBuilder, create_dataloaders

# Set font to bold globally
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.size'] = 10

# Constants
ENCODER_TYPES = ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']
MODEL_NAMES = ['LSTM', 'Transformer', 'CNN-LSTM', 'Attn-LSTM']

# Representative depths to display (in meters)
# 47 layers, max depth 70m
REPRESENTATIVE_DEPTHS = [0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70]


def get_representative_depth_indices(depth_grid, target_depths=REPRESENTATIVE_DEPTHS):
    """
    Find indices in depth_grid closest to target representative depths
    
    Args:
        depth_grid: Array of actual depth values
        target_depths: List of target depths to find
        
    Returns:
        indices: list of indices into depth_grid
        actual_depths: list of actual depth values at those indices
    """
    indices = []
    actual_depths = []
    
    for target in target_depths:
        # Find closest index
        idx = np.argmin(np.abs(depth_grid - target))
        
        # Only add if not duplicate and within grid range
        if idx not in indices and depth_grid[idx] <= depth_grid.max():
            indices.append(idx)
            actual_depths.append(depth_grid[idx])
    
    return indices, actual_depths


class FigureGenerator:
    """Generate publication-quality figures"""
    
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        self.base_models = {}
        self.ensemble_model = None
        self.test_loader = None
        self.metadata = None
        self.depth_grid = None
        self.obs_splits = None  # Store splits for sample counting
        
    def load_data(self):
        """Load data and create test loader"""
        print("="*60)
        print("Loading Data")
        print("="*60)
        
        loader = MultiStateDataLoader(self.config)
        data = loader.load_all_data()
        
        self.metadata = data['metadata']
        self.depth_grid = data['depth_grid']
        
        preprocessor = NLDASProcessor(self.config, data['metadata'])
        preprocessor.build_site_mapping(data['common_lakes'])
        
        builder = DatasetBuilder(self.config, data, preprocessor)
        obs_samples = builder.create_observation_samples()
        self.obs_splits = builder.split_samples(obs_samples, split_type='three_way')
        obs_loaders = create_dataloaders(self.config, self.obs_splits, batch_size=64)
        
        self.test_loader = obs_loaders['test']
        print(f"Test set size: {len(self.obs_splits['test'])} samples")
        print(f"Depth grid: {len(self.depth_grid)} layers, range {self.depth_grid[0]:.2f}m - {self.depth_grid[-1]:.2f}m")
        
    def load_models(self):
        """Load all trained models"""
        print("\n" + "="*60)
        print("Loading Models")
        print("="*60)
        
        # Load base models
        for encoder_type in ENCODER_TYPES:
            model_path = self.config.fixed.output_path / f'model_{encoder_type}.pth'
            if not model_path.exists():
                print(f"  {encoder_type.upper()}: not found, skipping")
                continue
            
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            model = LakeTemperatureModel(checkpoint['model_config'], encoder_type=encoder_type)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            self.base_models[encoder_type] = model
            print(f"  {encoder_type.upper()}: loaded ✓")
        
        # Load ensemble model
        ensemble_path = self.config.fixed.output_path / 'ensemble_results' / 'ensemble_model.pth'
        if ensemble_path.exists():
            checkpoint = torch.load(ensemble_path, map_location=self.device, weights_only=False)
            self.ensemble_model = DepthWiseEnsemble(
                num_models=checkpoint['num_models'],
                num_depths=checkpoint['num_depths']
            )
            self.ensemble_model.load_state_dict(checkpoint['model_state_dict'])
            self.ensemble_model.to(self.device)
            self.ensemble_model.eval()
            self.learned_weights = checkpoint['learned_weights']
            
            # Use depth_grid from ensemble model if available
            if 'depth_grid' in checkpoint:
                self.depth_grid = checkpoint['depth_grid']
            
            print(f"  Ensemble: loaded ✓")
        else:
            print(f"  Ensemble: not found")
    
    def count_samples_by_depth(self):
        """Count samples at each depth for train/val/test sets"""
        print("\n" + "="*60)
        print("Counting Samples by Depth")
        print("="*60)
        
        num_depths = len(self.depth_grid)
        
        counts = {
            'train': np.zeros(num_depths),
            'val': np.zeros(num_depths),
            'test': np.zeros(num_depths)
        }
        
        for split_name, samples in self.obs_splits.items():
            if samples is None:
                continue
            for sample in samples:
                mask = sample['temp_mask']
                for d in range(min(len(mask), num_depths)):
                    if mask[d]:
                        counts[split_name][d] += 1
        
        self.sample_counts = counts
        
        # Print summary
        total_train = int(counts['train'].sum())
        total_val = int(counts['val'].sum())
        total_test = int(counts['test'].sum())
        print(f"  Train samples: {total_train:,}")
        print(f"  Val samples: {total_val:,}")
        print(f"  Test samples: {total_test:,}")
    
    def compute_predictions(self):
        """Compute predictions from all models on test set"""
        print("\n" + "="*60)
        print("Computing Predictions")
        print("="*60)
        
        all_results = []
        num_depths = len(self.depth_grid)
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Processing batches"):
                batch_device = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()
                }
                
                targets = batch['target_temps'].numpy()
                masks = batch['temp_mask'].numpy()
                batch_size = targets.shape[0]
                
                # Get predictions from each base model
                base_preds = {}
                model_preds_list = []
                for encoder_type in ENCODER_TYPES:
                    if encoder_type in self.base_models:
                        pred = self.base_models[encoder_type](batch_device).cpu().numpy()
                        base_preds[encoder_type] = pred
                        model_preds_list.append(torch.FloatTensor(pred))
                
                # Get ensemble predictions
                if self.ensemble_model is not None and len(model_preds_list) == 4:
                    stacked = torch.stack(model_preds_list, dim=1)  # [batch, 4, num_depths]
                    ensemble_input = stacked.reshape(batch_size, -1).to(self.device)
                    ensemble_pred = self.ensemble_model(ensemble_input).cpu().numpy()
                else:
                    ensemble_pred = None
                
                # Collect results
                for i in range(batch_size):
                    valid_indices = np.where(masks[i])[0]
                    
                    for depth_idx in valid_indices:
                        if depth_idx >= num_depths:
                            continue
                            
                        result = {
                            'site_id': batch['site_id'][i],
                            'date': batch['date'][i],
                            'depth_idx': depth_idx,
                            'depth_value': self.depth_grid[depth_idx],
                            'true_temp': targets[i, depth_idx],
                        }
                        
                        # Add base model predictions
                        for encoder_type in ENCODER_TYPES:
                            if encoder_type in base_preds:
                                result[f'pred_{encoder_type}'] = base_preds[encoder_type][i, depth_idx]
                        
                        # Add ensemble prediction
                        if ensemble_pred is not None:
                            result['pred_ensemble'] = ensemble_pred[i, depth_idx]
                        
                        all_results.append(result)
        
        self.predictions_df = pd.DataFrame(all_results)
        print(f"Generated {len(self.predictions_df)} predictions")
        
    def compute_metrics(self):
        """Compute RMSE metrics by depth and by lake"""
        print("\n" + "="*60)
        print("Computing Metrics")
        print("="*60)
        
        # RMSE by depth for each model
        self.rmse_by_depth = {}
        num_depths = len(self.depth_grid)
        
        for encoder_type in ENCODER_TYPES:
            col = f'pred_{encoder_type}'
            if col in self.predictions_df.columns:
                # Initialize array for all depths
                depth_rmse = np.full(num_depths, np.nan)
                
                for depth_idx in range(num_depths):
                    depth_data = self.predictions_df[self.predictions_df['depth_idx'] == depth_idx]
                    if len(depth_data) > 0:
                        rmse = np.sqrt(np.mean((depth_data[col] - depth_data['true_temp']) ** 2))
                        depth_rmse[depth_idx] = rmse
                
                self.rmse_by_depth[encoder_type] = depth_rmse
                overall_rmse = np.sqrt(np.mean((self.predictions_df[col] - self.predictions_df['true_temp']) ** 2))
                print(f"  {encoder_type.upper()} overall RMSE: {overall_rmse:.4f}°C")
        
        if 'pred_ensemble' in self.predictions_df.columns:
            depth_rmse = np.full(num_depths, np.nan)
            
            for depth_idx in range(num_depths):
                depth_data = self.predictions_df[self.predictions_df['depth_idx'] == depth_idx]
                if len(depth_data) > 0:
                    rmse = np.sqrt(np.mean((depth_data['pred_ensemble'] - depth_data['true_temp']) ** 2))
                    depth_rmse[depth_idx] = rmse
            
            self.rmse_by_depth['ensemble'] = depth_rmse
            overall_rmse = np.sqrt(np.mean((self.predictions_df['pred_ensemble'] - self.predictions_df['true_temp']) ** 2))
            print(f"  Ensemble overall RMSE: {overall_rmse:.4f}°C")
        
        # Compute RMSE by lake (for scatter plots)
        self.compute_lake_rmse()
    
    def compute_lake_rmse(self):
        """Compute RMSE for each lake and merge with metadata"""
        print("\n" + "="*60)
        print("Computing Lake-wise RMSE")
        print("="*60)
        
        if 'pred_ensemble' not in self.predictions_df.columns:
            print("  Ensemble predictions not available, skipping lake RMSE")
            self.lake_rmse = None
            return
        
        # Calculate RMSE per lake
        lake_rmse = self.predictions_df.groupby('site_id').apply(
            lambda x: pd.Series({
                'rmse': np.sqrt(np.mean((x['pred_ensemble'] - x['true_temp']) ** 2)),
                'n_samples': len(x)
            })
        ).reset_index()
        
        # Merge with metadata
        # Try different possible column names for latitude
        lat_col = None
        for col in ['Pour_lat', 'Latitude', 'latitude', 'lat', 'centr_lat']:
            if col in self.metadata.columns:
                lat_col = col
                break
        
        # Select columns to merge
        merge_cols = ['site_id']
        optional_cols = ['Depth_avg', 'Lake_area', 'Elevation', 'Vol_total', 'Wshd_area', 'Res_time']
        if lat_col:
            optional_cols.append(lat_col)
        
        available_cols = [c for c in optional_cols if c in self.metadata.columns]
        merge_cols.extend(available_cols)
        
        self.lake_rmse = lake_rmse.merge(
            self.metadata[merge_cols],
            on='site_id',
            how='left'
        )
        
        # Rename latitude column to Pour_lat if needed for consistency
        if lat_col and lat_col != 'Pour_lat':
            self.lake_rmse = self.lake_rmse.rename(columns={lat_col: 'Pour_lat'})
        
        print(f"  Lakes with RMSE: {len(self.lake_rmse)}")
        print(f"  Mean RMSE: {self.lake_rmse['rmse'].mean():.2f}°C")
        print(f"  Available columns: {available_cols}")
    
    def plot_sample_distribution(self, output_path):
        """Plot sample counts by depth for train/val/test as line plot"""
        fig, ax = plt.subplots(figsize=(4, 5.5))
        
        # Get representative depths
        rep_indices, rep_depths = get_representative_depth_indices(self.depth_grid)
        
        # Extract counts for representative depths
        train_counts = [self.sample_counts['train'][i] for i in rep_indices]
        val_counts = [self.sample_counts['val'][i] for i in rep_indices]
        test_counts = [self.sample_counts['test'][i] for i in rep_indices]
        
        # Create depth labels
        depth_labels = [f'{d:.1f}m' for d in rep_depths]
        
        y_positions = np.arange(len(rep_indices))
        
        # Plot line chart (same style as depth_rmse)
        ax.plot(train_counts, y_positions, marker='o', label='Train', 
                color='#3498db', linewidth=1.5, markersize=6)
        ax.plot(val_counts, y_positions, marker='s', label='Val', 
                color='#2ecc71', linewidth=1.5, markersize=6)
        ax.plot(test_counts, y_positions, marker='^', label='Test', 
                color='#e74c3c', linewidth=1.5, markersize=6)
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels(depth_labels, fontweight='bold')
        ax.invert_yaxis()  # 0m at top
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_xlabel('Sample Count', fontweight='bold')
        ax.set_ylabel('Depth', fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Bold tick labels
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")
    
    def plot_ensemble_weights(self, output_path):
        """Plot ensemble weights by depth for 4 models as line plot"""
        fig, ax = plt.subplots(figsize=(4, 5.5))
        
        # Get representative depths
        rep_indices, rep_depths = get_representative_depth_indices(self.depth_grid)
        
        # Extract weights for representative depths only
        weights = self.learned_weights[rep_indices, :]  # [n_rep_depths, 4]
        
        # Create depth labels
        depth_labels = [f'{d:.1f}m' for d in rep_depths]
        
        y_positions = np.arange(len(rep_indices))
        
        # Colors and markers matching depth_rmse style
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
        markers = ['o', 's', '^', 'd']
        
        # Plot line for each model
        for i, model_name in enumerate(MODEL_NAMES):
            model_weights = weights[:, i]
            ax.plot(model_weights, y_positions, marker=markers[i], label=model_name,
                   color=colors[i], linewidth=1.5, markersize=6)
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels(depth_labels, fontweight='bold')
        ax.invert_yaxis()  # 0m at top
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_xlabel('Weight', fontweight='bold')
        ax.set_ylabel('Depth', fontweight='bold')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Bold tick labels
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")
    
    def plot_depth_rmse(self, output_path):
        """Plot RMSE by depth for all models at representative depths"""
        fig, ax = plt.subplots(figsize=(4, 5.5))
        
        colors = {
            'lstm': '#e74c3c',
            'transformer': '#3498db', 
            'cnn_lstm': '#2ecc71',
            'attention_lstm': '#9b59b6',
            'ensemble': '#1a1a1a'
        }
        markers = {
            'lstm': 'o',
            'transformer': 's',
            'cnn_lstm': '^',
            'attention_lstm': 'd',
            'ensemble': '*'
        }
        names = {
            'lstm': 'LSTM',
            'transformer': 'Transformer',
            'cnn_lstm': 'CNN-LSTM',
            'attention_lstm': 'Attn-LSTM',
            'ensemble': 'Ensemble'
        }
        
        # Get representative depths
        rep_indices, rep_depths = get_representative_depth_indices(self.depth_grid)
        depth_labels = [f'{d:.1f}m' for d in rep_depths]
        
        y_positions = np.arange(len(rep_indices))
        
        for model_key in ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm', 'ensemble']:
            if model_key in self.rmse_by_depth:
                # Extract RMSE for representative depths
                rmse_full = self.rmse_by_depth[model_key]
                rmse = [rmse_full[i] if i < len(rmse_full) and not np.isnan(rmse_full[i]) else None 
                        for i in rep_indices]
                
                # Filter out None values for plotting
                valid_y = [y for y, r in zip(y_positions, rmse) if r is not None]
                valid_rmse = [r for r in rmse if r is not None]
                
                linewidth = 3 if model_key == 'ensemble' else 1.5
                markersize = 12 if model_key == 'ensemble' else 6
                
                if valid_rmse:
                    ax.plot(valid_rmse, valid_y, marker=markers[model_key], label=names[model_key],
                           color=colors[model_key], linewidth=linewidth, markersize=markersize)
        
        ax.set_yticks(y_positions)
        ax.set_yticklabels(depth_labels, fontweight='bold')
        ax.invert_yaxis()  # 0m at top
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_xlabel('RMSE (°C)', fontweight='bold')
        ax.set_ylabel('Depth', fontweight='bold')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Bold tick labels
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")
    
    def plot_lake_scatter(self, x_col, x_label, color, output_path, x_log=False, y_range=(0, 5)):
        """
        Plot scatter: X = lake characteristic, Y = RMSE
        
        Args:
            x_col: Column name in lake_rmse dataframe
            x_label: X-axis label
            color: Point color
            output_path: Save path
            x_log: Whether to use log scale for X axis
            y_range: Y-axis range (min, max) for RMSE
        """
        if self.lake_rmse is None:
            print(f"  Skipping {x_col}: lake_rmse not available")
            return
        
        if x_col not in self.lake_rmse.columns:
            print(f"  Skipping {x_col}: column not found in metadata")
            return
        
        fig, ax = plt.subplots(figsize=(3.5, 3))
        
        # Get data
        x_data = self.lake_rmse[x_col].values
        y_data = self.lake_rmse['rmse'].values
        
        # Remove NaN values
        valid_mask = ~(np.isnan(x_data) | np.isnan(y_data))
        x_data = x_data[valid_mask]
        y_data = y_data[valid_mask]
        
        if len(x_data) == 0:
            print(f"  Skipping {x_col}: no valid data")
            plt.close()
            return
        
        # Apply log transform if needed
        if x_log:
            # Filter out zero or negative values for log
            pos_mask = x_data > 0
            x_data = x_data[pos_mask]
            y_data = y_data[pos_mask]
            x_plot = np.log10(x_data)
            x_label_full = f'{x_label} (log)'
        else:
            x_plot = x_data
            x_label_full = x_label
        
        # Scatter plot
        ax.scatter(x_plot, y_data, c=color, alpha=0.6, edgecolors='black', 
                   linewidth=0.5, s=50)
        
        # Set axis labels
        ax.set_xlabel(x_label_full, fontweight='bold')
        ax.set_ylabel('RMSE (°C)', fontweight='bold')
        
        # Set Y-axis range (unified across all plots)
        ax.set_ylim(y_range)
        
        # Grid
        ax.grid(True, alpha=0.3)
        
        # Bold tick labels
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")
    
    def generate_all_figures(self, output_dir):
        """Generate all performance figures"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        print("\n" + "="*60)
        print("Generating Performance Figures")
        print("="*60)
        
        # Sample distribution by depth (line plot)
        self.plot_sample_distribution(output_dir / 'sample_distribution.png')
        
        # Ensemble weights by depth (line plot)
        self.plot_ensemble_weights(output_dir / 'ensemble_weights.png')
        
        # RMSE by depth (line plot)
        self.plot_depth_rmse(output_dir / 'depth_rmse.png')
        
        # Lake characteristics scatter plots (6 plots)
        print("\n" + "="*60)
        print("Generating Lake Scatter Plots")
        print("="*60)
        
        # Determine Y-axis range based on data
        if self.lake_rmse is not None:
            y_max = min(self.lake_rmse['rmse'].max() + 0.5, 5.0)
            y_range = (0, y_max)
        else:
            y_range = (0, 5)
        
        # 6 scatter plots with different colors
        # (column_name, axis_label, color, use_log, output_filename)
        scatter_configs = [
            ('Pour_lat', 'Latitude (°)', '#3498db', False, 'scatter_latitude.png'),      # blue
            ('Depth_avg', 'Average Depth (m)', '#2ecc71', False, 'scatter_depth_avg.png'), # green
            ('Lake_area', 'Lake Area (km²)', '#e67e22', True, 'scatter_lake_area.png'),    # orange, log
            ('Elevation', 'Elevation (m)', '#9b59b6', False, 'scatter_elevation.png'),     # purple
            ('Vol_total', 'Volume (km³)', '#e74c3c', True, 'scatter_vol_total.png'),       # red, log
            ('Res_time', 'Residence Time (days)', '#1abc9c', True, 'scatter_res_time.png'), # cyan, log
        ]
        
        for col, label, color, use_log, filename in scatter_configs:
            self.plot_lake_scatter(col, label, color, output_dir / filename, 
                                   x_log=use_log, y_range=y_range)
        
        print(f"\n✓ All figures saved to: {output_dir}")
    
    def run(self, output_dir):
        """Run complete pipeline"""
        self.load_data()
        self.load_models()
        self.count_samples_by_depth()
        self.compute_predictions()
        self.compute_metrics()
        self.generate_all_figures(output_dir)


def main():
    """Main function"""
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    generator = FigureGenerator(config, device)
    
    output_dir = config.fixed.output_path / 'performance_figures'
    generator.run(output_dir)


if __name__ == "__main__":
    main()