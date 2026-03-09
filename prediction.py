"""
Prediction and visualization module for test set evaluation
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import Config
from model import LakeTemperatureModel
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor
from dataset import DatasetBuilder, create_dataloaders


class TestPredictor:
    
    def __init__(self, model_path, config, device='cuda'):
        self.config = config
        self.device = device
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.model_config = checkpoint['model_config']
        
        self.model = LakeTemperatureModel(self.model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
    
    def predict_test_set(self, test_loader):
        """Generate predictions for test set"""
        all_results = []
        
        print("Generating predictions...")
        with torch.no_grad():
            for batch in test_loader:
                batch_device = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()
                }
                
                predictions = self.model(batch_device)
                predictions = predictions.cpu().numpy()
                targets = batch['target_temps'].numpy()
                masks = batch['temp_mask'].numpy()
                
                batch_size = predictions.shape[0]
                for i in range(batch_size):
                    valid_indices = np.where(masks[i])[0]
                    
                    for depth_idx in valid_indices:
                        all_results.append({
                            'site_id': batch['site_id'][i],
                            'date': batch['date'][i],
                            'depth_idx': depth_idx,
                            'pred_temp': predictions[i, depth_idx],
                            'true_temp': targets[i, depth_idx],
                            'depth_value': depth_idx * 0.5
                        })
        
        predictions_df = pd.DataFrame(all_results)
        print(f"Generated {len(predictions_df)} predictions")
        
        return predictions_df
    
    def compute_metrics(self, predictions_df):
        """Compute performance metrics"""
        
        # Overall
        overall_rmse = np.sqrt(np.mean((predictions_df['pred_temp'] - predictions_df['true_temp']) ** 2))
        
        # By depth
        depth_metrics = predictions_df.groupby('depth_idx').apply(
            lambda x: pd.Series({
                'rmse': np.sqrt(np.mean((x['pred_temp'] - x['true_temp']) ** 2)),
                'n_samples': len(x),
                'depth_value': x['depth_value'].iloc[0]
            })
        ).reset_index()
        
        # By lake
        lake_metrics = predictions_df.groupby('site_id').apply(
            lambda x: pd.Series({
                'rmse': np.sqrt(np.mean((x['pred_temp'] - x['true_temp']) ** 2)),
                'n_samples': len(x)
            })
        ).reset_index()
        
        print(f"\nOverall RMSE: {overall_rmse:.3f} C")
        
        return {
            'overall': overall_rmse,
            'by_depth': depth_metrics,
            'by_lake': lake_metrics
        }
    
    def plot_depth_rmse(self, depth_metrics, output_path):
        """Plot RMSE vs depth"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        depth_metrics = depth_metrics.sort_values('depth_value')
        
        ax.plot(depth_metrics['depth_value'], depth_metrics['rmse'], 
               'o-', color='#e74c3c', linewidth=2.5, markersize=8)
        ax.fill_between(depth_metrics['depth_value'], depth_metrics['rmse'], 
                       alpha=0.3, color='#e74c3c')
        
        overall_mean = depth_metrics['rmse'].mean()
        ax.axhline(y=overall_mean, color='gray', linestyle='--', 
                  linewidth=2, label=f'Mean: {overall_mean:.3f} C')
        
        ax.set_xlabel('Depth (m)', fontweight='bold')
        ax.set_ylabel('RMSE (C)', fontweight='bold')
        ax.set_title('RMSE by Depth', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()
    
    def plot_lake_scatter(self, lake_metrics, metadata_df, output_path):
        """
        Scatter plot: X=depth, Y=log(area), size=RMSE
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Merge with metadata
        plot_data = lake_metrics.merge(
            metadata_df[['site_id', 'Depth_avg', 'Lake_area']], 
            on='site_id'
        )
        
        # Log transform area for better visualization
        plot_data['Lake_area_log'] = np.log1p(plot_data['Lake_area'])
        
        # Scatter plot
        scatter = ax.scatter(
            plot_data['Depth_avg'],
            plot_data['Lake_area_log'],
            s=plot_data['rmse'] * 100,
            c=plot_data['rmse'],
            cmap='RdYlGn_r',
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )
        
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('RMSE (C)', fontweight='bold')
        
        ax.set_xlabel('Average Depth (m)', fontweight='bold')
        ax.set_ylabel('Lake Area (log scale)', fontweight='bold')
        ax.set_title('Model Performance vs Lake Characteristics', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Size legend
        rmse_values = [2.0, 2.5, 3.0]
        legend_elements = [
            plt.scatter([], [], s=rmse*100, c='gray', alpha=0.6, 
                       edgecolors='black', linewidth=0.5, label=f'{rmse:.1f} C')
            for rmse in rmse_values
        ]
        ax.legend(handles=legend_elements, title='RMSE (size)', loc='upper right')
        
        # Stats box
        stats_text = f"N={len(plot_data)}\nMean RMSE={plot_data['rmse'].mean():.3f} C"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()


def main():
    
    # Paths
    model_path = '/content/drive/MyDrive/Lake_Temperature_Models/best_model.pth'
    output_dir = Path('/content/drive/MyDrive/Lake_Temperature_Models/test_results/')
    output_dir.mkdir(exist_ok=True, parents=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    print("Loading data...")
    config = Config()
    loader = MultiStateDataLoader(config)
    data = loader.load_all_data()
    
    preprocessor = NLDASProcessor(config, data['metadata'])
    preprocessor.build_site_mapping(data['common_lakes'])
    
    # Create test set
    builder = DatasetBuilder(config, data, preprocessor)
    obs_samples = builder.create_observation_samples()
    obs_splits = builder.split_samples(obs_samples, split_type='three_way')
    obs_loaders = create_dataloaders(config, obs_splits, batch_size=64)
    
    # Predict
    predictor = TestPredictor(model_path, config, device)
    predictions_df = predictor.predict_test_set(obs_loaders['test'])
    
    # Save predictions
    predictions_df.to_csv(output_dir / 'predictions.csv', index=False)
    
    # Metrics
    metrics = predictor.compute_metrics(predictions_df)
    
    # Plots
    predictor.plot_depth_rmse(metrics['by_depth'], output_dir / 'depth_rmse.png')
    predictor.plot_lake_scatter(metrics['by_lake'], data['metadata'], 
                                output_dir / 'lake_scatter.png')
    
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()