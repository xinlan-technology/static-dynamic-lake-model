"""
Lake Temperature Simulation for Gap-Filling
Generate complete spatiotemporal predictions for all lakes across all dates
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
from datetime import datetime

from config import Config
from model import LakeTemperatureModel
from ensemble import DepthWiseEnsemble
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor


class LakeTemperatureSimulator:
    """Generate gap-filled lake temperature predictions for all lakes and dates"""
    
    def __init__(self, config, device='cuda'):
        """
        Initialize simulator
        
        Args:
            config: Configuration object
            device: Device for inference
        """
        self.config = config
        self.device = device
        self.encoder_types = ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']
        
        # Model components
        self.base_models = {}
        self.ensemble_model = None
        self.norm_stats = None
        
        # Data components
        self.data = None
        self.preprocessor = None
        self.depth_grid = None
        
        # HydroLakes features order
        self.hydrolakes_features = [
            'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
            'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
            'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
        ]
        
        # Log transform indices for static features
        self.log_indices = [1, 2, 4, 6, 7, 10]
    
    def load_models(self):
        """Load all base models and ensemble model"""
        print("\n" + "="*60)
        print("Loading Models")
        print("="*60)
        
        # Load base models
        for encoder_type in self.encoder_types:
            model_path = self.config.fixed.output_path / f'model_{encoder_type}.pth'
            
            if not model_path.exists():
                print(f"  Warning: {encoder_type.upper()} model not found")
                continue
            
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            model = LakeTemperatureModel(checkpoint['model_config'], encoder_type=encoder_type)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            self.base_models[encoder_type] = model
            
            # Get normalization stats from first model
            if self.norm_stats is None and 'normalization_stats' in checkpoint:
                self.norm_stats = checkpoint['normalization_stats']
            
            print(f"  {encoder_type.upper()}: loaded (RMSE: {checkpoint['test_results']['rmse']:.4f}C)")
        
        if len(self.base_models) == 0:
            raise RuntimeError("No base models found!")
        
        # Load ensemble model
        ensemble_path = self.config.fixed.output_path / 'ensemble_results' / 'ensemble_model.pth'
        if ensemble_path.exists():
            ensemble_checkpoint = torch.load(ensemble_path, map_location=self.device, weights_only=False)
            
            self.ensemble_model = DepthWiseEnsemble(
                num_models=ensemble_checkpoint['num_models'],
                num_depths=ensemble_checkpoint['num_depths']
            )
            self.ensemble_model.load_state_dict(ensemble_checkpoint['model_state_dict'])
            self.ensemble_model.to(self.device)
            self.ensemble_model.eval()
            
            print(f"  Ensemble: loaded (RMSE: {ensemble_checkpoint['test_results']['rmse']:.4f}C)")
        else:
            print(f"  Warning: Ensemble model not found, using simple average")
        
        print(f"\n  Loaded {len(self.base_models)}/4 base models")
    
    def load_data(self):
        """Load all required data"""
        print("\n" + "="*60)
        print("Loading Data")
        print("="*60)
        
        loader = MultiStateDataLoader(self.config)
        self.data = loader.load_all_data()
        self.depth_grid = self.data.get('depth_grid')
        
        # Setup preprocessor
        self.preprocessor = NLDASProcessor(self.config, self.data['metadata'])
        self.preprocessor.build_site_mapping(self.data['common_lakes'])
        
        print(f"  Common lakes: {len(self.data['common_lakes'])}")
        print(f"  Years: 2017-2021")
        print(f"  Months: May-October")
    
    def _preprocess_static_features(self, features: np.ndarray) -> np.ndarray:
        """Apply log transformation to skewed features"""
        features = features.copy()
        for idx in self.log_indices:
            if features[idx] > 0:
                features[idx] = np.log1p(features[idx])
        return features
    
    def _normalize_features(self, static: np.ndarray, met: np.ndarray, 
                           embed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize features using stored statistics"""
        if self.norm_stats is None:
            return static, met, embed
        
        static_norm = (static - self.norm_stats['static_mean']) / self.norm_stats['static_std']
        met_norm = (met - self.norm_stats['met_mean']) / self.norm_stats['met_std']
        embed_norm = (embed - self.norm_stats['embedding_mean']) / self.norm_stats['embedding_std']
        
        return static_norm.astype(np.float32), met_norm.astype(np.float32), embed_norm.astype(np.float32)
    
    def generate_all_dates(self) -> List[pd.Timestamp]:
        """Generate all dates for simulation (May-October, 2017-2021)"""
        all_dates = []
        
        for year in range(2017, 2022):
            for month in self.config.fixed.ice_free_months:
                # Get all days in this month
                start_date = pd.Timestamp(year=year, month=month, day=1)
                if month == 12:
                    end_date = pd.Timestamp(year=year+1, month=1, day=1) - pd.Timedelta(days=1)
                else:
                    end_date = pd.Timestamp(year=year, month=month+1, day=1) - pd.Timedelta(days=1)
                
                month_dates = pd.date_range(start=start_date, end=end_date, freq='D')
                all_dates.extend(month_dates.tolist())
        
        return all_dates
    
    def create_sample(self, site_id: str, date: pd.Timestamp) -> Dict:
        """
        Create a single sample for prediction
        
        Args:
            site_id: Lake site ID
            date: Target date
            
        Returns:
            Sample dictionary or None if data unavailable
        """
        # Get meteorological features
        met_features = self.preprocessor.get_features_for_date(site_id, date)
        if met_features is None:
            return None
        
        # Get static features
        metadata_row = self.data['metadata'][
            self.data['metadata']['site_id'] == site_id
        ]
        if len(metadata_row) == 0:
            return None
        
        metadata_row = metadata_row.iloc[0]
        static_features = metadata_row[self.hydrolakes_features].values.astype(np.float32)
        static_features = self._preprocess_static_features(static_features)
        
        # Get embedding for the year
        year = date.year
        if year not in self.data['embeddings']:
            return None
        if site_id not in self.data['embeddings'][year]:
            return None
        embedding = self.data['embeddings'][year][site_id]
        
        # Normalize features
        static_norm, met_norm, embed_norm = self._normalize_features(
            static_features, met_features, embedding
        )
        
        return {
            'site_id': site_id,
            'date': date,
            'static_features': static_norm,
            'met_features': met_norm,
            'embedding': embed_norm
        }
    
    def predict_batch(self, samples: List[Dict]) -> np.ndarray:
        """
        Generate predictions for a batch of samples
        
        Args:
            samples: List of sample dictionaries
            
        Returns:
            Predictions array of shape [batch_size, 11]
        """
        if len(samples) == 0:
            return np.array([])
        
        # Stack features
        static = torch.FloatTensor(np.stack([s['static_features'] for s in samples])).to(self.device)
        met = torch.FloatTensor(np.stack([s['met_features'] for s in samples])).to(self.device)
        embed = torch.FloatTensor(np.stack([s['embedding'] for s in samples])).to(self.device)
        
        batch = {
            'static_features': static,
            'met_features': met,
            'embedding': embed
        }
        
        with torch.no_grad():
            if self.ensemble_model is not None:
                # Collect predictions from all base models
                model_preds = []
                for encoder_type in self.encoder_types:
                    if encoder_type in self.base_models:
                        pred = self.base_models[encoder_type](batch)
                        model_preds.append(pred)
                
                # Stack and reshape for ensemble
                stacked = torch.stack(model_preds, dim=1)  # [batch, num_models, 47]
                batch_size, num_models, num_depths = stacked.shape
                ensemble_input = stacked.reshape(batch_size, num_models * num_depths)
                
                # Apply ensemble weights
                predictions = self.ensemble_model(ensemble_input)
            else:
                # Simple average if no ensemble model
                model_preds = []
                for encoder_type in self.encoder_types:
                    if encoder_type in self.base_models:
                        pred = self.base_models[encoder_type](batch)
                        model_preds.append(pred)
                predictions = torch.stack(model_preds, dim=0).mean(dim=0)
        
        return predictions.cpu().numpy()
    
    def run_simulation(self, batch_size: int = 256) -> pd.DataFrame:
        """
        Run full simulation for all lakes and dates
        
        Args:
            batch_size: Batch size for prediction
            
        Returns:
            DataFrame with all predictions
        """
        print("\n" + "="*60)
        print("Running Simulation")
        print("="*60)
        
        # Generate all dates
        all_dates = self.generate_all_dates()
        lakes = self.data['common_lakes']
        
        total_combinations = len(lakes) * len(all_dates)
        print(f"  Lakes: {len(lakes)}")
        print(f"  Dates: {len(all_dates)}")
        print(f"  Total combinations: {total_combinations:,}")
        
        # Collect all results
        results = []
        failed_count = 0
        
        # Process by lake to optimize NLDAS cache usage
        for lake_idx, site_id in enumerate(tqdm(lakes, desc="Processing lakes")):
            lake_samples = []
            lake_dates = []
            
            # Create samples for all dates for this lake
            for date in all_dates:
                sample = self.create_sample(site_id, date)
                if sample is not None:
                    lake_samples.append(sample)
                    lake_dates.append(date)
                else:
                    failed_count += 1
            
            # Predict in batches
            for i in range(0, len(lake_samples), batch_size):
                batch_samples = lake_samples[i:i+batch_size]
                batch_dates = lake_dates[i:i+batch_size]
                
                predictions = self.predict_batch(batch_samples)
                
                # Store results
                for j, (date, pred) in enumerate(zip(batch_dates, predictions)):
                    # Get max depth for this lake
                    if site_id in self.data['lake_depth_info']:
                        max_depth = self.data['lake_depth_info'][site_id]['max_depth']
                    else:
                        max_depth = 70  # default
                    
                    result = {
                        'site_id': site_id,
                        'date': date,
                        'max_depth': max_depth,
                    }
                    # Add predictions only up to lake's max depth
                    for d in range(len(self.depth_grid)):
                        depth_value = self.depth_grid[d]
                        if depth_value <= max_depth:
                            result[f'temp_{depth_value:.2f}m'] = pred[d]
                        else:
                            result[f'temp_{depth_value:.2f}m'] = np.nan
                    
                    results.append(result)
        
        # Create DataFrame
        results_df = pd.DataFrame(results)
        
        print(f"\n  Generated {len(results_df):,} predictions")
        print(f"  Failed samples: {failed_count:,}")
        
        return results_df
    
    def save_results(self, results_df: pd.DataFrame, output_path: Path = None):
        """Save simulation results to CSV"""
        if output_path is None:
            output_path = self.config.fixed.output_path / 'simulation_results.csv'
        
        output_path.parent.mkdir(exist_ok=True, parents=True)
        results_df.to_csv(output_path, index=False)
        
        print(f"\n  Results saved to: {output_path}")
        print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    def compute_aggregations(self, results_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Compute temporal and spatial aggregations
        
        Returns:
            Dictionary containing:
            - 'daily_mean': Daily mean across all lakes
            - 'monthly_spatial': Monthly mean for each lake
        """
        print("\n" + "="*60)
        print("Computing Aggregations")
        print("="*60)
        
        # Add year/month columns
        results_df = results_df.copy()
        results_df['date'] = pd.to_datetime(results_df['date'])
        results_df['year'] = results_df['date'].dt.year
        results_df['month'] = results_df['date'].dt.month
        
        # Temperature columns
        temp_cols = [f'temp_{d:.2f}m' for d in self.depth_grid]
        
        # Daily mean across all lakes (for temporal plot)
        daily_mean = results_df.groupby('date')[temp_cols].mean().reset_index()
        daily_mean['year'] = daily_mean['date'].dt.year
        daily_mean['month'] = daily_mean['date'].dt.month
        daily_mean['day'] = daily_mean['date'].dt.day
        
        print(f"  Daily mean: {len(daily_mean)} records")
        
        # Monthly mean for each lake (for spatial plot)
        monthly_spatial = results_df.groupby(['site_id', 'year', 'month'])[temp_cols].mean().reset_index()
        
        print(f"  Monthly spatial: {len(monthly_spatial)} records")
        
        return {
            'daily_mean': daily_mean,
            'monthly_spatial': monthly_spatial
        }
    
    def run(self, output_dir: Path = None) -> Dict:
        """
        Run complete simulation pipeline
        
        Args:
            output_dir: Output directory for results
            
        Returns:
            Dictionary with results and aggregations
        """
        if output_dir is None:
            output_dir = self.config.fixed.output_path / 'simulation'
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Load models and data
        self.load_models()
        self.load_data()
        
        # Run simulation
        results_df = self.run_simulation()
        
        # Save full results
        self.save_results(results_df, output_dir / 'simulation_results.csv')
        
        # Compute aggregations
        aggregations = self.compute_aggregations(results_df)
        
        # Save aggregations
        aggregations['daily_mean'].to_csv(output_dir / 'daily_mean.csv', index=False)
        aggregations['monthly_spatial'].to_csv(output_dir / 'monthly_spatial.csv', index=False)
        
        print(f"\n  Aggregations saved to: {output_dir}")
        
        # Also save metadata for plotting
        metadata_cols = ['site_id', 'Pour_long', 'Pour_lat', 'Depth_avg', 'Lake_area']
        metadata_subset = self.data['metadata'][
            self.data['metadata']['site_id'].isin(self.data['common_lakes'])
        ][metadata_cols]
        metadata_subset.to_csv(output_dir / 'lake_metadata.csv', index=False)

        # Save depth grid for plotting
        if self.depth_grid is not None:
            np.save(output_dir / 'depth_grid.npy', self.depth_grid)
        
        print("\n" + "="*60)
        print("Simulation Complete")
        print("="*60)
        
        return {
            'results': results_df,
            'daily_mean': aggregations['daily_mean'],
            'monthly_spatial': aggregations['monthly_spatial']
        }


def main():
    """Run lake temperature simulation"""
    
    # Setup
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Run simulation
    simulator = LakeTemperatureSimulator(config, device)
    results = simulator.run()
    
    # Print summary
    print(f"\nSummary:")
    print(f"  Total predictions: {len(results['results']):,}")
    print(f"  Daily aggregations: {len(results['daily_mean'])}")
    print(f"  Monthly spatial records: {len(results['monthly_spatial'])}")


if __name__ == "__main__":
    main()