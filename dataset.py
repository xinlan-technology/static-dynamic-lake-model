"""
PyTorch dataset for multi-state lake temperature prediction
Combines GLM, observations, embeddings, and NLDAS data
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import random


class LakeTemperatureDataset(Dataset):
    """Dataset for lake temperature prediction"""
    
    def __init__(self, samples: List[Dict], normalize: bool = True, 
                 stats: Dict = None, mode: str = 'train'):
        """
        Args:
            samples: List of processed samples
            normalize: Whether to normalize features
            stats: Normalization statistics (mean, std)
            mode: 'train', 'val', or 'test'
        """
        self.samples = samples
        self.normalize = normalize
        self.mode = mode
        
        # Normalization statistics
        if stats:
            self.stats = stats
        elif normalize and mode == 'train':
            self.stats = self._compute_stats()
        else:
            self.stats = None
    
    def _compute_stats(self) -> Dict:
        """Compute normalization statistics from training data"""
        # Collect all features
        met_features = []
        static_features = []
        embeddings = []
        
        for sample in self.samples:
            met_features.append(sample['met_features'])
            static_features.append(sample['static_features'])
            embeddings.append(sample['embedding'])
        
        # Stack and ensure float32 type from the start
        met_features = np.vstack(met_features).astype(np.float32)
        static_features = np.vstack(static_features).astype(np.float32)
        embeddings = np.vstack(embeddings).astype(np.float32)
        
        # Safe standard deviation calculation
        def safe_std(arr, axis=0):
            """Compute standard deviation without using np.std"""
            mean_val = np.mean(arr, axis=axis, dtype=np.float32)
            # Manual variance calculation
            diff_sq = (arr - mean_val) ** 2
            var_val = np.mean(diff_sq, axis=axis, dtype=np.float32)
            # Manual square root to avoid np.std issues
            std_val = np.sqrt(var_val.astype(np.float32))
            return std_val.astype(np.float32)
        
        # Compute statistics with explicit dtype control
        stats = {
            'met_mean': np.mean(met_features, axis=0, dtype=np.float32).astype(np.float32),
            'met_std': (safe_std(met_features, axis=0) + 1e-6).astype(np.float32),
            'static_mean': np.mean(static_features, axis=0, dtype=np.float32).astype(np.float32),
            'static_std': (safe_std(static_features, axis=0) + 1e-6).astype(np.float32),
            'embedding_mean': np.mean(embeddings, axis=0, dtype=np.float32).astype(np.float32),
            'embedding_std': (safe_std(embeddings, axis=0) + 1e-6).astype(np.float32)
        }
        
        return stats
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Extract features
        met_features = sample['met_features'].astype(np.float32)  # [30, 7]
        static_features = sample['static_features'].astype(np.float32)  # [13]
        embedding = sample['embedding'].astype(np.float32)  # [64]
        
        # Target temperatures and mask
        target_temps = sample['target_temps'].astype(np.float32) 
        temp_mask = sample['temp_mask'].astype(np.bool_) 
        
        # Normalize if required
        if self.normalize and self.stats:
            met_features = (met_features - self.stats['met_mean']) / self.stats['met_std']
            static_features = (static_features - self.stats['static_mean']) / self.stats['static_std']
            embedding = (embedding - self.stats['embedding_mean']) / self.stats['embedding_std']
        
        # Convert to tensors
        return {
            'met_features': torch.FloatTensor(met_features),
            'static_features': torch.FloatTensor(static_features),
            'embedding': torch.FloatTensor(embedding),
            'target_temps': torch.FloatTensor(target_temps),
            'temp_mask': torch.BoolTensor(temp_mask),
            'site_id': sample['site_id'],
            'date': str(sample['date'])
        }


class DatasetBuilder:
    """Build datasets from raw data"""
    
    def __init__(self, config, data_dict, preprocessor):
        self.config = config
        self.data = data_dict
        self.preprocessor = preprocessor
        self.max_n_depths = config.fixed.max_n_depths
        self.depth_grid = data_dict['depth_grid']  # Global depth grid for depth-to-index mapping
        
        # Define HydroLakes features order
        self.hydrolakes_features = [
            'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev', 
            'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time', 
            'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
        ]
    
    def _preprocess_static_features(self, features: np.ndarray) -> np.ndarray:
        """Apply log transformation to skewed features"""
        features = features.copy()
        
        # Log transform indices for: Lake_area(1), Shore_len(2), Vol_total(4), 
        # Dis_avg(6), Res_time(7), Wshd_area(10)
        log_indices = [1, 2, 4, 6, 7, 10]
        
        for idx in log_indices:
            if features[idx] > 0:
                features[idx] = np.log1p(features[idx])
        
        return features
    
    def create_observation_samples(self) -> List[Dict]:
        """Create samples from interpolated observation data"""
        samples = []
        interp_df = self.data['observations']

        # Filter observations to common lakes
        interp_df = interp_df[interp_df['site_id'].isin(self.data['common_lakes'])]
        
        # Get unique lake-date combinations
        unique_samples = interp_df.groupby(['site_id', 'date']).first().reset_index()
        
        print(f"Creating observation samples from {len(unique_samples)} lake-date combinations...")
        
        for idx, row in unique_samples.iterrows():
            site_id = str(row['site_id'])
            date = pd.to_datetime(row['date'])
            
            # Skip if not in common lakes
            if site_id not in self.data['common_lakes']:
                continue
                
            # Get temperature profile for this lake-date
            profile_data = interp_df[
                (interp_df['site_id'] == site_id) & 
                (interp_df['date'] == date)
            ].sort_values('depth')
            
            # Extract temperatures and depths
            temps = profile_data['temp'].values
            depths = profile_data['depth'].values
            
            # Initialize padded arrays
            padded_temps = np.zeros(self.max_n_depths, dtype=np.float32)
            temp_mask = np.zeros(self.max_n_depths, dtype=bool)
            
            # Map each observation depth to nearest grid index
            for temp_val, depth_val in zip(temps, depths):
                # Find nearest depth index in global grid
                depth_idx = np.argmin(np.abs(self.depth_grid - depth_val))
                
                # Only use if within max_n_depths and value is valid
                if depth_idx < self.max_n_depths and not np.isnan(temp_val):
                    padded_temps[depth_idx] = temp_val
                    temp_mask[depth_idx] = True
            
            # Get meteorological features
            met_features = self.preprocessor.get_features_for_date(
                site_id, date,
                feature_cols=None
            )
            
            if met_features is None:
                continue
                
            # Get static features
            metadata_row = self.data['metadata'][
                self.data['metadata']['site_id'] == site_id
            ].iloc[0]
            
            static_features = metadata_row[[
                'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
                'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
                'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
            ]].values.astype(np.float32)

            # Preprocess static features
            static_features = self._preprocess_static_features(static_features)
            
            # Get embedding
            year = date.year
            if year not in self.data['embeddings']:
                continue
            if site_id not in self.data['embeddings'][year]:
                continue
            embedding = self.data['embeddings'][year][site_id]
            
            # Create sample
            sample = {
                'site_id': site_id,
                'date': date,
                'met_features': met_features,  # [30, 7]
                'static_features': static_features,  # [13]
                'embedding': embedding,  # [64]
                'target_temps': padded_temps,  # [max_n_depths] with padding
                'temp_mask': temp_mask,  # [max_n_depths] True for valid depths
                'n_valid_depths': int(temp_mask.sum())  # Actual number of depths
            }
            
            samples.append(sample)
            
            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(unique_samples)} samples...")
        
        print(f"Created {len(samples)} observation samples")
        return samples
    
    def create_glm_samples(self) -> List[Dict]:
        """Create samples from GLM data with sampling and padding"""
        samples = []
        sampling_rate = self.config.training.glm_sampling_rate
        
        print(f"Creating GLM samples with {sampling_rate*100:.0f}% sampling...")
        
        # Process each state
        for state, glm_data in self.data['glm_data'].items():
            for site_idx, site_id in enumerate(glm_data['site_ids']):
                site_id = str(site_id)
                
                if site_id not in self.data['common_lakes']:
                    continue
                
                # Get lake's maximum depth from observations
                if site_id not in self.data['lake_depth_info']:
                    continue
                    
                lake_max_depth = self.data['lake_depth_info'][site_id]['max_depth']
                
                # Find valid GLM layers (up to lake's max depth)
                glm_depths = glm_data['depths']
                valid_depth_mask = glm_depths <= lake_max_depth
                n_valid = valid_depth_mask.sum()
                
                # Sample time points
                n_times = len(glm_data['times'])
                n_samples = max(1, int(n_times * sampling_rate))
                sample_indices = np.random.choice(n_times, n_samples, replace=False)
                
                for time_idx in sample_indices:
                    date = pd.to_datetime(glm_data['times'][time_idx])
                    
                    # Get GLM temperature profile (only valid depths)
                    glm_temps_raw = glm_data['temp'][valid_depth_mask, site_idx, time_idx]
                    
                    # Create mask based on original values
                    temp_mask = np.zeros(self.max_n_depths, dtype=bool)
                    temp_mask[:n_valid] = ~np.isnan(glm_temps_raw) 

                    # Padding to max_n_depths (47)
                    padded_temps = np.full(self.max_n_depths, np.nan, dtype=np.float32)
                    padded_temps[:n_valid] = glm_temps_raw
                    padded_temps = np.nan_to_num(padded_temps, nan=0.0)
                    
                    # Get meteorological features
                    met_features = self.preprocessor.get_features_for_date(
                        site_id, date,
                        feature_cols=None
                    )
                    
                    if met_features is None:
                        continue
                    
                    # Get static features
                    metadata_row = self.data['metadata'][
                        self.data['metadata']['site_id'] == site_id
                    ].iloc[0]
                    
                    static_features = metadata_row[[
                        'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
                        'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
                        'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
                    ]].values.astype(np.float32)

                    # Preprocess static features
                    static_features = self._preprocess_static_features(static_features)
                    
                    # Get embedding
                    year = date.year
                    if year not in self.data['embeddings']:
                        continue
                    if site_id not in self.data['embeddings'][year]:
                        continue
                    embedding = self.data['embeddings'][year][site_id]
                    
                    sample = {
                        'site_id': site_id,
                        'date': date,
                        'met_features': met_features,
                        'static_features': static_features,
                        'embedding': embedding,
                        'target_temps': padded_temps,
                        'temp_mask': temp_mask,
                        'n_valid_depths': n_valid,
                        'state': state
                    }
                    
                    samples.append(sample)
        
        print(f"Created {len(samples)} GLM samples (after {sampling_rate*100:.0f}% sampling)")
        return samples
    
    def split_samples(self, samples: List[Dict], seed: int = 42,
                 split_type: str = 'three_way') -> Dict:
        """Split samples into train/val/test by lake"""
        random.seed(seed)
        
        # Group samples by lake
        lake_samples = {}
        for sample in samples:
            site_id = sample['site_id']
            if site_id not in lake_samples:
                lake_samples[site_id] = []
            lake_samples[site_id].append(sample)
        
        # Split lakes
        all_lakes = list(lake_samples.keys())
        random.shuffle(all_lakes)
        
        n_lakes = len(all_lakes)
        if split_type == 'two_way':
            # For GLM pretraining, split train/val (80/20)
            n_train = int(n_lakes * 0.8)
            
            train_lakes = all_lakes[:n_train]
            val_lakes = all_lakes[n_train:]
            test_lakes = []
            
        else:  # three_way
            # For observation data, split train/val/test (70/20/10)
            n_train = int(n_lakes * self.config.training.train_ratio)
            n_val = int(n_lakes * self.config.training.val_ratio)
            
            train_lakes = all_lakes[:n_train]
            val_lakes = all_lakes[n_train:n_train + n_val]
            test_lakes = all_lakes[n_train + n_val:]
        
        # Collect samples
        train_samples = []
        val_samples = []
        test_samples = []
        
        for lake in train_lakes:
            train_samples.extend(lake_samples[lake])
        for lake in val_lakes:
            val_samples.extend(lake_samples[lake])
        for lake in test_lakes:
            test_samples.extend(lake_samples[lake])
        
        # Print statistics
        if split_type == 'two_way':
            print(f"Dataset split (80/20 for pretraining):")
            print(f"  Train: {len(train_lakes)} lakes ({len(train_lakes)/n_lakes*100:.1f}%), {len(train_samples)} samples")
            print(f"  Val: {len(val_lakes)} lakes ({len(val_lakes)/n_lakes*100:.1f}%), {len(val_samples)} samples")
        else:
            print(f"Dataset split (80/10/10 for fine-tuning):")
            print(f"  Train: {len(train_lakes)} lakes ({len(train_lakes)/n_lakes*100:.1f}%), {len(train_samples)} samples")
            print(f"  Val: {len(val_lakes)} lakes ({len(val_lakes)/n_lakes*100:.1f}%), {len(val_samples)} samples")
            print(f"  Test: {len(test_lakes)} lakes ({len(test_lakes)/n_lakes*100:.1f}%), {len(test_samples)} samples")
            
        return {
            'train': train_samples,
            'val': val_samples,
            'test': test_samples
        }


def create_dataloaders(config, samples_dict: Dict, batch_size: int = 32) -> Dict:
    """Create PyTorch dataloaders"""
    
    # Create datasets
    train_dataset = LakeTemperatureDataset(
        samples_dict['train'], normalize=True, mode='train'
    )
    
    val_dataset = LakeTemperatureDataset(
        samples_dict['val'], normalize=True, 
        stats=train_dataset.stats, mode='val'
    )
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(
            train_dataset, batch_size=batch_size, 
            shuffle=True, num_workers=config.training.num_workers
        ),
        'val': DataLoader(
            val_dataset, batch_size=batch_size, 
            shuffle=False, num_workers=config.training.num_workers
        ),
        'stats': train_dataset.stats
    }
    
    # Only create test dataloader if test set exists and is not empty
    if 'test' in samples_dict and samples_dict['test']:
        test_dataset = LakeTemperatureDataset(
            samples_dict['test'], normalize=True, 
            stats=train_dataset.stats, mode='test'
        )
        dataloaders['test'] = DataLoader(
            test_dataset, batch_size=batch_size, 
            shuffle=False, num_workers=config.training.num_workers
        )
    
    return dataloaders