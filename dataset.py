"""
PyTorch dataset for Minnesota lake temperature prediction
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
        """Compute normalization statistics from training data - Colab compatible"""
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
        target_temps = sample['target_temps'].astype(np.float32)  # [57]
        temp_mask = sample['temp_mask'].astype(np.bool_)  # [57]
        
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
            'date': sample['date']
        }


class DatasetBuilder:
    """Build datasets from raw data"""
    
    def __init__(self, config, data_dict, preprocessor):
        self.config = config
        self.data = data_dict
        self.preprocessor = preprocessor
        self.n_depths = config.fixed.n_depths  # 57 for Minnesota
        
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
        """Create samples from observation data"""
        samples = []
        
        # Get lake min depths
        lake_min_depths = self.data.get('lake_min_depths', {})
        
        # Group observations by site and date
        obs_grouped = self.data['observations'].groupby(['site_id', 'date'])
        
        for (site_id, date), group in obs_grouped:
            site_id = str(site_id)
            
            # Check if site is in common lakes
            if site_id not in self.data['common_lakes']:
                continue
            
            # Get lake's minimum valid depth
            min_valid_depth = lake_min_depths.get(site_id, float('inf'))
            
            # Get meteorological features (30 days)
            met_features = self.preprocessor.get_features_for_date(site_id, date)
            if met_features is None:
                continue
            
            # Get static features from HydroLakes
            metadata_row = self.data['metadata'][
                self.data['metadata']['site_id'] == site_id
            ].iloc[0]
            
            # Extract 13 HydroLakes features
            static_features = metadata_row[self.hydrolakes_features].values.astype(np.float32)
            static_features = self._preprocess_static_features(static_features)
            
            # Get embedding for the year
            year = pd.to_datetime(date).year
            if year not in self.data['embeddings']:
                continue
            if site_id not in self.data['embeddings'][year]:
                continue
            embedding = self.data['embeddings'][year][site_id]
            
            # Map observations to 57 depth layers
            target_temps, temp_mask = self._map_to_depths(
                group['depth'].values,
                group['temp'].values,
                self.data['glm_data']['depths']
            )
            
            # Apply minimum valid depth constraint
            depths = self.data['glm_data']['depths']
            for i, depth in enumerate(depths):
                if depth > min_valid_depth:
                    temp_mask[i] = False
            
            # Skip if too few valid depths
            if temp_mask.sum() < 3:
                continue
            
            # Create sample
            samples.append({
                'met_features': met_features,  # [30, 7]
                'static_features': static_features,  # [13]
                'embedding': embedding,  # [64]
                'target_temps': target_temps,  # [57]
                'temp_mask': temp_mask,  # [57]
                'site_id': site_id,
                'date': str(date)
            })
        
        return samples
    
    def create_glm_samples(self, sampling_rate: float = None) -> List[Dict]:
        """Create samples from GLM predictions for pretraining with sampling"""
        samples = []
        
        if sampling_rate is None:
            sampling_rate = self.config.training.glm_sampling_rate
        
        glm_data = self.data['glm_data']
        n_times = len(glm_data['times'])
        lake_min_depths = self.data.get('lake_min_depths', {})
        
        # Uniform temporal sampling
        step = max(1, int(1 / sampling_rate))
        time_indices = list(range(0, n_times, step))
        
        print(f"GLM Sampling: keeping {len(time_indices)}/{n_times} time points ({len(time_indices)/n_times*100:.1f}%)")
        
        for site_idx, site_id in enumerate(glm_data['site_ids']):
            site_id = str(site_id)
            
            if site_id not in self.data['common_lakes']:
                continue
            
            # Get lake's minimum valid depth
            min_valid_depth = lake_min_depths.get(site_id, float('inf'))
            
            # Get static features once for this lake
            metadata_row = self.data['metadata'][
                self.data['metadata']['site_id'] == site_id
            ]
            if metadata_row.empty:
                continue
            
            # Extract 13 HydroLakes features
            static_features = metadata_row.iloc[0][self.hydrolakes_features].values.astype(np.float32)
            static_features = self._preprocess_static_features(static_features)
            
            # Process only sampled time points
            for time_idx in time_indices:
                if time_idx >= n_times:
                    continue
                    
                date = glm_data['times'][time_idx]
                
                # Check if in analysis range
                if not (pd.to_datetime(self.config.fixed.analysis_range[0]) <= 
                    pd.to_datetime(date) <= 
                    pd.to_datetime(self.config.fixed.analysis_range[1])):
                    continue
                
                # Get meteorological features
                met_features = self.preprocessor.get_features_for_date(site_id, date)
                if met_features is None:
                    continue
                
                # Get embedding for the year
                year = pd.to_datetime(date).year
                if year not in self.data['embeddings'] or site_id not in self.data['embeddings'][year]:
                    continue
                embedding = self.data['embeddings'][year][site_id]
                
                # Get GLM temperatures
                target_temps = glm_data['temp'][:, site_idx, time_idx]
                
                # Create mask based on NaN values AND min valid depth
                depths = glm_data['depths']
                temp_mask = ~np.isnan(target_temps)
                
                # Mask depths beyond lake's minimum valid depth
                for i, depth in enumerate(depths):
                    if depth > min_valid_depth:
                        temp_mask[i] = False
                
                # Skip if too few valid depths
                if temp_mask.sum() < 3:
                    continue
                
                samples.append({
                    'met_features': met_features,
                    'static_features': static_features,  # [13] instead of [4]
                    'embedding': embedding,
                    'target_temps': np.nan_to_num(target_temps, nan=0.0),
                    'temp_mask': temp_mask,
                    'site_id': site_id,
                    'date': str(date)
                })
        
        return samples
        
    def _map_to_depths(self, obs_depths, obs_temps, target_depths, 
                      tolerance: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Map observations to target depth layers"""
        n_depths = len(target_depths)
        mapped_temps = np.full(n_depths, np.nan, dtype=np.float32)
        mask = np.zeros(n_depths, dtype=bool)
        
        for i, target_depth in enumerate(target_depths):
            # Find closest observation
            distances = np.abs(obs_depths - target_depth)
            if distances.min() <= tolerance:
                closest_idx = distances.argmin()
                mapped_temps[i] = obs_temps[closest_idx]
                mask[i] = True
        
        # Replace NaN with 0 for missing values
        mapped_temps = np.nan_to_num(mapped_temps, nan=0.0)
        
        return mapped_temps, mask
    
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
            print(f"Dataset split (70/20/10 for fine-tuning):")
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


# Test the dataset
if __name__ == "__main__":
    from config import Config
    from data_loader import MinnesotaDataLoader
    from preprocessor import NLDASProcessor
    
    config = Config()
    loader = MinnesotaDataLoader(config)
    data = loader.load_all_data()
    
    preprocessor = NLDASProcessor(config, data['metadata'])
    preprocessor.build_site_mapping(data['common_lakes'])
    
    builder = DatasetBuilder(config, data, preprocessor)
    
    # Test observation samples
    print("\n1. Testing observation samples...")
    obs_samples = builder.create_observation_samples()
    print(f"Created {len(obs_samples)} observation samples")
    
    # Test GLM samples
    print("\n2. Testing GLM samples...")
    glm_samples = builder.create_glm_samples()
    print(f"Created {len(glm_samples)} GLM samples")
    
    # Test splitting
    if obs_samples:
        print("\n3. Testing data splitting...")
        splits = builder.split_samples(obs_samples)
        for split_name, split_samples in splits.items():
            print(f"  {split_name}: {len(split_samples)} samples")
    
    # Test dataloader creation
    if obs_samples:
        print("\n4. Testing dataloader creation...")
        dataloaders = create_dataloaders(config, splits)
        for name, loader in dataloaders.items():
            if name != 'stats':
                print(f"  {name} loader: {len(loader)} batches")