"""PyTorch datasets and loaders built from observations, GLM profiles, embeddings and NLDAS forcing."""

import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from lake_model.data.glm import open_glm_temperature, read_profile_requests
from lake_model.data.loading import HYDROLAKES_FEATURES
from lake_model.data.sampling import deterministic_prefix_indices


def preprocess_static_features(features: np.ndarray) -> np.ndarray:
    """Return a copy of a lake's HydroLAKES inputs with log1p applied to six skewed ones where positive."""
    features = features.copy()
    # Lake_area(1), Shore_len(2), Vol_total(4), Dis_avg(6), Res_time(7), Wshd_area(10)
    for idx in (1, 2, 4, 6, 7, 10):
        if features[idx] > 0:
            features[idx] = np.log1p(features[idx])
    return features


class LakeTemperatureDataset(Dataset):
    """Normalized site-date samples."""

    def __init__(self, samples: List[Dict], stats: Dict = None, use_embedding: bool = True):
        """stats: normalization means and standard deviations; computed from samples when omitted.

        use_embedding: False replaces the normalized embedding with zeros.
        """
        self.samples = samples
        self.stats = stats if stats is not None else self._compute_stats()
        self.use_embedding = use_embedding

    def _compute_stats(self) -> Dict:
        """Return float32 means and standard deviations (plus 1e-6) of the three input groups."""
        met_features = []
        static_features = []
        embeddings = []

        for sample in self.samples:
            met_features.append(sample['met_features'])
            static_features.append(sample['static_features'])
            embeddings.append(sample['embedding'])

        met_features = np.vstack(met_features).astype(np.float32)
        static_features = np.vstack(static_features).astype(np.float32)
        embeddings = np.vstack(embeddings).astype(np.float32)

        def safe_std(arr, axis=0):
            """Return the population standard deviation, computed in float32; the caller adds 1e-6."""
            mean_val = np.mean(arr, axis=axis, dtype=np.float32)
            diff_sq = (arr - mean_val) ** 2
            var_val = np.mean(diff_sq, axis=axis, dtype=np.float32)
            std_val = np.sqrt(var_val.astype(np.float32))
            return std_val.astype(np.float32)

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

        met_features = (sample['met_features'].astype(np.float32) - self.stats['met_mean']) / self.stats['met_std']
        static_features = ((sample['static_features'].astype(np.float32) - self.stats['static_mean'])
                           / self.stats['static_std'])
        embedding = ((sample['embedding'].astype(np.float32) - self.stats['embedding_mean'])
                     / self.stats['embedding_std'])
        if not self.use_embedding:
            embedding = np.zeros_like(embedding)

        return {
            'met_features': torch.FloatTensor(met_features),
            'static_features': torch.FloatTensor(static_features),
            'embedding': torch.FloatTensor(embedding),
            'target_temps': torch.FloatTensor(sample['target_temps'].astype(np.float32)),
            'temp_mask': torch.BoolTensor(sample['temp_mask'].astype(np.bool_)),
            'site_id': sample['site_id'],
            'date': str(sample['date'])
        }


class DatasetBuilder:
    """Build observation and GLM samples from the loaded data."""

    def __init__(self, config, data_dict, preprocessor):
        self.data = data_dict
        self.preprocessor = preprocessor
        self.max_n_depths = config.fixed.max_n_depths
        self.depth_grid = data_dict['depth_grid']

    def _metadata_by_site(self):
        """Return HydroLAKES metadata indexed by site_id (first row per site)."""
        return self.data['metadata'].drop_duplicates('site_id').set_index('site_id')

    def create_observation_samples(self) -> List[Dict]:
        """Create one sample per site-date with a complete weather window.

        Each observation goes to the nearest grid layer (the shallower one if two are equally near);
        missing temperatures are skipped. If several observations of a site and date fall on one layer,
        the deepest is kept; the input file is expected to hold at most one temperature per site, date
        and grid layer.
        """
        samples = []
        observations = self.data['observations']
        metadata = self._metadata_by_site()

        # Sample order (site_id as text, then date) fixes the float32 statistics and the shuffled batches
        profiles = observations.groupby(['site_id', 'date'], sort=True)
        print(f"Creating observation samples from {len(profiles)} site-date combinations...")
        for idx, ((site_id, date), profile_data) in enumerate(profiles):
            site_id = str(site_id)
            date = pd.Timestamp(date)
            profile_data = profile_data.sort_values('depth')

            padded_temps = np.zeros(self.max_n_depths, dtype=np.float32)
            temp_mask = np.zeros(self.max_n_depths, dtype=bool)
            for temp_val, depth_val in zip(profile_data['temp'].values, profile_data['depth'].values):
                depth_idx = np.argmin(np.abs(self.depth_grid - depth_val))
                if not np.isnan(temp_val):
                    padded_temps[depth_idx] = temp_val
                    temp_mask[depth_idx] = True

            met_features = self.preprocessor.get_features_for_date(site_id, date)
            if met_features is None:
                continue
            static_features = preprocess_static_features(
                metadata.loc[site_id, HYDROLAKES_FEATURES].to_numpy(dtype=np.float32)
            )

            samples.append({
                'site_id': site_id,
                'date': date,
                'met_features': met_features,  # [lookback_days, 7]
                'static_features': static_features,  # [13]
                'embedding': self.data['embeddings'][date.year][site_id],  # [64]
                'target_temps': padded_temps,  # [max_n_depths], 0 where unobserved
                'temp_mask': temp_mask,  # [max_n_depths], True where observed
            })

            if (idx + 1) % 100 == 0:
                print(f"  Processed {idx + 1}/{len(profiles)} samples...")

        print(f"Created {len(samples)} observation samples")
        return samples

    def create_glm_samples(self, sampling_rate, sampling_seed, allowed_lakes) -> List[Dict]:
        """Create GLM samples for a seeded subset of each allowed site's dates, nested across sampling rates.

        Dates are drawn from the embedding years. Targets are the GLM temperatures down to the site's
        maximum observed depth, with missing values masked; dates without a complete weather window are
        skipped.
        """
        samples = []
        eligible_lakes = set(map(str, self.data['common_lakes']))
        eligible_lakes.intersection_update(map(str, allowed_lakes))

        print(f"Creating GLM samples with {sampling_rate*100:.0f}% sampling...")

        # Sample order (state, NetCDF site, date) fixes the shuffled batches for a given seed
        embedding_years = sorted(self.data['embeddings'])
        metadata = self._metadata_by_site()
        for state, glm_data in self.data['glm_data'].items():
            state_times = pd.to_datetime(glm_data['times'])
            eligible_times = np.flatnonzero(np.isin(state_times.year, embedding_years))
            requests = {}
            for site_idx, site_id in enumerate(glm_data['site_ids']):
                if site_id not in eligible_lakes:
                    continue
                observed_max_depth = self.data['lake_depth_info'][site_id]['observed_max_depth']
                if not (glm_data['depths'] <= observed_max_depth).any():
                    continue
                selected = deterministic_prefix_indices(
                    len(eligible_times), sampling_rate, sampling_seed, state, site_id,
                )
                if len(selected):
                    requests[site_idx] = eligible_times[selected]
            if not requests:
                continue
            with open_glm_temperature(glm_data) as temperature:
                profiles_by_site = read_profile_requests(temperature, glm_data, requests)
            for site_idx, time_indices in requests.items():
                site_id = str(glm_data['site_ids'][site_idx])
                observed_max_depth = self.data['lake_depth_info'][site_id]['observed_max_depth']
                depth_mask = glm_data['depths'] <= observed_max_depth
                n_valid = int(depth_mask.sum())
                profiles = profiles_by_site[site_idx]
                static = metadata.loc[site_id, HYDROLAKES_FEATURES].to_numpy(dtype=np.float32)
                static = preprocess_static_features(static)
                for column, time_idx in enumerate(time_indices):
                    date = pd.Timestamp(state_times[time_idx])
                    met = self.preprocessor.get_features_for_date(site_id, date)
                    if met is None:
                        continue
                    values = profiles[depth_mask, column]
                    mask = np.zeros(self.max_n_depths, dtype=bool)
                    mask[:n_valid] = ~np.isnan(values)
                    targets = np.zeros(self.max_n_depths, dtype=np.float32)
                    targets[:n_valid] = np.nan_to_num(values, nan=0.0)
                    samples.append({
                        'site_id': site_id, 'date': date,
                        'met_features': met, 'static_features': static,
                        'embedding': self.data['embeddings'][date.year][site_id],
                        'target_temps': targets, 'temp_mask': mask, 'state': state,
                    })

        print(f"Created {len(samples)} GLM samples (after {sampling_rate*100:.0f}% sampling)")
        return samples


def load_observation_splits(config):
    """Return the loaded data and the observation splits: 'train' R fit, 'early_stop' R stop, 'selection' S,
    'val' C and 'test' T."""
    from lake_model.experiment.data import ExperimentData
    context = ExperimentData(config)
    return context.data, context.downstream_splits()


def create_dataloaders(
    config,
    samples_dict: Dict,
    batch_size: int,
    seed=None,
    stats=None,
    num_workers=None,
    use_embedding=True,
) -> Dict:
    """Return 'train', 'val' and optional 'test' loaders plus the normalization 'stats' they share.

    stats: computed from the training samples when omitted.
    num_workers: config.training.num_workers, capped at the CPU count, when omitted.
    use_embedding: False replaces the normalized embedding of every loader with zeros.
    """
    if seed is None:
        seed = config.training.seed
    if num_workers is None:
        num_workers = min(config.training.num_workers, os.cpu_count() or 1)
    seed = int(seed)
    # Private generators: the train shuffle and each iterator's seed draw do not use the global torch RNG
    train_generator = torch.Generator().manual_seed(seed)
    validation_generator = torch.Generator().manual_seed(seed + 1)
    test_generator = torch.Generator().manual_seed(seed + 2)

    train_dataset = LakeTemperatureDataset(samples_dict['train'], stats, use_embedding)
    val_dataset = LakeTemperatureDataset(samples_dict['val'], train_dataset.stats, use_embedding)

    dataloaders = {
        'train': DataLoader(
            train_dataset, batch_size=batch_size,
            shuffle=True, num_workers=num_workers,
            generator=train_generator, persistent_workers=num_workers > 0,
        ),
        'val': DataLoader(
            val_dataset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers,
            generator=validation_generator, persistent_workers=num_workers > 0,
        ),
        'stats': train_dataset.stats
    }

    if 'test' in samples_dict and samples_dict['test']:
        test_dataset = LakeTemperatureDataset(samples_dict['test'], train_dataset.stats, use_embedding)
        dataloaders['test'] = DataLoader(
            test_dataset, batch_size=batch_size,
            shuffle=False, num_workers=num_workers,
            generator=test_generator,
        )

    return dataloaders
