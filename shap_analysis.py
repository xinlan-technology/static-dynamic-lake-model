"""
SHAP Analysis for Lake Temperature Prediction Models

Quantifies feature importance for lake temperature predictions across 11
representative depths (0-30m) using trained encoder models (LSTM,
Transformer, CNN-LSTM, Attention-LSTM).

Three analyses are performed:
1. Feature correlation analysis — Pearson correlation among all 84 input
   features to identify redundant variables.
2. Individual SHAP (GradientExplainer) — per-feature importance for all
   84 features (13 static + 7 meteorological + 64 satellite embedding).
3. Grouped SHAP (permutation method) — importance for 8 physics-based
   feature groups, avoiding unrealistic feature combinations caused by
   permuting correlated features independently.

Outputs are saved as CSV files under <output_path>/shap_analysis/.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import shap
from pathlib import Path
from typing import Dict
from collections import OrderedDict

from config import Config
from model import LakeTemperatureModel
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor
from dataset import DatasetBuilder

# Feature names
STATIC_FEATURES = [
    'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
    'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
    'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
]
MET_FEATURES = ['ShortWave', 'LongWave', 'AirTemp', 'RelHum', 'WindSpeed', 'Rain', 'Snow']
EMBED_FEATURES = [f'Embed-{i+1:02d}' for i in range(64)]  # Embed-01 to Embed-64

# All 84 features
ALL_FEATURES = STATIC_FEATURES + MET_FEATURES + EMBED_FEATURES

ENCODER_TYPES = ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']

# 11 representative depths (0-30m, matching depth_rmse figure)
# Beyond 30m, no test observations available
DEPTH_LABELS = ['0.0m', '0.5m', '1.0m', '2.0m', '3.0m', '5.0m', '7.0m', '10.0m', '15.0m', '20.0m', '30.0m']

# Corresponding indices in 47-layer output
# 47 layers: 0-10m at 0.5m (21 layers), 10-20m at 1m (10 layers), 20-40m at 2m (10 layers), 40-70m at 5m (6 layers)
# 0.0m->0, 0.5m->1, 1.0m->2, 2.0m->4, 3.0m->6, 5.0m->10, 7.0m->14, 10.0m->20, 15.0m->25, 20.0m->30, 30.0m->35
DEPTH_INDICES = [0, 1, 2, 4, 6, 10, 14, 20, 25, 30, 35]


class SHAPModelWrapper(nn.Module):
    """Wrap LakeTemperatureModel for SHAP analysis."""
    
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
    
    def forward(self, static: torch.Tensor, met: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        batch = {
            'static_features': static,
            'met_features': met,
            'embedding': embed
        }
        return self.model(batch)


class SHAPAnalyzer:
    """SHAP analysis pipeline for lake temperature models."""
    
    def __init__(self, config: Config, device: str = 'cuda'):
        self.config = config
        self.device = device
        self.models = {}
        self.norm_stats = None
        self.shap_values = {}
        
    def load_models(self):
        """Load trained models and normalization stats."""
        print("="*60)
        print("Loading Base Models")
        print("="*60)
        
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
            
            self.models[encoder_type] = SHAPModelWrapper(model)
            
            if self.norm_stats is None and 'normalization_stats' in checkpoint:
                self.norm_stats = checkpoint['normalization_stats']
                print(f"  Loaded normalization stats from {encoder_type.upper()}")
            
            print(f"  {encoder_type.upper()}: Test RMSE = {checkpoint['test_results']['rmse']:.4f}°C")
        
        print(f"\nLoaded {len(self.models)}/4 models")
    
    def _normalize(self, static, met, embed, stats):
        """Apply normalization."""
        static_norm = (static - stats['static_mean']) / stats['static_std']
        met_norm = (met - stats['met_mean']) / stats['met_std']
        embed_norm = (embed - stats['embedding_mean']) / stats['embedding_std']
        return static_norm.astype(np.float32), met_norm.astype(np.float32), embed_norm.astype(np.float32)
    
    def prepare_data(self):
        """Prepare and normalize data."""
        print("\n" + "="*60)
        print("Preparing Data")
        print("="*60)
        
        loader = MultiStateDataLoader(self.config)
        data = loader.load_all_data()
        
        preprocessor = NLDASProcessor(self.config, data['metadata'])
        preprocessor.build_site_mapping(data['common_lakes'])
        
        builder = DatasetBuilder(self.config, data, preprocessor)
        samples = builder.create_observation_samples()
        splits = builder.split_samples(samples, split_type='three_way')
        
        def extract_arrays(sample_list):
            static = np.stack([s['static_features'] for s in sample_list]).astype(np.float32)
            met = np.stack([s['met_features'] for s in sample_list]).astype(np.float32)
            embed = np.stack([s['embedding'] for s in sample_list]).astype(np.float32)
            # Use existing mask directly
            depth_mask = np.stack([s['temp_mask'] for s in sample_list])
            return static, met, embed, depth_mask
        
        train_static, train_met, train_embed, _ = extract_arrays(splits['train'])
        test_static, test_met, test_embed, test_mask = extract_arrays(splits['test'])
        
        if self.norm_stats is None:
            print("  Computing normalization stats from training data...")
            self.norm_stats = {
                'static_mean': train_static.mean(axis=0),
                'static_std': train_static.std(axis=0) + 1e-6,
                'met_mean': train_met.mean(axis=0),
                'met_std': train_met.std(axis=0) + 1e-6,
                'embedding_mean': train_embed.mean(axis=0),
                'embedding_std': train_embed.std(axis=0) + 1e-6,
            }
        
        self.X_train = self._normalize(train_static, train_met, train_embed, self.norm_stats)
        self.X_test = self._normalize(test_static, test_met, test_embed, self.norm_stats)
        self.n_train = len(splits['train'])
        self.n_test = len(splits['test'])
        self.test_mask = test_mask
        
        print(f"  Train: {self.n_train}, Test: {self.n_test}")
        print(f"  Static shape: {self.X_train[0].shape}")
        print(f"  Met shape: {self.X_train[1].shape}")
        print(f"  Embed shape: {self.X_train[2].shape}")
    
    def compute_shap_values(self, n_background=100, n_samples=None):
        """Compute SHAP values with cuDNN disabled for RNN models."""
        print("\n" + "="*60)
        print("Computing SHAP Values")
        print("="*60)
        
        n_background = min(n_background, self.n_train)
        n_samples = self.n_test if n_samples is None else min(n_samples, self.n_test)
        
        bg_idx = np.random.choice(self.n_train, n_background, replace=False)
        test_idx = np.random.choice(self.n_test, n_samples, replace=False)
        self.test_idx = test_idx
        
        background = [torch.FloatTensor(self.X_train[i][bg_idx]).to(self.device) for i in range(3)]
        test_data = [torch.FloatTensor(self.X_test[i][test_idx]).to(self.device) for i in range(3)]
        
        original_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        
        try:
            for encoder_type, model in self.models.items():
                print(f"\n  {encoder_type.upper()}...")
                try:
                    explainer = shap.GradientExplainer(model, background)
                    shap_vals = explainer.shap_values(test_data)
                    
                    # Debug: print structure
                    print(f"    SHAP structure: list of {len(shap_vals)} elements")
                    if len(shap_vals) > 0:
                        first = shap_vals[0]
                        if isinstance(first, list):
                            print(f"    First element: list of {len(first)}")
                            if len(first) > 0:
                                print(f"    First inner shape: {np.array(first[0]).shape}")
                        elif isinstance(first, np.ndarray):
                            print(f"    First element shape: {first.shape}")
                    
                    self.shap_values[encoder_type] = shap_vals
                    print(f"    Done")
                except Exception as e:
                    print(f"    Failed: {e}")
        finally:
            torch.backends.cudnn.enabled = original_cudnn
    
    def compute_importance(self, encoder_type: str) -> Dict:
        """
        Compute feature importance from SHAP values.
        
        Returns importance for 84 features (13 static + 7 met + 64 embedding)
        across 11 selected depths (0-30m).
        """
        raw = self.shap_values[encoder_type]
        n_depths = len(DEPTH_LABELS)  # 11 depths

        # Get mask reordered to match SHAP values order
        test_mask = self.test_mask[self.test_idx]
        
        static_imp = np.zeros((13, n_depths))
        met_imp = np.zeros((7, n_depths))
        embed_imp = np.zeros((64, n_depths))  # Keep all 64 dimensions
        
        # Detect structure
        first = raw[0]
        
        if isinstance(first, list) and len(first) == 3:
            for i, depth_idx in enumerate(DEPTH_INDICES):
                if depth_idx < len(raw):
                    # Get valid samples mask for this depth
                    valid = test_mask[:, depth_idx]  # [n_samples] boolean
                    
                    if valid.sum() == 0:  # No valid samples at this depth
                        continue
                    
                    # Static features - only valid samples
                    static_imp[:, i] = np.abs(raw[depth_idx][0])[valid].mean(axis=0)
                    
                    # Meteorological features (aggregate 30 days) - only valid samples
                    met_shap = np.abs(raw[depth_idx][1])
                    if len(met_shap.shape) == 3:
                        met_imp[:, i] = met_shap[valid].sum(axis=1).mean(axis=0)
                    elif len(met_shap.shape) == 2:
                        met_imp[:, i] = met_shap[valid].reshape(-1, 30, 7).sum(axis=1).mean(axis=0)
                    
                    # Embedding features - only valid samples
                    embed_shap = np.abs(raw[depth_idx][2])
                    embed_imp[:, i] = embed_shap[valid].mean(axis=0)
        
        elif isinstance(first, np.ndarray) and len(raw) == 3:
            static_shap = np.array(raw[0])
            met_shap = np.array(raw[1])
            embed_shap = np.array(raw[2])
            
            for i, depth_idx in enumerate(DEPTH_INDICES):
                if depth_idx < static_shap.shape[-1]:
                    # Get valid samples mask for this depth
                    valid = test_mask[:, depth_idx]  # [n_samples] boolean
                    
                    if valid.sum() == 0:  # No valid samples at this depth
                        continue
                    
                    # Static features - only valid samples
                    static_imp[:, i] = np.abs(static_shap[valid, :, depth_idx]).mean(axis=0)
                    
                    # Meteorological features (aggregate 30 days) - only valid samples
                    if len(met_shap.shape) == 4:
                        met_d = met_shap[valid, :, :, depth_idx]
                    else:
                        met_d = met_shap[valid, :, depth_idx].reshape(-1, 30, 7)
                    met_imp[:, i] = np.abs(met_d).sum(axis=1).mean(axis=0)
                    
                    # Embedding features - only valid samples
                    embed_imp[:, i] = np.abs(embed_shap[valid, :, depth_idx]).mean(axis=0)
                
        else:
            raise ValueError(f"Unknown SHAP structure: len={len(raw)}, first type={type(first)}")
                
        return {'static': static_imp, 'met': met_imp, 'embed': embed_imp}
    
    def save_results(self, output_dir: Path):
        """Save results to CSV with 84 features."""
        for enc in self.shap_values.keys():
            imp = self.compute_importance(enc)
            
            # Combine all importance: [84, 11]
            all_imp_matrix = np.vstack([imp['static'], imp['met'], imp['embed']])
            
            # Overall importance (mean across depths)
            all_imp = all_imp_matrix.mean(axis=1)
            
            # Feature types
            feature_types = ['static']*13 + ['meteorological']*7 + ['satellite']*64
            
            # Save importance summary (sorted by overall importance)
            df = pd.DataFrame({
                'feature': ALL_FEATURES,
                'importance': all_imp,
                'type': feature_types
            }).sort_values('importance', ascending=False)
            df.to_csv(output_dir / f'shap_importance_{enc}.csv', index=False)
            
            # Save depth-wise importance matrix
            depth_df = pd.DataFrame(
                all_imp_matrix,
                index=ALL_FEATURES,
                columns=DEPTH_LABELS
            )
            depth_df.to_csv(output_dir / f'shap_depth_{enc}.csv')
            
            print(f"  Saved: {enc} (84 features x 11 depths)")
    
    def run_analysis(self, output_dir: Path, n_background=100, n_samples=None):
        """Run complete analysis pipeline."""
        output_dir.mkdir(exist_ok=True, parents=True)
        
        self.load_models()
        self.prepare_data()
        self.compute_shap_values(n_background, n_samples)
        
        self.save_results(output_dir)
        print(f"\nResults saved to: {output_dir}")


# Physics-based feature groups (8 groups)
# Static features referenced by index in STATIC_FEATURES list
# Met features referenced by variable index in MET_FEATURES list
PHYSICS_GROUPS = OrderedDict([
    ('Lake Morphometry',     {'static_idx': [1, 2, 4, 5]}),    # Lake_area, Shore_len, Vol_total, Depth_avg
    ('Shore Development',    {'static_idx': [0, 3]}),           # Lake_type, Shore_dev
    ('Watershed & Flow',     {'static_idx': [6, 10, 7]}),       # Dis_avg, Wshd_area, Res_time
    ('Location & Terrain',   {'static_idx': [8, 9, 11, 12]}),   # Elevation, Slope_100, Pour_long, Pour_lat
    ('Thermal Forcing',      {'met_var': [0, 1, 2]}),           # ShortWave, LongWave, AirTemp
    ('Wind Mixing',          {'met_var': [4]}),                 # WindSpeed
    ('Atmospheric Moisture', {'met_var': [3, 5, 6]}),           # RelHum, Rain, Snow
    ('Satellite Embedding',  {'embed_idx': list(range(64))}),   # All 64 dimensions
])

GROUP_NAMES = list(PHYSICS_GROUPS.keys())


def build_flat_group_indices():
    """Map each group to indices in the flattened [287] feature vector.

    Layout: [13 static | 210 met (30 days x 7 vars, row-major) | 64 embed]
    Met index formula: 13 + day * 7 + var_idx
    Embed index formula: 223 + embed_idx
    """
    groups = OrderedDict()
    for name, spec in PHYSICS_GROUPS.items():
        if 'static_idx' in spec:
            groups[name] = spec['static_idx']
        elif 'met_var' in spec:
            indices = []
            for v in spec['met_var']:
                for d in range(30):
                    indices.append(13 + d * 7 + v)
            groups[name] = indices
        elif 'embed_idx' in spec:
            groups[name] = [223 + i for i in spec['embed_idx']]
    return groups


class GroupedSHAPAnalyzer:
    """Group-level SHAP analysis using permutation method.

    Computes SHAP values for 8 physics-based feature groups instead of
    84 individual features. Groups of correlated features are permuted
    together, avoiding unrealistic feature combinations.
    """

    def __init__(self, config: Config, device: str = 'cuda'):
        self.config = config
        self.device = device
        self.models = {}
        self.norm_stats = None
        self.group_indices = build_flat_group_indices()

    def load_models(self):
        """Load trained models and normalization stats."""
        print("=" * 60)
        print("Loading Base Models")
        print("=" * 60)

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

            self.models[encoder_type] = model

            if self.norm_stats is None and 'normalization_stats' in checkpoint:
                self.norm_stats = checkpoint['normalization_stats']
                print(f"  Loaded normalization stats from {encoder_type.upper()}")

            print(f"  {encoder_type.upper()}: loaded")

        print(f"\nLoaded {len(self.models)}/4 models")

    def prepare_data(self):
        """Prepare, normalize, and flatten data to [N, 287]."""
        print("\n" + "=" * 60)
        print("Preparing Data")
        print("=" * 60)

        loader = MultiStateDataLoader(self.config)
        data = loader.load_all_data()

        preprocessor = NLDASProcessor(self.config, data['metadata'])
        preprocessor.build_site_mapping(data['common_lakes'])

        builder = DatasetBuilder(self.config, data, preprocessor)
        samples = builder.create_observation_samples()
        splits = builder.split_samples(samples, split_type='three_way')

        def extract_arrays(sample_list):
            static = np.stack([s['static_features'] for s in sample_list]).astype(np.float32)
            met = np.stack([s['met_features'] for s in sample_list]).astype(np.float32)
            embed = np.stack([s['embedding'] for s in sample_list]).astype(np.float32)
            depth_mask = np.stack([s['temp_mask'] for s in sample_list])
            return static, met, embed, depth_mask

        train_s, train_m, train_e, _ = extract_arrays(splits['train'])
        test_s, test_m, test_e, test_mask = extract_arrays(splits['test'])

        if self.norm_stats is None:
            self.norm_stats = {
                'static_mean': train_s.mean(axis=0),
                'static_std': train_s.std(axis=0) + 1e-6,
                'met_mean': train_m.mean(axis=0),
                'met_std': train_m.std(axis=0) + 1e-6,
                'embedding_mean': train_e.mean(axis=0),
                'embedding_std': train_e.std(axis=0) + 1e-6,
            }

        stats = self.norm_stats

        def normalize_and_flatten(s, m, e):
            s_n = ((s - stats['static_mean']) / stats['static_std']).astype(np.float32)
            m_n = ((m - stats['met_mean']) / stats['met_std']).astype(np.float32)
            e_n = ((e - stats['embedding_mean']) / stats['embedding_std']).astype(np.float32)
            return np.hstack([s_n, m_n.reshape(len(s_n), -1), e_n])

        self.train_flat = normalize_and_flatten(train_s, train_m, train_e)
        self.test_flat = normalize_and_flatten(test_s, test_m, test_e)
        self.test_mask = test_mask
        self.n_train = len(splits['train'])
        self.n_test = len(splits['test'])

        print(f"  Train: {self.n_train}, Test: {self.n_test}")
        print(f"  Flattened dim: {self.train_flat.shape[1]}")

    def _predict(self, model, X, batch_size=256):
        """Run model on flattened [N, 287] input, return [N, 47]."""
        results = []
        for start in range(0, len(X), batch_size):
            end = min(start + batch_size, len(X))
            X_t = torch.FloatTensor(X[start:end]).to(self.device)
            batch = {
                'static_features': X_t[:, :13],
                'met_features': X_t[:, 13:223].reshape(-1, 30, 7),
                'embedding': X_t[:, 223:287]
            }
            with torch.no_grad():
                out = model(batch).cpu().numpy()
            results.append(out)
        return np.vstack(results)

    def compute_grouped_shap(self, model, test_flat, bg_flat, n_permutations=500):
        """Compute group-level SHAP values for all depths using permutation method.

        For each random permutation of group order, computes each group's
        marginal contribution when added to the coalition of preceding groups.
        All 47 depth outputs are computed simultaneously.

        Returns: [n_samples, n_groups, 11 selected depths]
        """
        n_groups = len(self.group_indices)
        n_samples = len(test_flat)
        group_keys = list(self.group_indices.keys())
        n_depths = len(DEPTH_INDICES)

        shap_values = np.zeros((n_samples, n_groups, n_depths))

        for p in range(n_permutations):
            perm = np.random.permutation(n_groups)
            bg = bg_flat[np.random.randint(len(bg_flat))]
            current = np.tile(bg, (n_samples, 1))

            f_prev = self._predict(model, current)[:, DEPTH_INDICES]

            for group_idx in perm:
                feat_idx = self.group_indices[group_keys[group_idx]]
                current[:, feat_idx] = test_flat[:, feat_idx]

                f_curr = self._predict(model, current)[:, DEPTH_INDICES]
                shap_values[:, group_idx, :] += (f_curr - f_prev)
                f_prev = f_curr

            if (p + 1) % 10 == 0:
                print(f"    Permutation {p+1}/{n_permutations}")

        shap_values /= n_permutations
        return shap_values

    def compute_importance(self, shap_values, mask):
        """Compute mean |SHAP| per group per depth, respecting depth mask."""
        n_groups = shap_values.shape[1]
        n_depths = len(DEPTH_INDICES)
        importance = np.zeros((n_groups, n_depths))

        for d, depth_idx in enumerate(DEPTH_INDICES):
            valid = mask[:, depth_idx]
            if valid.sum() == 0:
                continue
            importance[:, d] = np.abs(shap_values[valid, :, d]).mean(axis=0)

        return importance

    def run_analysis(self, output_dir: Path, n_background=100,
                     n_samples=None, n_permutations=500):
        """Run complete grouped SHAP analysis pipeline."""
        output_dir.mkdir(exist_ok=True, parents=True)

        self.load_models()
        self.prepare_data()

        n_bg = min(n_background, self.n_train)
        n_test = self.n_test if n_samples is None else min(n_samples, self.n_test)

        bg_idx = np.random.choice(self.n_train, n_bg, replace=False)
        test_idx = np.random.choice(self.n_test, n_test, replace=False)

        bg_flat = self.train_flat[bg_idx]
        test_flat = self.test_flat[test_idx]
        test_mask = self.test_mask[test_idx]

        original_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        try:
            for enc_type, model in self.models.items():
                print(f"\n  {enc_type.upper()}...")

                sv = self.compute_grouped_shap(
                    model, test_flat, bg_flat, n_permutations
                )
                imp = self.compute_importance(sv, test_mask)

                df = pd.DataFrame(imp, index=GROUP_NAMES, columns=DEPTH_LABELS)
                df.to_csv(output_dir / f'shap_grouped_{enc_type}.csv')
                print(f"    Saved: shap_grouped_{enc_type}.csv")
        finally:
            torch.backends.cudnn.enabled = original_cudnn

        # Save group definitions for reference
        group_def = []
        for name, spec in PHYSICS_GROUPS.items():
            if 'static_idx' in spec:
                features = [STATIC_FEATURES[i] for i in spec['static_idx']]
            elif 'met_var' in spec:
                features = [MET_FEATURES[i] for i in spec['met_var']]
            elif 'embed_idx' in spec:
                features = [f'Embed-{i+1:02d}' for i in spec['embed_idx']]
            group_def.append({'group': name, 'features': ', '.join(features), 'n_features': len(features)})
        pd.DataFrame(group_def).to_csv(output_dir / 'group_definitions.csv', index=False)

        print(f"\nGrouped SHAP results saved to: {output_dir}")


def analyze_correlations():
    """
    Standalone correlation analysis of all 84 input features.

    Computes Pearson correlation matrix and prints:
    1. 20x20 correlation matrix for non-embedding features (static + met)
    2. All feature pairs with |r| > 0.5
    3. Max |r| for each feature

    Called as the first step of the main pipeline (python shap_analysis.py).
    """
    config = Config()

    # Load data using existing pipeline
    print("=" * 60)
    print("Loading Data for Correlation Analysis")
    print("=" * 60)

    loader = MultiStateDataLoader(config)
    data = loader.load_all_data()

    preprocessor = NLDASProcessor(config, data['metadata'])
    preprocessor.build_site_mapping(data['common_lakes'])

    builder = DatasetBuilder(config, data, preprocessor)
    samples = builder.create_observation_samples()
    splits = builder.split_samples(samples, split_type='three_way')

    # Use all samples (train + val + test) for correlation analysis
    all_samples = splits['train'] + splits['val'] + splits['test']
    print(f"  Total samples: {len(all_samples)}")

    # Extract features
    static = np.stack([s['static_features'] for s in all_samples]).astype(np.float32)  # [N, 13]
    met = np.stack([s['met_features'] for s in all_samples]).astype(np.float32)        # [N, 30, 7]
    embed = np.stack([s['embedding'] for s in all_samples]).astype(np.float32)          # [N, 64]

    # Aggregate met features: mean across 30-day window -> [N, 7]
    met_mean = met.mean(axis=1)

    # Concatenate all features: [N, 84]
    all_features = np.hstack([static, met_mean, embed])

    # Compute correlation matrix
    df = pd.DataFrame(all_features, columns=ALL_FEATURES)
    corr = df.corr()

    # Non-embedding features correlation matrix (20 x 20)
    non_embed = STATIC_FEATURES + MET_FEATURES
    corr_non_embed = corr.loc[non_embed, non_embed]

    print("\n" + "=" * 60)
    print("Correlation Matrix: Static + Meteorological Features (20 x 20)")
    print("=" * 60)
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 200)
    pd.set_option('display.float_format', '{:.3f}'.format)
    print(corr_non_embed.to_string())

    # All feature pairs with |r| > 0.5 (excluding self-correlation)
    print("\n" + "=" * 60)
    print("Feature Pairs with |r| > 0.5 (sorted by |r| descending)")
    print("=" * 60)

    pairs = []
    n = len(ALL_FEATURES)
    for i in range(n):
        for j in range(i + 1, n):
            r = corr.iloc[i, j]
            if abs(r) > 0.5:
                pairs.append((ALL_FEATURES[i], ALL_FEATURES[j], r))

    pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    print(f"{'Feature 1':<15} {'Feature 2':<15} {'r':>8}")
    print("-" * 40)
    for f1, f2, r in pairs:
        print(f"{f1:<15} {f2:<15} {r:>8.3f}")
    print(f"\nTotal pairs with |r| > 0.5: {len(pairs)}")

    # Max |r| for each non-embedding feature
    print("\n" + "=" * 60)
    print("Max |r| for Each Feature (vs all other features)")
    print("=" * 60)

    print(f"{'Feature':<15} {'Max |r|':>8} {'Most Correlated With':<20}")
    print("-" * 45)
    for feat in non_embed:
        others = corr[feat].drop(feat).abs()
        max_r = others.max()
        max_feat = others.idxmax()
        print(f"{feat:<15} {max_r:>8.3f} {max_feat:<20}")

    # Summary statistics
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)

    # Count pairs at different thresholds (non-embedding only)
    for threshold in [0.3, 0.5, 0.7, 0.9]:
        count = 0
        for i in range(len(non_embed)):
            for j in range(i + 1, len(non_embed)):
                if abs(corr_non_embed.iloc[i, j]) > threshold:
                    count += 1
        total_pairs = len(non_embed) * (len(non_embed) - 1) // 2
        print(f"  |r| > {threshold}: {count}/{total_pairs} pairs among static+met features")

    # Save correlation matrices as CSV for visualization
    output_dir = config.fixed.output_path / 'shap_analysis'
    output_dir.mkdir(exist_ok=True, parents=True)

    corr_static = corr.loc[STATIC_FEATURES, STATIC_FEATURES]
    corr_met = corr.loc[MET_FEATURES, MET_FEATURES]

    corr_static.to_csv(output_dir / 'correlation_static.csv')
    corr_met.to_csv(output_dir / 'correlation_met.csv')
    print(f"\n  Saved correlation matrices to: {output_dir}")


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    output_dir = config.fixed.output_path / 'shap_analysis'

    # Correlation analysis
    print("\n" + "=" * 60)
    print("STEP 1: Correlation Analysis")
    print("=" * 60)
    analyze_correlations()

    # Individual SHAP (84 features)
    print("\n" + "=" * 60)
    print("STEP 2: Individual SHAP Analysis")
    print("=" * 60)
    analyzer = SHAPAnalyzer(config, device)
    analyzer.run_analysis(output_dir)

    # Grouped SHAP (8 groups)
    print("\n" + "=" * 60)
    print("STEP 3: Grouped SHAP Analysis")
    print("=" * 60)
    grouped_analyzer = GroupedSHAPAnalyzer(config, device)
    grouped_analyzer.run_analysis(output_dir)


if __name__ == "__main__":
    main()