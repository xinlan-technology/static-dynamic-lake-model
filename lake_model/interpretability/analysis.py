"""Pearson correlations of the 84 input features and grouped permutation SHAP values of the four encoders."""

from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch

from lake_model.checkpoints import load_base_models
from lake_model.config import Config, ENCODER_TYPES
from lake_model.data.datasets import load_observation_splits
from lake_model.data.preprocessing import MET_FEATURES
from lake_model.experiment.workflow import step
from lake_model.interpretability.features import (
    ALL_FEATURES, DEPTH_INDICES, PHYSICS_GROUPS, STATIC_FEATURES,
)
from lake_model.io_utils import print_banner, write_csv_atomic, write_npz_atomic

# Seed of the background pool and of the order of the T samples
GROUPED_DATA_SEED = 43
# Permutation p of the encoder at index k of ENCODER_TYPES is seeded with GROUPED_PERMUTATION_SEED + 10000 x k + p
GROUPED_PERMUTATION_SEED = 2000


def _model_inputs(samples, stats=None):
    """Return float32 static [N, 13], met [N, 30, 7] and embedding [N, 64] inputs, normalized when stats are given."""
    arrays = []
    for key, prefix in (('static_features', 'static'), ('met_features', 'met'), ('embedding', 'embedding')):
        values = np.stack([s[key] for s in samples]).astype(np.float32)
        if stats is not None:
            values = ((values - stats[f'{prefix}_mean']) / stats[f'{prefix}_std']).astype(np.float32)
        arrays.append(values)
    return arrays


def build_flat_group_indices(feature_groups=PHYSICS_GROUPS):
    """Map each group to its indices in the flat [287] input: 13 static | 30 days x 7 met (row-major) | 64 embedding.

    feature_groups: groups in the form of PHYSICS_GROUPS; a group may hold inputs of more than one kind.
    """
    groups = OrderedDict()
    for name, spec in feature_groups.items():
        groups[name] = [
            *spec.get('static_idx', []),
            *(13 + d * 7 + v for v in spec.get('met_var', []) for d in range(30)),
            *(223 + i for i in spec.get('embed_idx', [])),
        ]
    return groups


class GroupedSHAPAnalyzer:
    """Permutation SHAP of the feature groups; the inputs of a group (30 days if meteorological) switch together.

    The groups are the 8 of PHYSICS_GROUPS unless feature_groups names others.
    """

    def __init__(self, config: Config, device, splits, feature_groups=PHYSICS_GROUPS):
        self.config = config
        self.device = device
        self.splits = splits
        self.group_indices = build_flat_group_indices(feature_groups)

    def load_models(self):
        """Load the four base models and their shared normalization statistics."""
        print_banner("Loading Base Models")
        self.models, checkpoints = load_base_models(self.config, self.device)
        self.norm_stats = checkpoints[ENCODER_TYPES[0]]['normalization_stats']
        print(f"  Loaded {len(self.models)} models; normalization statistics from {ENCODER_TYPES[0].upper()}")

    def prepare_data(self):
        """Normalize and flatten the R-fit (train) and T (test) samples to [N, 287]."""
        print_banner("Preparing Data")
        train, test = self.splits['train'], self.splits['test']

        def flatten(samples):
            static, met, embed = _model_inputs(samples, self.norm_stats)
            return np.hstack([static, met.reshape(len(static), -1), embed])

        self.train_flat, self.test_flat = flatten(train), flatten(test)
        self.test_mask = np.stack([s['temp_mask'] for s in test])
        self.test_site_ids = np.array([s['site_id'] for s in test])
        self.n_train = len(train)
        self.n_test = len(test)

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

    def compute_grouped_shap(self, model, test_flat, bg_flat, random_seed, n_permutations=500):
        """Return SHAP values [n_samples, n_groups, 11 depths], averaged over n_permutations random group orders.

        A permutation starts from one background sample and replaces its groups by the test inputs one at a time;
        each replacement adds the change in prediction to that group.
        """
        n_groups = len(self.group_indices)
        n_samples = len(test_flat)
        group_keys = list(self.group_indices.keys())
        n_depths = len(DEPTH_INDICES)

        shap_values = np.zeros((n_samples, n_groups, n_depths))

        for p in range(n_permutations):
            rng = np.random.default_rng(int(random_seed) + p)
            # The 8-group order and the background index come first under every grouping,
            # so permutation p uses the same background sample in all groupings
            perm = rng.permutation(len(PHYSICS_GROUPS))
            bg = bg_flat[rng.integers(len(bg_flat))]
            if n_groups != len(PHYSICS_GROUPS):
                perm = rng.permutation(n_groups)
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

    def run_analysis(self, output_dir: Path, n_background=100, n_permutations=500):
        """Compute and save the grouped SHAP values of the four encoders for the T samples.

        The background pool is n_background R-fit samples (all if fewer); the T samples are saved in a seeded order.
        """
        self.load_models()
        self.prepare_data()

        n_bg = min(n_background, self.n_train)

        data_rng = np.random.default_rng(GROUPED_DATA_SEED)
        bg_idx = data_rng.choice(self.n_train, n_bg, replace=False)
        test_idx = data_rng.choice(self.n_test, self.n_test, replace=False)

        bg_flat = self.train_flat[bg_idx]
        test_flat = self.test_flat[test_idx]
        test_mask = self.test_mask[test_idx]

        # cuDNN is off for the SHAP passes; with it, other GPU kernels run, which can change the values slightly
        cudnn_enabled = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        try:
            for enc_type, model in self.models.items():
                print(f"\n  {enc_type.upper()}...")

                permutation_seed = (
                    GROUPED_PERMUTATION_SEED
                    + ENCODER_TYPES.index(enc_type) * 10000
                )
                sv = self.compute_grouped_shap(model, test_flat, bg_flat, permutation_seed, n_permutations)
                write_npz_atomic(
                    output_dir / f'shap_grouped_samples_{enc_type}.npz',
                    values=sv,
                    test_indices=test_idx,
                    test_mask=test_mask,
                    site_ids=self.test_site_ids[test_idx],
                )
                print(f"    Saved: shap_grouped_samples_{enc_type}.npz")
        finally:
            torch.backends.cudnn.enabled = cudnn_enabled

        print(f"\nGrouped SHAP results saved to: {output_dir}")


def analyze_correlations(splits, output_dir):
    """Save the Pearson correlations of the 84 unnormalized inputs over all observation samples (met: 30-day means)."""
    print_banner("Correlation Analysis")
    all_samples = [sample for samples in splits.values() for sample in samples]
    print(f"  Total samples: {len(all_samples)}")

    static, met, embed = _model_inputs(all_samples)
    df = pd.DataFrame(np.hstack([static, met.mean(axis=1), embed]), columns=ALL_FEATURES)
    corr = df.corr()

    write_csv_atomic(corr, output_dir / 'correlation_features.csv', index=True)
    write_csv_atomic(corr.loc[STATIC_FEATURES, STATIC_FEATURES], output_dir / 'correlation_static.csv', index=True)
    write_csv_atomic(corr.loc[MET_FEATURES, MET_FEATURES], output_dir / 'correlation_met.csv', index=True)
    print(f"\n  Saved correlation matrices to: {output_dir}")


def main():
    config = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    output_dir = config.fixed.output_path / 'shap_analysis'
    _, splits = load_observation_splits(config)
    analyze_correlations(splits, output_dir)

    print_banner("Grouped SHAP Analysis")
    GroupedSHAPAnalyzer(config, device, splits).run_analysis(output_dir)


if __name__ == "__main__":
    with step(Config()):
        main()
