"""Ensemble grouped SHAP values (shap_analysis/ensemble_grouped_shap.csv), and the correlation and SHAP heatmaps."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from lake_model.checkpoints import load_selected_ensemble
from lake_model.config import Config, ENCODER_TYPES
from lake_model.experiment.workflow import step
from lake_model.interpretability.features import (
    DEPTH_INDICES, DEPTH_LABELS, GROUP_NAMES, PHYSICS_GROUPS, masked_mean_abs,
)
from lake_model.io_utils import print_banner, write_csv_atomic
from lake_model.plot_style import (PALETTE, annotation_color, apply_style, close_frame,
                                   figure_directory, save_figure)

apply_style()

FEATURE_DISPLAY_NAMES = {
    'Lake_type': 'Lake Type', 'Lake_area': 'Surface Area',
    'Shore_len': 'Shoreline', 'Shore_dev': 'Shore Dev.',
    'Vol_total': 'Volume', 'Depth_avg': 'Mean Depth',
    'Dis_avg': 'Discharge', 'Res_time': 'Res. Time',
    'Elevation': 'Elevation', 'Slope_100': 'Slope',
    'Wshd_area': 'Watershed', 'Pour_long': 'Longitude',
    'Pour_lat': 'Latitude',
    'ShortWave': 'SW Radiation', 'LongWave': 'LW Radiation',
    'AirTemp': 'Air Temp.', 'RelHum': 'Rel. Humidity',
    'WindSpeed': 'Wind Speed', 'Rain': 'Rainfall', 'Snow': 'Snowfall',
}

# Feature type of each group, from the kind of indices it holds
GROUP_TYPES = {
    name: {'static_idx': 'static', 'met_var': 'meteorological', 'embed_idx': 'satellite'}[kind]
    for name, spec in PHYSICS_GROUPS.items() for kind in spec
}

COLORS = {
    'static': PALETTE['blue'],
    'meteorological': PALETTE['vermillion'],
    'satellite': PALETTE['green'],
}

IMPORTANCE_CMAP = LinearSegmentedColormap.from_list(
    'custom_blue', ['#ffffff', '#e6f2ff', '#99ccff', '#4da6ff', '#0066cc', '#003366'], N=256
)


class SHAPVisualizer:
    """Weight the grouped SHAP values of the encoders by the ensemble weights; write the table and plot the heatmaps."""

    def __init__(self, shap_dir: Path, weights, output_dir: Path, group_names=GROUP_NAMES):
        """weights: ensemble weights [47 depths, encoders]; output_dir: folder of the figures.

        group_names: the groups of the SHAP values in shap_dir, in their order; the SHAP heatmap needs GROUP_NAMES.
        """
        self.shap_dir = shap_dir
        # [11 SHAP depths, encoders]
        self.weights = np.asarray(weights, dtype=float)[DEPTH_INDICES]
        self.output_dir = output_dir
        self.group_names = list(group_names)
        self.samples = {}

    def load_data(self):
        """Load the per-sample grouped SHAP values of the four encoders; all must hold the same T samples."""
        print_banner("Loading SHAP Data")
        for enc in ENCODER_TYPES:
            with np.load(self.shap_dir / f'shap_grouped_samples_{enc}.npz', allow_pickle=False) as saved:
                samples = self.samples[enc] = dict(saved)
            first = self.samples[ENCODER_TYPES[0]]
            shape = (len(first['test_indices']), len(self.group_names), len(DEPTH_INDICES))
            aligned = all(np.array_equal(samples[key], first[key]) for key in ('test_indices', 'test_mask', 'site_ids'))
            if not aligned or samples['values'].shape != shape or not np.isfinite(samples['values']).all():
                raise ValueError(f"shap_grouped_samples_{enc}.npz needs finite values of shape {shape} "
                                 f"and the test samples of {ENCODER_TYPES[0]}")
            print(f"  {enc.upper()}: loaded {samples['values'].shape}")

    def compute_ensemble_grouped_shap(self):
        """Return the mean |ensemble grouped SHAP| [groups, 11 depths] over the T samples observed at each depth.

        FixedWeightPredictor is linear without bias, so a sample's ensemble
        attribution at depth d is sum_m w[d, m] * SHAP_m.
        """
        print_banner("Computing Ensemble Grouped SHAP")
        stack = np.stack([self.samples[enc]['values'] for enc in ENCODER_TYPES])
        combined = np.einsum('dm,mnfd->nfd', self.weights, stack)
        importance = masked_mean_abs(combined, self.samples[ENCODER_TYPES[0]]['test_mask'])
        df = pd.DataFrame(importance, index=self.group_names, columns=DEPTH_LABELS)
        print(f"  Ensemble grouped SHAP computed: {df.shape}")
        return df

    def plot_grouped_heatmap(self, grouped_df, output_path):
        """Plot groups sorted by their unweighted mean over the 11 depths, shown as an Overall column."""
        print("\n  Plotting grouped SHAP heatmap...")
        table = grouped_df.assign(Overall=grouped_df.mean(axis=1)).sort_values('Overall', ascending=False)
        cols = ['Overall'] + DEPTH_LABELS
        matrix = table[cols].values

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(matrix, aspect='auto', cmap=IMPORTANCE_CMAP)
        ax.grid(False)
        close_frame(ax)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=10)
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels(table.index, fontsize=11)
        ax.axvline(x=0.5, color='black', linewidth=2)
        for label, name in zip(ax.get_yticklabels(), table.index):
            label.set_color(COLORS[GROUP_TYPES[name]])

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=0.8)
        cbar.set_label('Mean |SHAP| (°C)', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            text_color = annotation_color(im.cmap(im.norm(value)))
            ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                    color=text_color, fontsize=9)

        legend_handles = [
            Patch(facecolor=COLORS['static'], label='Static'),
            Patch(facecolor=COLORS['meteorological'], label='Meteorological'),
            Patch(facecolor=COLORS['satellite'], label='Satellite Embedding')
        ]
        ax.legend(handles=legend_handles, loc='upper right',
                  bbox_to_anchor=(1.0, -0.08), ncol=3, fontsize=9)

        ax.set_xlabel('Depth', fontsize=12)
        ax.set_ylabel('Feature Group', fontsize=12)
        save_figure(fig, output_path, facecolor='white')

    def plot_correlation(self, kind, threshold, value_size):
        """Plot correlation_<kind>.csv, annotating off-diagonal cells with |r| > threshold."""
        print(f"\n  Plotting {kind} correlation heatmap...")

        corr = pd.read_csv(self.shap_dir / f'correlation_{kind}.csv', index_col=0)
        names = [FEATURE_DISPLAY_NAMES.get(f, f) for f in corr.index]
        values = corr.values

        fig, ax = plt.subplots(figsize=(7, 6))

        im = ax.imshow(values, cmap=plt.cm.RdBu_r, vmin=-1, vmax=1, aspect='equal')
        ax.grid(False)
        close_frame(ax)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)

        for i, j in np.ndindex(values.shape):
            val = values[i, j]
            if i != j and abs(val) > threshold:
                text_color = annotation_color(im.cmap(im.norm(val)))
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        color=text_color, fontsize=value_size)

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=1.0)
        cbar.set_label('Pearson r', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        save_figure(fig, self.output_dir / f'correlation_{kind}.png', facecolor='white')

    def run(self):
        """Write the two correlation heatmaps, the ensemble grouped SHAP table and its heatmap."""
        self.load_data()

        self.plot_correlation('static', threshold=0.5, value_size=7)
        self.plot_correlation('met', threshold=0.3, value_size=8)

        ensemble_grouped_df = self.compute_ensemble_grouped_shap()
        write_csv_atomic(ensemble_grouped_df, self.shap_dir / 'ensemble_grouped_shap.csv', index=True)
        self.plot_grouped_heatmap(ensemble_grouped_df, self.output_dir / 'ensemble_grouped_shap_heatmap.png')

        print(f"\nAll figures saved to: {self.output_dir}")


def main():
    config = Config()
    output_path = config.fixed.output_path

    _, ensemble = load_selected_ensemble(config)
    if not np.allclose(
        np.asarray(ensemble['depth_grid'])[DEPTH_INDICES],
        [float(label[:-1]) for label in DEPTH_LABELS],
        atol=1e-8,
    ):
        raise ValueError("Ensemble depth grid does not match the SHAP depth grid")

    SHAPVisualizer(
        output_path / 'shap_analysis',
        ensemble['learned_weights'],
        figure_directory(output_path, 'interpretability'),
    ).run()


if __name__ == "__main__":
    with step(Config()):
        main()
