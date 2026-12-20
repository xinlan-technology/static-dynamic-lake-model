"""Model-comparison figures: sample counts, ensemble weights and RMSE by depth; site RMSE against lake attributes."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from lake_model.config import ENCODER_TYPES
from lake_model.io_utils import print_banner
from lake_model.plot_style import (CANDIDATE_LABELS, LAKE_ATTRIBUTE_LABELS, MODEL_STYLES, PALETTE,
                                   apply_style, save_figure)


REPRESENTATIVE_DEPTHS = (0, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70)  # m; the figures use the nearest grid layers
# (split, marker, label, color) of each subset in the sample-count figure
SPLIT_STYLES = (
    ('train', 'o', 'R fit', PALETTE['blue']), ('early_stop', 'x', 'R stop', PALETTE['orange']),
    ('selection', 'd', 'S', PALETTE['purple']), ('val', 's', 'C', PALETTE['green']),
    ('test', '^', 'T', PALETTE['vermillion']),
)

apply_style()


def get_representative_depth_indices(depth_grid):
    """Return the grid indices nearest to REPRESENTATIVE_DEPTHS, without repeats, and their depths."""
    indices = []
    for target in REPRESENTATIVE_DEPTHS:
        idx = np.argmin(np.abs(depth_grid - target))
        if idx not in indices:
            indices.append(idx)
    return indices, depth_grid[indices]


def format_depth_axis(ax, y_positions, depth_labels, x_label, legend_size):
    """Apply the shared layout used by depth-profile figures."""
    ax.set_yticks(y_positions)
    ax.set_yticklabels(depth_labels)
    ax.invert_yaxis()
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.spines['top'].set_visible(True)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel(x_label)
    ax.set_ylabel('Depth')
    # Below the axes: a legend inside the frame would cover the deepest rows
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.04), fontsize=legend_size,
              ncol=2, frameon=False)
    ax.grid(True, axis='x')


class PerformancePlotter:
    """Generate performance figures from evaluated arrays and tables."""

    def __init__(self, artifacts):
        self.depth_grid = artifacts.depth_grid
        self.sample_counts = artifacts.sample_counts
        self.test_lake_counts = artifacts.test_lake_counts
        self.learned_weights = artifacts.learned_weights
        self.rmse_by_depth = artifacts.rmse_by_depth
        self.site_rmse = artifacts.site_rmse
        self.selected_label = CANDIDATE_LABELS[artifacts.selected_candidate]

    def _depth_profile_axes(self, width=4):
        """Return a depth-profile figure, representative indices, y positions and labels."""
        fig, ax = plt.subplots(figsize=(width, 5.5))
        rep_indices, rep_depths = get_representative_depth_indices(self.depth_grid)
        depth_labels = [f'{depth:.1f}m' for depth in rep_depths]
        return fig, ax, rep_indices, np.arange(len(rep_indices)), depth_labels

    def plot_sample_distribution(self, output_path):
        """Plot the number of samples observed at each representative depth in R fit, R stop, S, C and T."""
        fig, ax, rep_indices, y_positions, depth_labels = self._depth_profile_axes()
        for split, marker, label, color in SPLIT_STYLES:
            ax.plot(
                [self.sample_counts[split][idx] for idx in rep_indices],
                y_positions,
                marker=marker,
                label=label,
                color=color,
                linewidth=1.5,
                markersize=6,
            )
        format_depth_axis(ax, y_positions, depth_labels, 'Sample count', legend_size=9)
        save_figure(fig, output_path)

    def plot_ensemble_weights(self, output_path):
        """Plot the ensemble weights at the representative depths, or as bars if all depths have the same weights."""
        if np.allclose(self.learned_weights, self.learned_weights[0]):
            fig, ax = plt.subplots(figsize=(5, 3.5))
            names = [MODEL_STYLES[name][2] for name in ENCODER_TYPES]
            ax.bar(names, self.learned_weights[0], color=[MODEL_STYLES[name][0] for name in ENCODER_TYPES])
            ax.set(ylabel='Weight', ylim=(0, 1))
            ax.tick_params(axis='x', labelsize=8)
            save_figure(fig, output_path)
            return
        fig, ax, rep_indices, y_positions, depth_labels = self._depth_profile_axes()
        weights = self.learned_weights[rep_indices, :]
        for model_idx, encoder_type in enumerate(ENCODER_TYPES):
            color, marker, label = MODEL_STYLES[encoder_type]
            ax.plot(
                weights[:, model_idx],
                y_positions,
                marker=marker,
                label=label,
                color=color,
                linewidth=1.5,
                markersize=6,
            )
        format_depth_axis(ax, y_positions, depth_labels, 'Weight', legend_size=8)
        save_figure(fig, output_path)

    def plot_depth_rmse(self, output_path):
        """Plot the pooled RMSE on T at the representative depths observed in T, for the encoders and the ensemble."""
        # Wider than the other depth panels: the '(n=...)' depth labels need the room
        fig, ax, rep_indices, _, _ = self._depth_profile_axes(width=4.4)
        rep_indices = [idx for idx in rep_indices if self.sample_counts['test'][idx] > 0]
        y_positions = np.arange(len(rep_indices))
        depth_labels = [f'{self.depth_grid[idx]:g}m (n={int(self.test_lake_counts[idx])})' for idx in rep_indices]
        # If one base model has all the weight, the ensemble curve coincides with it: dash and relabel it
        duplicate_of = next(
            (MODEL_STYLES[key][2] for i, key in enumerate(ENCODER_TYPES)
             if np.array_equal(self.learned_weights,
                               np.tile(np.eye(len(ENCODER_TYPES))[i], (len(self.depth_grid), 1)))),
            None,
        )
        for model_key in (*ENCODER_TYPES, 'ensemble'):
            rmse = self.rmse_by_depth[model_key][rep_indices]
            color, marker, label = MODEL_STYLES[model_key]
            linestyle = '-'
            if model_key == 'ensemble':
                label = self.selected_label
                if duplicate_of is not None:
                    label = f'{label} (= {duplicate_of})'
                    linestyle = '--'
            ax.plot(
                rmse,
                y_positions,
                marker=marker,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=2.4 if model_key == 'ensemble' else 1.4,
                markersize=8 if model_key == 'ensemble' else 5,
            )
        format_depth_axis(ax, y_positions, depth_labels, 'RMSE (°C)', legend_size=8)
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        save_figure(fig, output_path)

    def plot_site_scatter(
        self,
        x_col,
        x_label,
        color,
        output_path,
        y_range,
        x_log,
    ):
        """Plot selected-ensemble site RMSE against one lake attribute."""
        fig, ax = plt.subplots(figsize=(3.5, 3))
        x_data = self.site_rmse[x_col].values
        y_data = self.site_rmse['rmse'].values
        valid_mask = ~(np.isnan(x_data) | np.isnan(y_data))
        x_data = x_data[valid_mask]
        y_data = y_data[valid_mask]

        if x_log:
            positive_mask = x_data > 0
            x_data = x_data[positive_mask]
            y_data = y_data[positive_mask]
            x_plot = np.log10(x_data)
            x_label_full = f'{x_label} (log)'
        else:
            x_plot = x_data
            x_label_full = x_label

        ax.scatter(
            x_plot,
            y_data,
            c=color,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5,
            s=50,
        )
        ax.set_xlabel(x_label_full)
        ax.set_ylabel('Site RMSE (°C)')
        ax.set_ylim(y_range)
        ax.grid(True)

        save_figure(fig, output_path)

    def generate_all_figures(self, output_dir):
        """Generate every performance figure in the output directory."""
        print_banner('Generating Performance Figures')
        self.plot_sample_distribution(output_dir / 'sample_distribution.png')
        self.plot_ensemble_weights(output_dir / 'ensemble_weights.png')
        self.plot_depth_rmse(output_dir / 'depth_rmse.png')

        print_banner('Generating Site RMSE Scatter Plots')
        y_range = (0, max(1.0, float(self.site_rmse['rmse'].max()) * 1.05))

        for column, (label, color, use_log) in LAKE_ATTRIBUTE_LABELS.items():
            name = 'latitude' if column == 'Pour_lat' else column.lower()
            self.plot_site_scatter(
                column,
                label,
                color,
                output_dir / f'scatter_{name}.png',
                y_range,
                x_log=use_log,
            )

        print(f"\nAll figures saved to: {output_dir}")
