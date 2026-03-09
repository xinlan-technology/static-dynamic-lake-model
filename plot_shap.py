"""
SHAP Visualization

Includes:
1. Individual ensemble SHAP heatmap (top 20 features)
2. Correlation heatmaps (static 13x13, met 7x7)
3. Grouped SHAP heatmap (9 physics-based groups)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

# Set font globally
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.size'] = 10

# Constants
ENCODER_TYPES = ['lstm', 'transformer', 'cnn_lstm', 'attention_lstm']

# 11 representative depths (0-30m)
DEPTH_LABELS = ['0.0m', '0.5m', '1.0m', '2.0m', '3.0m', '5.0m', '7.0m', '10.0m', '15.0m', '20.0m', '30.0m']

# Corresponding indices in 47-layer output for ensemble weights
DEPTH_INDICES = [0, 1, 2, 4, 6, 10, 14, 20, 25, 30, 35]

# Feature names (84 total)
STATIC_FEATURES = [
    'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
    'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
    'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
]
MET_FEATURES = ['ShortWave', 'LongWave', 'AirTemp', 'RelHum', 'WindSpeed', 'Rain', 'Snow']
EMBED_FEATURES = [f'Embed-{i+1:02d}' for i in range(64)]
ALL_FEATURES = STATIC_FEATURES + MET_FEATURES + EMBED_FEATURES

# Feature name mapping (original -> display name)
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
for i in range(64):
    FEATURE_DISPLAY_NAMES[f'Embed-{i+1:02d}'] = f'Embed-{i+1:02d}'

# Group names (must match shap_analysis.py PHYSICS_GROUPS)
GROUP_NAMES = [
    'Lake Morphometry', 'Shore Development', 'Watershed & Flow',
    'Location & Terrain', 'Thermal Forcing', 'Wind Mixing',
    'Atmospheric Moisture', 'Satellite Embedding'
]

# Group type mapping for color coding
GROUP_TYPES = {
    'Lake Morphometry': 'static', 'Shore Development': 'static',
    'Watershed & Flow': 'static', 'Location & Terrain': 'static',
    'Thermal Forcing': 'meteorological', 'Wind Mixing': 'meteorological',
    'Atmospheric Moisture': 'meteorological',
    'Satellite Embedding': 'satellite'
}


def get_feature_type(feature_name):
    """Get feature type for color coding."""
    if feature_name in STATIC_FEATURES:
        return 'static'
    elif feature_name in MET_FEATURES:
        return 'meteorological'
    else:
        return 'satellite'


# Color scheme for feature types
COLORS = {
    'static': '#3498db',          # Blue
    'meteorological': '#e74c3c',  # Red
    'satellite': '#2ecc71'        # Green
}


class SHAPVisualizer:
    """Generate SHAP visualizations."""

    def __init__(self, shap_dir: Path, weights_path: Path, output_dir: Path):
        self.shap_dir = Path(shap_dir)
        self.weights_path = Path(weights_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.depth_data = {}
        self.grouped_data = {}
        self.weights = None

    def load_data(self):
        """Load SHAP results and ensemble weights."""
        print("=" * 60)
        print("Loading SHAP Data")
        print("=" * 60)

        for enc in ENCODER_TYPES:
            # Individual SHAP
            depth_path = self.shap_dir / f'shap_depth_{enc}.csv'
            if depth_path.exists():
                self.depth_data[enc] = pd.read_csv(depth_path, index_col=0)
                print(f"  {enc.upper()} individual: loaded ({self.depth_data[enc].shape})")

            # Grouped SHAP
            grouped_path = self.shap_dir / f'shap_grouped_{enc}.csv'
            if grouped_path.exists():
                self.grouped_data[enc] = pd.read_csv(grouped_path, index_col=0)
                print(f"  {enc.upper()} grouped: loaded ({self.grouped_data[enc].shape})")

        # Load ensemble weights
        if self.weights_path.exists():
            weights_df = pd.read_csv(self.weights_path, index_col=0)
            self.weights = weights_df.iloc[DEPTH_INDICES].values  # [11, 4]
            print(f"  Ensemble weights: loaded (shape: {self.weights.shape})")
        else:
            print(f"  Ensemble weights: not found at {self.weights_path}")

    def compute_ensemble_shap(self):
        """Compute weighted ensemble SHAP values (individual features)."""
        print("\n" + "=" * 60)
        print("Computing Ensemble SHAP")
        print("=" * 60)

        if self.weights is None:
            print("  No weights available")
            return None

        depth_matrices = []
        for enc in ENCODER_TYPES:
            if enc in self.depth_data:
                matrix = self.depth_data[enc].reindex(ALL_FEATURES).values
                depth_matrices.append(matrix)

        if len(depth_matrices) == 0:
            return None

        depth_stack = np.stack(depth_matrices)
        n_models, n_features, n_depths = depth_stack.shape

        ensemble_depth = np.zeros((n_features, n_depths))
        for d in range(n_depths):
            for m in range(n_models):
                ensemble_depth[:, d] += self.weights[d, m] * depth_stack[m, :, d]

        df = pd.DataFrame(ensemble_depth, index=ALL_FEATURES, columns=DEPTH_LABELS)
        print(f"  Ensemble SHAP computed: {df.shape}")
        return df

    def compute_ensemble_grouped_shap(self):
        """Compute weighted ensemble grouped SHAP values."""
        print("\n" + "=" * 60)
        print("Computing Ensemble Grouped SHAP")
        print("=" * 60)

        if self.weights is None:
            print("  No weights available")
            return None

        grouped_matrices = []
        for enc in ENCODER_TYPES:
            if enc in self.grouped_data:
                matrix = self.grouped_data[enc].reindex(GROUP_NAMES).values
                grouped_matrices.append(matrix)

        if len(grouped_matrices) == 0:
            print("  No grouped SHAP data found")
            return None

        grouped_stack = np.stack(grouped_matrices)
        n_models, n_groups, n_depths = grouped_stack.shape

        ensemble_grouped = np.zeros((n_groups, n_depths))
        for d in range(n_depths):
            for m in range(n_models):
                ensemble_grouped[:, d] += self.weights[d, m] * grouped_stack[m, :, d]

        df = pd.DataFrame(ensemble_grouped, index=GROUP_NAMES, columns=DEPTH_LABELS)
        print(f"  Ensemble grouped SHAP computed: {df.shape}")
        return df

    def plot_ensemble_heatmap(self, ensemble_depth_df, output_path, top_n=20,
                              figsize=(12, 10)):
        """Plot individual feature ensemble SHAP heatmap."""
        print(f"\n  Plotting top {top_n} features heatmap...")

        df = ensemble_depth_df.copy()
        df['Overall'] = df.mean(axis=1)
        df_sorted = df.sort_values('Overall', ascending=False).head(top_n)

        cols = ['Overall'] + DEPTH_LABELS
        df_plot = df_sorted[cols]

        display_names = [FEATURE_DISPLAY_NAMES.get(f, f) for f in df_plot.index]
        feature_types = [get_feature_type(f) for f in df_plot.index]

        fig, ax = plt.subplots(figsize=figsize)

        colors_cmap = ['#ffffff', '#e6f2ff', '#99ccff', '#4da6ff', '#0066cc', '#003366']
        cmap = LinearSegmentedColormap.from_list('custom_blue', colors_cmap, N=256)

        matrix = df_plot.values
        im = ax.imshow(matrix, aspect='auto', cmap=cmap)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontweight='bold', fontsize=10)
        ax.set_yticks(range(len(display_names)))
        ax.set_yticklabels(display_names, fontweight='bold', fontsize=10)

        ax.axvline(x=0.5, color='black', linewidth=2)

        for i, (label, ftype) in enumerate(zip(ax.get_yticklabels(), feature_types)):
            label.set_color(COLORS[ftype])

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=0.8)
        cbar.set_label('Mean |SHAP| (\u00b0C)', fontweight='bold', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        for i in range(len(display_names)):
            for j in range(len(cols)):
                value = matrix[i, j]
                text_color = 'white' if value > matrix.max() * 0.6 else 'black'
                ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                        color=text_color, fontweight='bold', fontsize=8)

        from matplotlib.patches import Patch
        legend_handles = [
            Patch(facecolor=COLORS['static'], label='Static'),
            Patch(facecolor=COLORS['meteorological'], label='Meteorological'),
            Patch(facecolor=COLORS['satellite'], label='Satellite Embedding')
        ]
        ax.legend(handles=legend_handles, loc='upper right',
                  bbox_to_anchor=(1.0, -0.08), ncol=3, fontsize=9)

        ax.set_xlabel('Depth', fontweight='bold', fontsize=12)
        ax.set_ylabel('Feature', fontweight='bold', fontsize=12)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved: {output_path.name}")

    def plot_grouped_heatmap(self, grouped_df, output_path, figsize=(12, 6)):
        """Plot grouped SHAP heatmap (9 groups x depths)."""
        print(f"\n  Plotting grouped SHAP heatmap...")

        df = grouped_df.copy()
        df['Overall'] = df.mean(axis=1)
        df_sorted = df.sort_values('Overall', ascending=False)

        cols = ['Overall'] + DEPTH_LABELS
        df_plot = df_sorted[cols]
        group_names = list(df_plot.index)
        group_types = [GROUP_TYPES.get(g, 'static') for g in group_names]

        fig, ax = plt.subplots(figsize=figsize)

        colors_cmap = ['#ffffff', '#e6f2ff', '#99ccff', '#4da6ff', '#0066cc', '#003366']
        cmap = LinearSegmentedColormap.from_list('custom_blue', colors_cmap, N=256)

        matrix = df_plot.values
        im = ax.imshow(matrix, aspect='auto', cmap=cmap)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontweight='bold', fontsize=10)
        ax.set_yticks(range(len(group_names)))
        ax.set_yticklabels(group_names, fontweight='bold', fontsize=11)

        ax.axvline(x=0.5, color='black', linewidth=2)

        for i, (label, gtype) in enumerate(zip(ax.get_yticklabels(), group_types)):
            label.set_color(COLORS[gtype])

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=0.8)
        cbar.set_label('Mean |SHAP| (\u00b0C)', fontweight='bold', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        for i in range(len(group_names)):
            for j in range(len(cols)):
                value = matrix[i, j]
                text_color = 'white' if value > matrix.max() * 0.6 else 'black'
                ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                        color=text_color, fontweight='bold', fontsize=9)

        from matplotlib.patches import Patch
        legend_handles = [
            Patch(facecolor=COLORS['static'], label='Static'),
            Patch(facecolor=COLORS['meteorological'], label='Meteorological'),
            Patch(facecolor=COLORS['satellite'], label='Satellite Embedding')
        ]
        ax.legend(handles=legend_handles, loc='upper right',
                  bbox_to_anchor=(1.0, -0.08), ncol=3, fontsize=9)

        ax.set_xlabel('Depth', fontweight='bold', fontsize=12)
        ax.set_ylabel('Feature Group', fontweight='bold', fontsize=12)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved: {output_path.name}")

    def plot_correlation_static(self, output_path, figsize=(7, 6)):
        """Plot static features 13x13 correlation heatmap."""
        print(f"\n  Plotting static correlation heatmap...")

        corr_static_path = self.shap_dir / 'correlation_static.csv'
        if not corr_static_path.exists():
            print("  correlation_static.csv not found. Run: python shap_analysis.py --correlations")
            return

        corr_static = pd.read_csv(corr_static_path, index_col=0)
        static_display = [FEATURE_DISPLAY_NAMES.get(f, f) for f in corr_static.index]

        fig, ax = plt.subplots(figsize=figsize)

        im = ax.imshow(corr_static.values, cmap=plt.cm.RdBu_r, vmin=-1, vmax=1, aspect='equal')
        ax.set_xticks(range(len(static_display)))
        ax.set_xticklabels(static_display, rotation=45, ha='right', fontsize=9, fontweight='bold')
        ax.set_yticks(range(len(static_display)))
        ax.set_yticklabels(static_display, fontsize=9, fontweight='bold')

        # Annotate cells with |r| > 0.5
        for i in range(len(static_display)):
            for j in range(len(static_display)):
                val = corr_static.values[i, j]
                if i != j and abs(val) > 0.5:
                    text_color = 'white' if abs(val) > 0.7 else 'black'
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                            color=text_color, fontsize=7, fontweight='bold')

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=1.0)
        cbar.set_label('Pearson r', fontweight='bold', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved: {output_path.name}")

    def plot_correlation_met(self, output_path, figsize=(7, 6)):
        """Plot meteorological features 7x7 correlation heatmap."""
        print(f"\n  Plotting meteorological correlation heatmap...")

        corr_met_path = self.shap_dir / 'correlation_met.csv'
        if not corr_met_path.exists():
            print("  correlation_met.csv not found. Run: python shap_analysis.py --correlations")
            return

        corr_met = pd.read_csv(corr_met_path, index_col=0)
        met_display = [FEATURE_DISPLAY_NAMES.get(f, f) for f in corr_met.index]

        fig, ax = plt.subplots(figsize=figsize)

        im = ax.imshow(corr_met.values, cmap=plt.cm.RdBu_r, vmin=-1, vmax=1, aspect='equal')
        ax.set_xticks(range(len(met_display)))
        ax.set_xticklabels(met_display, rotation=45, ha='right', fontsize=9, fontweight='bold')
        ax.set_yticks(range(len(met_display)))
        ax.set_yticklabels(met_display, fontsize=9, fontweight='bold')

        # Annotate cells with |r| > 0.3
        for i in range(len(met_display)):
            for j in range(len(met_display)):
                val = corr_met.values[i, j]
                if i != j and abs(val) > 0.3:
                    text_color = 'white' if abs(val) > 0.7 else 'black'
                    ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                            color=text_color, fontsize=8, fontweight='bold')

        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=1.0)
        cbar.set_label('Pearson r', fontweight='bold', fontsize=11)
        cbar.ax.tick_params(labelsize=10)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  Saved: {output_path.name}")

    def run(self):
        """Run visualization pipeline."""
        self.load_data()

        # Correlation heatmaps (two separate figures)
        self.plot_correlation_static(
            output_path=self.output_dir / 'correlation_static.png'
        )
        self.plot_correlation_met(
            output_path=self.output_dir / 'correlation_met.png'
        )

        # Individual feature ensemble SHAP
        ensemble_depth_df = self.compute_ensemble_shap()

        if ensemble_depth_df is not None:
            ensemble_depth_df.to_csv(self.output_dir / 'ensemble_shap_depth.csv')

            overall_imp = ensemble_depth_df.mean(axis=1).sort_values(ascending=False)
            overall_df = pd.DataFrame({
                'feature': overall_imp.index,
                'display_name': [FEATURE_DISPLAY_NAMES.get(f, f) for f in overall_imp.index],
                'importance': overall_imp.values,
                'type': [get_feature_type(f) for f in overall_imp.index]
            })
            overall_df.to_csv(self.output_dir / 'ensemble_shap_overall.csv', index=False)

            self.plot_ensemble_heatmap(
                ensemble_depth_df,
                output_path=self.output_dir / 'ensemble_shap_heatmap.png',
                top_n=20, figsize=(12, 10)
            )

        # Grouped SHAP ensemble heatmap
        ensemble_grouped_df = self.compute_ensemble_grouped_shap()

        if ensemble_grouped_df is not None:
            ensemble_grouped_df.to_csv(self.output_dir / 'ensemble_grouped_shap.csv')

            self.plot_grouped_heatmap(
                ensemble_grouped_df,
                output_path=self.output_dir / 'ensemble_grouped_shap_heatmap.png',
                figsize=(12, 6)
            )

        print(f"\nAll figures saved to: {self.output_dir}")


def main():
    from config import Config
    config = Config()

    shap_dir = config.fixed.output_path / 'shap_analysis'
    weights_path = config.fixed.output_path / 'ensemble_results' / 'learned_weights.csv'
    output_dir = config.fixed.output_path / 'shap_figures'

    visualizer = SHAPVisualizer(shap_dir, weights_path, output_dir)
    visualizer.run()


if __name__ == "__main__":
    main()
