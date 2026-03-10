"""
Visualization for Lake Temperature Simulation Results

Generates three types of figures:
1. Thermal stratification heatmap (Air Temp + 15 depths × 26 weeks)
2. Spatial temperature maps (July × 4 depths, separate files)
. Temperature difference scatter plots (6 separate files)

Output files:
- thermal_stratification_heatmap.png
- spatial_july_0m_nXXX.png, spatial_july_5m_nXXX.png, ..., spatial_july_20m_nXXX.png
- delta_t_vs_depthavg.png, delta_t_vs_lakearea.png, ..., delta_t_vs_voltotal.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import contextily as ctx
from pathlib import Path
from typing import Dict, List, Tuple

from config import Config
from data_loader import MultiStateDataLoader
from preprocessor import NLDASProcessor

# Set font style
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.size'] = 10

# 15 representative depths for heatmap (0-70m)
HEATMAP_DEPTHS = [0, 1, 2, 3, 5, 7, 10, 15, 20, 26, 30, 40, 50, 60, 70]

# 4 depths for spatial maps (excluding 30m and 50m due to limited lake count)
SPATIAL_DEPTHS = [0, 5, 10, 20]

# Unified colorbar range for spatial maps
SPATIAL_VMIN = 8
SPATIAL_VMAX = 28

# Scatter plot configurations: (column, label, color, use_log)
SCATTER_CONFIGS = [
    ('Depth_avg', 'Average Depth (m)', '#2ecc71', False),      # green
    ('Lake_area', 'Lake Area (km²)', '#e67e22', True),         # orange, log
    ('Elevation', 'Elevation (m)', '#9b59b6', False),          # purple
    ('Pour_lat', 'Latitude (°N)', '#3498db', False),           # blue
    ('Res_time', 'Residence Time (days)', '#1abc9c', True),    # teal, log
    ('Vol_total', 'Volume (km³)', '#e74c3c', True),            # red, log
]


class SimulationVisualizer:
    """Visualize simulation results"""
    
    def __init__(self, simulation_dir: Path, config, output_dir: Path):
        """
        Initialize visualizer
        
        Args:
            simulation_dir: Directory containing simulation results
            config: Configuration object
            output_dir: Output directory for figures
        """
        self.simulation_dir = Path(simulation_dir)
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Data containers
        self.daily_mean = None
        self.monthly_spatial = None
        self.metadata = None
        self.full_metadata = None
        self.lake_depth_info = None
        self.met_data = None
        self.depth_grid = None
        self.full_results = None
    
    def load_data(self):
        """Load simulation results and metadata"""
        print("="*60)
        print("Loading Data")
        print("="*60)
        
        # Load depth grid
        depth_grid_path = self.simulation_dir / 'depth_grid.npy'
        if depth_grid_path.exists():
            self.depth_grid = np.load(depth_grid_path)
            print(f"  Depth grid: {len(self.depth_grid)} layers ({self.depth_grid[0]:.1f}m - {self.depth_grid[-1]:.1f}m)")
        else:
            raise FileNotFoundError("depth_grid.npy not found")
        
        # Load daily mean temperatures
        daily_path = self.simulation_dir / 'daily_mean.csv'
        self.daily_mean = pd.read_csv(daily_path)
        self.daily_mean['date'] = pd.to_datetime(self.daily_mean['date'])
        print(f"  Daily mean: {len(self.daily_mean)} records")
        
        # Load monthly spatial data
        monthly_path = self.simulation_dir / 'monthly_spatial.csv'
        self.monthly_spatial = pd.read_csv(monthly_path)
        print(f"  Monthly spatial: {len(self.monthly_spatial)} records")
        
        # Load lake metadata (for coordinates)
        meta_path = self.simulation_dir / 'lake_metadata.csv'
        self.metadata = pd.read_csv(meta_path)
        self.metadata['site_id'] = self.metadata['site_id'].astype(str)
        print(f"  Lakes: {len(self.metadata)}")
        
        # Load full results (for gradient calculation)
        full_path = self.simulation_dir / 'simulation_results.csv'
        if full_path.exists():
            self.full_results = pd.read_csv(full_path)
            self.full_results['site_id'] = self.full_results['site_id'].astype(str)
            print(f"  Full results: {len(self.full_results)} records")
        
        # Load full metadata for scatter plots (need more columns)
        loader = MultiStateDataLoader(self.config)
        full_data = loader.load_all_data()
        self.full_metadata = full_data['metadata']
        self.full_metadata['site_id'] = self.full_metadata['site_id'].astype(str)
        self.lake_depth_info = full_data['lake_depth_info']
        print(f"  Lake depth info: {len(self.lake_depth_info)} lakes")
    
    def load_meteorological_data(self):
        """Load meteorological data for air temperature"""
        print("\n" + "="*60)
        print("Loading Meteorological Data")
        print("="*60)
        
        # Load data
        loader = MultiStateDataLoader(self.config)
        data = loader.load_all_data()
        
        # Setup preprocessor
        preprocessor = NLDASProcessor(self.config, data['metadata'])
        preprocessor.build_site_mapping(data['common_lakes'])
        
        common_lakes = list(data['common_lakes'])
        print(f"  Common lakes: {len(common_lakes)}")
        
        # Generate all dates (May-Oct, 2017-2021)
        all_dates = []
        for year in range(2017, 2022):
            for month in [5, 6, 7, 8, 9, 10]:
                start_date = pd.Timestamp(year=year, month=month, day=1)
                if month == 12:
                    end_date = pd.Timestamp(year=year+1, month=1, day=1) - pd.Timedelta(days=1)
                else:
                    end_date = pd.Timestamp(year=year, month=month+1, day=1) - pd.Timedelta(days=1)
                month_dates = pd.date_range(start=start_date, end=end_date, freq='D')
                all_dates.extend(month_dates.tolist())
        
        print(f"  Total dates: {len(all_dates)}")
        
        # Use all lakes for met data collection
        sample_lakes = common_lakes
        
        # Collect air temperature data
        met_records = []
        
        print(f"  Collecting air temperature from {len(sample_lakes)} lakes...")
        
        for site_id in sample_lakes:
            for date in all_dates:
                met_features = preprocessor.get_features_for_date(site_id, date)
                if met_features is not None:
                    # met_features is [30, 7] - take the last day
                    # AirTemp is column index 2
                    current_day_met = met_features[-1, :]
                    met_records.append({
                        'date': date,
                        'AirTemp': current_day_met[2]
                    })
        
        if len(met_records) == 0:
            print("  Warning: No meteorological data collected!")
            return
        
        met_df = pd.DataFrame(met_records)
        
        # Aggregate by date
        self.met_data = met_df.groupby('date')['AirTemp'].mean().reset_index()
        self.met_data['year'] = self.met_data['date'].dt.year
        self.met_data['month'] = self.met_data['date'].dt.month
        
        print(f"  Air temperature records: {len(self.met_data)}")
    
    def _find_depth_col(self, target_depth: float) -> Tuple[str, float]:
        """Find column name and actual depth for target depth"""
        idx = np.argmin(np.abs(self.depth_grid - target_depth))
        actual_depth = self.depth_grid[idx]
        col_name = f'temp_{actual_depth:.2f}m'
        return col_name, actual_depth
    
    def plot_thermal_heatmap(self):
        """
        Generate thermal stratification heatmap
        - X axis: 26 weeks (May-Oct)
        - Y axis: Air + 15 depths
        - Color: Temperature (5-28°C)
        - Data: 5-year mean
        """
        print("\n" + "="*60)
        print("Generating Thermal Stratification Heatmap")
        print("="*60)
        
        if self.met_data is None:
            print("  Warning: No met data, skipping heatmap")
            return
        
        # Get depth columns
        depth_cols = []
        valid_depths = []
        for depth in HEATMAP_DEPTHS:
            col, actual = self._find_depth_col(depth)
            if col in self.daily_mean.columns:
                depth_cols.append(col)
                valid_depths.append(actual)
        
        print(f"  Valid depths: {len(valid_depths)}/{len(HEATMAP_DEPTHS)}")
        
        # Prepare data: compute weekly averages across years
        daily_data = self.daily_mean.copy()
        daily_data['doy'] = daily_data['date'].dt.dayofyear
        daily_data = daily_data[(daily_data['month'] >= 5) & (daily_data['month'] <= 10)]
        
        # Create week number (1-26)
        min_doy = daily_data['doy'].min()
        daily_data['week'] = ((daily_data['doy'] - min_doy) // 7).clip(0, 25) + 1
        
        # Average by week (across all years)
        weekly_temps = daily_data.groupby('week')[depth_cols].mean()
        
        # Same for air temperature
        met_daily = self.met_data.copy()
        met_daily['doy'] = met_daily['date'].dt.dayofyear
        met_daily = met_daily[(met_daily['month'] >= 5) & (met_daily['month'] <= 10)]
        met_daily['week'] = ((met_daily['doy'] - min_doy) // 7).clip(0, 25) + 1
        weekly_air = met_daily.groupby('week')['AirTemp'].mean()
        
        # Build matrix: [n_rows, 26 weeks]
        n_weeks = 26
        n_rows = 1 + len(depth_cols)
        temp_matrix = np.full((n_rows, n_weeks), np.nan)
        
        # Fill air temperature (row 0)
        for week in range(1, n_weeks + 1):
            if week in weekly_air.index:
                temp_matrix[0, week-1] = weekly_air[week]
        
        # Fill water temperatures
        for i, col in enumerate(depth_cols):
            for week in range(1, n_weeks + 1):
                if week in weekly_temps.index and col in weekly_temps.columns:
                    temp_matrix[i+1, week-1] = weekly_temps.loc[week, col]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot heatmap (no separator line between Air and water)
        im = ax.imshow(temp_matrix, aspect='auto', cmap='RdYlBu_r', vmin=5, vmax=28)
        
        # Y-axis labels
        y_labels = ['Air'] + [f'{d:.0f}' for d in valid_depths]
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels, fontweight='bold')
        ax.set_ylabel('Depth (m)', fontweight='bold', fontsize=12)
        
        # X-axis labels (month starts)
        month_ticks = [0, 4, 9, 13, 17, 22]
        ax.set_xticks(month_ticks)
        ax.set_xticklabels(['May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct'], fontweight='bold')
        ax.set_xlabel('Month', fontweight='bold', fontsize=12)
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Temperature (°C)', fontweight='bold', fontsize=11)
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight('bold')
        
        plt.tight_layout()
        
        output_path = self.output_dir / 'thermal_stratification_heatmap.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  Saved: {output_path.name}")
    
    def plot_spatial_maps(self):
        """
        Generate 4 spatial temperature maps for July
        - Separate files for each depth (no title in figure)
        - Unified colorbar: 8-28°C
        - Fixed extent based on all lakes
        - 5-year average
        """
        print("\n" + "="*60)
        print("Generating Spatial Temperature Maps (July)")
        print("="*60)
        
        # Get July data averaged across years
        july_data = self.monthly_spatial[self.monthly_spatial['month'] == 7].copy()
        july_mean = july_data.groupby('site_id').mean(numeric_only=True).reset_index()
        july_mean['site_id'] = july_mean['site_id'].astype(str)
        
        # Merge with coordinates
        plot_data = july_mean.merge(self.metadata, on='site_id', how='inner')
        
        if len(plot_data) == 0:
            print("  Warning: No July data, skipping spatial maps")
            return
        
        # Create GeoDataFrame with all lakes
        gdf = gpd.GeoDataFrame(
            plot_data,
            geometry=gpd.points_from_xy(plot_data['Pour_long'], plot_data['Pour_lat']),
            crs='EPSG:4326'
        )
        gdf = gdf.to_crs(epsg=3857)
        
        # Get fixed extent based on ALL lakes (not just those with valid data at each depth)
        x_min, x_max = gdf.geometry.x.min(), gdf.geometry.x.max()
        y_min, y_max = gdf.geometry.y.min(), gdf.geometry.y.max()
        x_pad = (x_max - x_min) * 0.05
        y_pad = (y_max - y_min) * 0.05
        xlim = (x_min - x_pad, x_max + x_pad)
        ylim = (y_min - y_pad, y_max + y_pad)
        
        print(f"  Unified color range: {SPATIAL_VMIN}°C - {SPATIAL_VMAX}°C")
        print(f"  Total lakes for extent: {len(gdf)}")
        
        # Generate 4 maps (0m, 5m, 10m, 20m)
        for target_depth in SPATIAL_DEPTHS:
            col_name, actual_depth = self._find_depth_col(target_depth)
            
            if col_name not in gdf.columns:
                print(f"  Skipping {target_depth}m: column not found")
                continue
            
            # Filter valid data for this depth
            valid_gdf = gdf[~gdf[col_name].isna()].copy()
            
            if len(valid_gdf) == 0:
                print(f"  Skipping {target_depth}m: no valid data")
                continue
            
            fig, ax = plt.subplots(figsize=(8, 6))
            
            # Scatter plot
            scatter = ax.scatter(
                valid_gdf.geometry.x,
                valid_gdf.geometry.y,
                c=valid_gdf[col_name],
                s=20,
                cmap='RdYlBu_r',
                vmin=SPATIAL_VMIN,
                vmax=SPATIAL_VMAX,
                alpha=0.8,
                edgecolors='none'
            )
            
            # Add basemap
            try:
                ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=6)
            except Exception:
                ax.set_facecolor('#f0f0f0')
            
            # Set fixed extent (same for all depths)
            ax.set_xlim(xlim)
            y_crop = (ylim[1] - ylim[0]) * 0.08
            ax.set_ylim(ylim[0] + y_crop, ylim[1])
            
            ax.set_xticks([])
            ax.set_yticks([])
            
            # Border
            for spine in ax.spines.values():
                spine.set_linewidth(1.0)
                spine.set_color('black')
            
            # Colorbar
            cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
            cbar.set_label('Temperature (°C)', fontweight='bold')
            for label in cbar.ax.get_yticklabels():
                label.set_fontweight('bold')
            
            # No title (depth info will be in filename)
            
            plt.tight_layout()
            
            # Save with depth info in filename
            output_path = self.output_dir / f'spatial_july_{target_depth}m_n{len(valid_gdf)}.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"  Saved: {output_path.name} ({len(valid_gdf)} lakes)")
    
    def _select_representative_lakes(self):
        """
        Select 4 representative lakes by depth category

        Returns:
            List of (site_id, max_depth, label) tuples
        """
        if self.full_results is None:
            return []

        lake_depths = self.full_results.groupby('site_id')['max_depth'].first().reset_index()
        lake_depths = lake_depths.sort_values('max_depth')

        bins = [0, 5, 15, 30, np.inf]
        labels_cat = ['Shallow (<5m)', 'Medium-Shallow (5-15m)',
                      'Medium-Deep (15-30m)', 'Deep (>30m)']
        lake_depths['category'] = pd.cut(lake_depths['max_depth'], bins=bins, labels=labels_cat)

        selected = []
        for cat in labels_cat:
            group = lake_depths[lake_depths['category'] == cat]
            if len(group) == 0:
                continue
            median_depth = group['max_depth'].median()
            idx = (group['max_depth'] - median_depth).abs().idxmin()
            row = group.loc[idx]
            selected.append((row['site_id'], row['max_depth'], cat))

        return selected

    def plot_individual_lake_profiles(self):
        """
        Generate 4 separate line plots for representative lakes (by depth)
        Each saved as an individual file for Overleaf composition
        - X axis: 26 weeks (May-Oct)
        - Y axis: Temperature (°C)
        - Each line: a representative depth level
        - Data: 5-year weekly mean
        """
        print("\n" + "="*60)
        print("Generating Individual Lake Temperature Profiles")
        print("="*60)

        if self.full_results is None:
            print("  Warning: No full results, skipping individual profiles")
            return

        selected_lakes = self._select_representative_lakes()
        if len(selected_lakes) == 0:
            print("  Warning: No representative lakes found")
            return

        print(f"  Selected {len(selected_lakes)} lakes:")
        for site_id, max_depth, label in selected_lakes:
            print(f"    {label}: site {site_id} (max depth {max_depth:.1f}m)")

        # Prepare data
        results = self.full_results.copy()
        results['date'] = pd.to_datetime(results['date'])
        results['month'] = results['date'].dt.month
        results['doy'] = results['date'].dt.dayofyear
        results = results[(results['month'] >= 5) & (results['month'] <= 10)]

        min_doy = results['doy'].min()
        results['week'] = ((results['doy'] - min_doy) // 7).clip(0, 25) + 1

        # 5 high-contrast colors for 5 lines (surface to bottom)
        line_colors = ['#e41a1c', '#ff7f00', '#4daf4a', '#377eb8', '#984ea3']

        month_ticks = [1, 5, 9, 14, 18, 22]
        month_labels = ['May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct']

        for site_id, max_depth, label in selected_lakes:
            lake_data = results[results['site_id'] == str(site_id)]

            if len(lake_data) == 0:
                print(f"  Skipping {label}: no data")
                continue

            # Select 5 evenly spaced depths, then deduplicate after grid matching
            candidate_depths = np.linspace(0, max_depth, 5)
            seen_cols = set()
            plot_items = []
            for depth in candidate_depths:
                col, actual_depth = self._find_depth_col(depth)
                if col not in seen_cols and col in lake_data.columns:
                    seen_cols.add(col)
                    plot_items.append((col, actual_depth))

            fig, ax = plt.subplots(figsize=(6, 4))

            for i, (col, actual_depth) in enumerate(plot_items):
                weekly = lake_data.groupby('week')[col].mean()
                if weekly.isna().all():
                    continue

                color = line_colors[i] if i < len(line_colors) else '#333333'
                ax.plot(weekly.index, weekly.values,
                       color=color, linewidth=1.5,
                       label=f'{actual_depth:.0f}m')

            ax.set_xticks(month_ticks)
            ax.set_xticklabels(month_labels, fontweight='bold')
            ax.set_xlabel('Month', fontweight='bold', fontsize=11)
            ax.set_ylabel('Temperature (°C)', fontweight='bold', fontsize=11)
            ax.set_ylim(0, 32)
            ax.legend(fontsize=8, loc='upper left', ncol=2, framealpha=0.8)
            ax.grid(True, alpha=0.3)

            for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
                tick_label.set_fontweight('bold')

            plt.tight_layout()

            # Save each lake as a separate file
            depth_tag = f'{max_depth:.0f}m'
            output_path = self.output_dir / f'lake_profile_{depth_tag}_{site_id}.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

            print(f"  Saved: {output_path.name}")

    def plot_stratification_scatter(self):
        """
        Generate 6 scatter plots: stratification gradient vs lake characteristics
        - Y axis: (T_surface - T_bottom) / max_depth (°C/m)
        - max_depth is from observed data for each lake
        - No r and n annotations on plot
        - No edge color on scatter points
        - Separate files for each feature
        """
        print("\n" + "="*60)
        print("Generating Stratification Gradient Scatter Plots")
        print("="*60)
        
        # Compute gradients from July data
        july_data = self.monthly_spatial[self.monthly_spatial['month'] == 7].copy()
        july_mean = july_data.groupby('site_id').mean(numeric_only=True).reset_index()
        july_mean['site_id'] = july_mean['site_id'].astype(str)
        
        gradients = []
        surface_col, _ = self._find_depth_col(0)
        
        for _, row in july_mean.iterrows():
            site_id = str(row['site_id'])
            
            # Get max depth from observed data for this lake
            if site_id not in self.lake_depth_info:
                continue
            max_depth = self.lake_depth_info[site_id]['max_depth']
            if max_depth <= 0:
                continue
            
            # Get surface temperature
            if surface_col not in row.index or pd.isna(row[surface_col]):
                continue
            t_surface = row[surface_col]
            
            # Get bottom temperature at observed max depth
            bottom_col, _ = self._find_depth_col(max_depth)
            if bottom_col not in row.index or pd.isna(row[bottom_col]):
                continue
            t_bottom = row[bottom_col]
            
            # Calculate stratification gradient (surface - bottom)
            gradient = t_surface - t_bottom
            
            gradients.append({
                'site_id': site_id,
                'gradient': gradient,
                'max_depth': max_depth
            })
        
        gradient_df = pd.DataFrame(gradients)
        print(f"  Lakes with gradient: {len(gradient_df)}")
        
        if len(gradient_df) == 0:
            print("  Warning: No gradient data, skipping scatter plots")
            return
        
        # Merge with full metadata
        plot_data = gradient_df.merge(self.full_metadata, on='site_id', how='inner')
        print(f"  Lakes after merge: {len(plot_data)}")
        
        # Unified Y-axis range
        y_min = 0
        y_max = plot_data['gradient'].quantile(0.98) * 1.1
        y_range = (y_min, y_max)
        
        # Generate 6 scatter plots
        for col, label, color, use_log in SCATTER_CONFIGS:
            if col not in plot_data.columns:
                print(f"  Skipping {col}: column not found")
                continue
            
            # Get data
            x_data = plot_data[col].values.copy()
            y_data = plot_data['gradient'].values.copy()
            
            # Remove invalid values
            valid_mask = ~(np.isnan(x_data) | np.isnan(y_data))
            if use_log:
                valid_mask &= (x_data > 0)
            
            x_data = x_data[valid_mask]
            y_data = y_data[valid_mask]
            
            if len(x_data) == 0:
                print(f"  Skipping {col}: no valid data")
                continue
            
            # Apply log transform for x axis if needed
            if use_log:
                x_plot = np.log10(x_data)
                x_label = f'{label} (log₁₀)'
            else:
                x_plot = x_data
                x_label = label
            
            fig, ax = plt.subplots(figsize=(5, 4))
            
            # Scatter plot with no edge color, smaller point size
            ax.scatter(x_plot, y_data, c=color, alpha=0.5,
                      edgecolors='none', s=15)
            
            # Labels
            ax.set_xlabel(x_label, fontweight='bold', fontsize=11)
            ax.set_ylabel('Temperature Difference (°C)', fontweight='bold', fontsize=11)
            
            # Y-axis range
            ax.set_ylim(y_range)
            
            # Grid
            ax.grid(True, alpha=0.3)
            
            # Bold tick labels
            for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
                tick_label.set_fontweight('bold')
            
            # No r and n annotations
            
            plt.tight_layout()
            
            # Save with descriptive filename
            col_clean = col.lower().replace('_', '')
            output_path = self.output_dir / f'delta_t_vs_{col_clean}.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"  Saved: {output_path.name}")
    
    def run(self):
        """Run complete visualization pipeline"""
        # Load data
        self.load_data()
        self.load_meteorological_data()
        
        # Generate all figures
        self.plot_thermal_heatmap()
        self.plot_individual_lake_profiles()
        self.plot_spatial_maps()
        self.plot_stratification_scatter()
        
        print("\n" + "="*60)
        print("Visualization Complete")
        print("="*60)
        print(f"Figures saved to: {self.output_dir}")


def main():
    """Generate simulation visualizations"""
    config = Config()
    
    simulation_dir = config.fixed.output_path / 'simulation'
    output_dir = config.fixed.output_path / 'simulation_figures'
    
    visualizer = SimulationVisualizer(simulation_dir, config, output_dir)
    visualizer.run()


if __name__ == "__main__":
    main()