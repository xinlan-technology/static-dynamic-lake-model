"""Figures of the simulation product: stratification heatmap, lake profiles, July maps and prediction intervals."""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple

from lake_model.config import Config
from lake_model.experiment.workflow import step
from lake_model.io_utils import print_banner, write_csv_atomic
from lake_model.plot_style import CANDIDATE_LABELS, NEUTRAL, apply_style, close_frame, figure_directory, save_figure

apply_style()

HEATMAP_DEPTHS = [0, 1, 2, 3, 5, 7, 10, 15, 20, 26, 30, 40, 50, 60, 70]  # m
MIN_HEATMAP_SITES = 10  # a heatmap depth row needs predictions of at least this many sites

# 0-based weekly columns holding the 1st of June-October
MONTH_TICKS = [0, 4, 8, 13, 17]
MONTH_LABELS = ['Jun', 'Jul', 'Aug', 'Sep', 'Oct']

SPATIAL_DEPTHS = [0, 5, 10, 20]  # m


def temperature_limits(values, step=5):
    """Return color limits: the finite values' range rounded outward to multiples of step, at least one step wide."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        raise ValueError('No finite temperatures are available for the color scale')
    lower = np.floor(finite.min() / step) * step
    upper = np.ceil(finite.max() / step) * step
    return lower, max(upper, lower + step)


def season_week(dates):
    """Return week bins 1-22 counted from June 1 of each date's year."""
    season_start = pd.to_datetime(pd.DataFrame({'year': dates.dt.year, 'month': 6, 'day': 1}))
    return ((dates - season_start).dt.days // 7).clip(0, 21) + 1


class SimulationVisualizer:
    """Heatmap, lake profiles and July maps of the simulation product."""

    def __init__(self, simulation_dir: Path, output_dir: Path):
        self.simulation_dir = simulation_dir
        self.output_dir = output_dir

    def load_data(self):
        """Load the simulation product."""
        print_banner("Loading Data")

        self.depth_grid = np.load(self.simulation_dir / 'depth_grid.npy')
        print(f"  Depth grid: {len(self.depth_grid)} layers ({self.depth_grid[0]:.1f}m - {self.depth_grid[-1]:.1f}m)")

        self.daily_mean = pd.read_csv(self.simulation_dir / 'daily_mean.csv')
        self.daily_mean['date'] = pd.to_datetime(self.daily_mean['date'])
        print(f"  Daily mean: {len(self.daily_mean)} records")

        self.monthly_spatial = pd.read_csv(self.simulation_dir / 'monthly_spatial.csv')
        print(f"  Monthly spatial: {len(self.monthly_spatial)} records")

        self.metadata = pd.read_csv(self.simulation_dir / 'site_metadata.csv')
        self.metadata['site_id'] = self.metadata['site_id'].astype(str)
        print(f"  Sites: {len(self.metadata)}")

        self.full_results = pd.read_csv(self.simulation_dir / 'simulation_results.csv')
        self.full_results['site_id'] = self.full_results['site_id'].astype(str)
        print(f"  Full results: {len(self.full_results)} records")

    def _find_depth_col(self, target_depth: float) -> Tuple[str, float]:
        """Return the temperature column and depth of the grid layer nearest target_depth."""
        idx = np.argmin(np.abs(self.depth_grid - target_depth))
        actual_depth = self.depth_grid[idx]
        col_name = f'temp_{actual_depth:.2f}m'
        return col_name, actual_depth

    def plot_thermal_heatmap(self):
        """Plot 5-year weekly means of air temperature and of each depth predicted for >= MIN_HEATMAP_SITES sites.

        Each depth row averages its own set of sites.
        """
        print_banner("Generating Thermal Stratification Heatmap")

        depth_cols = []
        y_labels = ['Air']
        for depth in HEATMAP_DEPTHS:
            col, actual = self._find_depth_col(depth)
            n_sites = self.full_results.loc[self.full_results[col].notna(), 'site_id'].nunique()
            if n_sites >= MIN_HEATMAP_SITES:
                depth_cols.append(col)
                y_labels.append(f'{actual:g} (n_sites={n_sites})')

        print(f"  Depths with >= {MIN_HEATMAP_SITES} sites: {len(depth_cols)}/{len(HEATMAP_DEPTHS)}")

        daily_data = self.daily_mean[self.daily_mean['month'].between(6, 10)].copy()
        daily_data['week'] = season_week(daily_data['date'])
        weekly = daily_data.groupby('week')[['AirTemp', *depth_cols]].mean().reindex(range(1, 23))
        temp_matrix = weekly.to_numpy(dtype=float).T  # [air + depths, 22 weeks]

        fig, ax = plt.subplots(figsize=(12, 8))

        lower, upper = temperature_limits(temp_matrix, step=1)
        im = ax.imshow(temp_matrix, aspect='auto', cmap='RdYlBu_r', vmin=lower, vmax=upper)
        ax.grid(False)
        close_frame(ax)

        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels)
        ax.set_ylabel('Depth (m)', fontsize=12)

        ax.set_xticks(MONTH_TICKS)
        ax.set_xticklabels(MONTH_LABELS)
        ax.set_xlabel('Month', fontsize=12)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cbar.set_label('Temperature (°C)', fontsize=11)

        save_figure(fig, self.output_dir / 'thermal_stratification_heatmap.png', facecolor='white')

    def plot_spatial_maps(self):
        """Plot the 5-year July mean at each of SPATIAL_DEPTHS as separate maps with one color scale and extent."""
        # Imported here so that analysis/product.py, which imports this module, needs no geopandas
        import geopandas as gpd
        from lake_model.visualization.study_area import load_state_boundaries
        print_banner("Generating Spatial Temperature Maps (July)")

        july_data = self.monthly_spatial[self.monthly_spatial['month'] == 7].copy()
        july_mean = july_data.groupby('site_id').mean(numeric_only=True).reset_index()
        july_mean['site_id'] = july_mean['site_id'].astype(str)

        plot_data = july_mean.merge(self.metadata, on='site_id', how='inner')

        gdf = gpd.GeoDataFrame(
            plot_data,
            geometry=gpd.points_from_xy(plot_data['Pour_long'], plot_data['Pour_lat']),
            crs='EPSG:4326'
        )
        gdf = gdf.to_crs(epsg=3857)

        # The extent covers all sites, including those without predictions at the deeper levels
        x_min, x_max = gdf.geometry.x.min(), gdf.geometry.x.max()
        y_min, y_max = gdf.geometry.y.min(), gdf.geometry.y.max()
        x_pad = (x_max - x_min) * 0.05
        y_pad = (y_max - y_min) * 0.05
        xlim = (x_min - x_pad, x_max + x_pad)
        ylim = (y_min - y_pad, y_max + y_pad)

        columns = [self._find_depth_col(depth)[0] for depth in SPATIAL_DEPTHS]
        lower, upper = temperature_limits(gdf[columns].to_numpy())
        print(f"  Unified color range: {lower:g}°C - {upper:g}°C")
        print(f"  Total sites for extent: {len(gdf)}")
        saved = set()
        states = load_state_boundaries().to_crs(epsg=3857)

        for target_depth, col_name in zip(SPATIAL_DEPTHS, columns):
            valid_gdf = gdf[~gdf[col_name].isna()].copy()

            if len(valid_gdf) == 0:
                print(f"  Skipping {target_depth}m: no valid data")
                continue

            fig, ax = plt.subplots(figsize=(8, 6))

            scatter = ax.scatter(
                valid_gdf.geometry.x,
                valid_gdf.geometry.y,
                c=valid_gdf[col_name],
                s=20,
                cmap='RdYlBu_r',
                vmin=lower,
                vmax=upper,
                alpha=0.8,
                edgecolors='none'
            )

            states.boundary.plot(ax=ax, color='0.6', linewidth=0.6, zorder=0)
            ax.set_facecolor('#f5f5f5')

            ax.set_xlim(xlim)
            ax.set_ylim(ylim)

            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            close_frame(ax)

            cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
            cbar.set_label('Temperature (°C)')

            stem = f'spatial_july_{target_depth}m_n_sites{len(valid_gdf)}'
            save_figure(fig, self.output_dir / f'{stem}.png', facecolor='white')
            saved.add(stem)
        self._remove_unsaved_figures(f'spatial_july_(?:{"|".join(map(str, SPATIAL_DEPTHS))})m_n_sites[0-9]+', saved)

    def _remove_unsaved_figures(self, pattern, saved):
        """Delete the .png and .pdf files whose name matches the regular expression pattern in full but is not in
        saved: figures of an earlier run, whose names hold run-dependent values."""
        for path in self.output_dir.iterdir():
            if path.suffix in ('.png', '.pdf') and path.stem not in saved and re.fullmatch(pattern, path.stem):
                path.unlink()

    def _select_representative_sites(self):
        """Return the site nearest the median observed maximum depth (max_depth of site_metadata.csv) of each depth
        class; ties go to the first site ID in string order."""
        lake_depths = self.metadata[['site_id', 'max_depth']].copy()

        bins = [0, 5, 15, 30, np.inf]
        labels_cat = ['Shallow (≤5m)', 'Medium-Shallow (5-15m)',
                      'Medium-Deep (15-30m)', 'Deep (>30m)']
        lake_depths['category'] = pd.cut(lake_depths['max_depth'], bins=bins, labels=labels_cat)

        selected = []
        for cat in labels_cat:
            group = lake_depths[lake_depths['category'] == cat]
            if len(group) == 0:
                continue
            median_depth = group['max_depth'].median()
            ranked = group.assign(distance=(group.max_depth - median_depth).abs())
            row = ranked.sort_values(['distance', 'site_id']).iloc[0]
            selected.append(dict(site_id=row.site_id, max_depth=row.max_depth, category=cat,
                                 category_median_depth=median_depth, n_category_sites=len(group),
                                 selection_rule='Nearest category median depth; ties by ascending site_id'))

        return pd.DataFrame(selected)

    def plot_individual_lake_profiles(self):
        """Plot 5-year weekly mean temperatures at up to 5 depths of each representative lake, one file per lake.

        The selected lakes are written to representative_profile_selection.csv.
        """
        print_banner("Generating Individual Lake Temperature Profiles")

        selected_sites = self._select_representative_sites()
        if selected_sites.empty:
            print("  Warning: No representative sites found")
            return

        print(f"  Selected {len(selected_sites)} sites:")
        for row in selected_sites.itertuples():
            print(f"    {row.category}: site {row.site_id} (max depth {row.max_depth:g}m)")

        results = self.full_results.copy()
        results['date'] = pd.to_datetime(results['date'])
        results['month'] = results['date'].dt.month
        results = results[(results['month'] >= 6) & (results['month'] <= 10)].copy()
        results['week'] = season_week(results['date'])

        line_colors = [plt.cm.viridis(x) for x in np.linspace(0.05, 0.9, 5)]

        # Weeks are 1-based here
        month_ticks = [tick + 1 for tick in MONTH_TICKS]

        saved = set()
        for row in selected_sites.itertuples():
            site_id, max_depth = row.site_id, row.max_depth
            lake_data = results[results['site_id'] == site_id]

            if len(lake_data) == 0:
                raise ValueError(f'No simulation data for representative site {site_id}')

            # Evenly spaced depths can fall on the same grid layer; each layer is plotted once
            candidate_depths = np.linspace(0, max_depth, 5)
            seen_cols = set()
            plot_items = []
            for depth in candidate_depths:
                col, actual_depth = self._find_depth_col(depth)
                if col not in seen_cols:
                    seen_cols.add(col)
                    plot_items.append((col, actual_depth))

            fig, ax = plt.subplots(figsize=(6, 4))

            for i, (col, actual_depth) in enumerate(plot_items):
                weekly = lake_data.groupby('week')[col].mean()
                if weekly.isna().all():
                    continue

                ax.plot(weekly.index, weekly.values,
                       color=line_colors[i], linewidth=1.5,
                       label=f'{actual_depth:g}m')

            ax.set_xticks(month_ticks)
            ax.set_xticklabels(MONTH_LABELS)
            ax.set_xlabel('Month', fontsize=11)
            ax.set_ylabel('Temperature (°C)', fontsize=11)
            ax.set_ylim(0, 32)
            ax.legend(fontsize=8, loc='upper left', ncol=2, framealpha=0.8)
            ax.grid(True)

            stem = f'lake_profile_{max_depth:g}m_{site_id}'
            save_figure(fig, self.output_dir / f'{stem}.png', facecolor='white')
            saved.add(stem)
        write_csv_atomic(selected_sites, self.output_dir / 'representative_profile_selection.csv')
        sites = '|'.join(map(re.escape, sorted(results.site_id.astype(str).unique())))
        self._remove_unsaved_figures(f'lake_profile_[0-9.]+m_(?:{sites})', saved)

    def run(self):
        """Load the product and plot the heatmap, the lake profiles and the maps."""
        self.load_data()

        self.plot_thermal_heatmap()
        self.plot_individual_lake_profiles()
        self.plot_spatial_maps()


def plot_prediction_intervals(config, product):
    """Plot the daily ensemble prediction, its interval and the T observations of one case per depth band.

    A band's case is the site, year and depth with the most T observations; ties go to the first site ID in string
    order, then to the lowest year and depth. The cases are written to performance_tables/interval_case_selection.csv.
    product: the simulation_results.csv table.
    """
    # Imported here so that analysis/product.py, which imports this module, needs no torch
    from lake_model.checkpoints import load_selected_ensemble
    root = config.fixed.output_path
    selected = load_selected_ensemble(config)[1]['selected_candidate']
    t = pd.read_csv(root / 'performance_tables/test_predictions.csv', dtype={'site_id': str})
    maximum = product.groupby('site_id').max_depth.first()
    t = t.loc[t.depth_value.le(t.site_id.map(maximum))].copy()
    t['date'] = pd.to_datetime(t.date)
    t['year'] = t.date.dt.year
    t['depth_band'] = pd.cut(t.depth_value, [-np.inf, 5, 10, 20, np.inf], right=False)
    support = (t.groupby(['depth_band', 'site_id', 'year', 'depth_value'], observed=True).size()
               .rename('n').reset_index())
    cases = support.sort_values(['n', 'site_id', 'year', 'depth_value'], ascending=[False, True, True, True]).groupby(
        'depth_band', observed=True).head(1)
    write_csv_atomic(cases, root / 'performance_tables/interval_case_selection.csv')
    product = product.loc[product.site_id.isin(set(cases.site_id))].copy()
    product['date'] = pd.to_datetime(product.date)
    product['year'] = product.date.dt.year
    for case in cases.itertuples():
        rows = product[(product.site_id == case.site_id) & (product.year == case.year)].sort_values('date')
        center = rows[f'temp_{case.depth_value:.2f}m'].to_numpy()
        if not len(rows) or not np.isfinite(center).any():
            raise ValueError(f'No finite product predictions for case {case.site_id}/{case.year}/{case.depth_value}')
        lower, upper = (rows[f'{kind}_{case.depth_value:.2f}m'].to_numpy() for kind in ('lower', 'upper'))
        obs = t[(t.site_id == case.site_id) & (t.year == case.year) & (t.depth_value == case.depth_value)]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.fill_between(rows.date, lower, upper, alpha=0.18, color=NEUTRAL, label='90% prediction interval')
        ax.plot(rows.date, center, color=NEUTRAL, label=CANDIDATE_LABELS[selected])
        ax.scatter(obs.date, obs.true_temp, color='black', s=20, label='Observed', zorder=4)
        ax.set_xticks([pd.Timestamp(year=case.year, month=month, day=1) for month in range(6, 11)])
        ax.set_xticklabels(MONTH_LABELS)
        ax.set(xlabel='Month', ylabel='Temperature (°C)', ylim=(0, 32))
        ax.legend(fontsize=8, ncol=3, loc='upper center')
        name = f'prediction_interval_{case.site_id}_{case.year}_{case.depth_value:g}m.png'
        save_figure(fig, figure_directory(root, 'prediction_intervals') / name, dpi=600)


def main():
    """Plot the figures of the simulation product."""
    config = Config()

    simulation_dir = config.fixed.output_path / 'simulation'
    output_dir = figure_directory(config.fixed.output_path, 'temperature_products')

    visualizer = SimulationVisualizer(simulation_dir, output_dir)
    visualizer.run()
    plot_prediction_intervals(config, visualizer.full_results)
    print_banner("Visualization Complete")


if __name__ == "__main__":
    with step(Config()):
        main()
