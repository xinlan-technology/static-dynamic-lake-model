"""Study-area map and lake attribute distributions."""

import matplotlib.pyplot as plt
import geopandas as gpd
import numpy as np
import pandas as pd
from pathlib import Path

from lake_model.config import Config
from lake_model.experiment.protocol import load_protocol
from lake_model.experiment.workflow import step
from lake_model.plot_style import PALETTE, apply_style, close_frame, figure_directory, save_figure

apply_style()


def load_state_boundaries():
    """Read the bundled Natural Earth boundaries without a network request."""
    return gpd.read_file(Path(__file__).with_name('us_states.geojson'))


def load_lake_data(config):
    """Return one row per HydroLAKES lake object, not per site_id."""
    print("Loading data...")
    metadata = pd.read_csv(config.fixed.output_path / 'simulation/site_metadata.csv', dtype={'site_id': str})
    return unique_lake_objects(metadata, load_protocol(config)['lakes'])


def unique_lake_objects(metadata, lake_roles):
    """Keep one row per HydroLAKES lake object and add n_sites, its number of site IDs."""
    df = metadata.copy()
    df['site_id'] = df.site_id.astype(str)
    df['Hylak_id'] = df.site_id.map({str(row['site_id']): row['Hylak_id'] for row in lake_roles})
    if not df.site_id.is_unique or df.Hylak_id.isna().any():
        raise ValueError('Study-area site IDs must be unique and listed in the protocol')
    grouped = df.groupby('Hylak_id')
    attributes = ['Depth_avg', 'Lake_area', 'Pour_lat', 'Pour_long']
    if grouped[attributes].nunique(dropna=False).gt(1).any().any():
        raise ValueError('Sites sharing a HydroLAKES object have conflicting mapped attributes')
    df['n_sites'] = grouped.site_id.transform('size')
    return df.sort_values('site_id').drop_duplicates('Hylak_id')


def plot_study_area(df, output_dir):
    """Save the study-area map and the depth and area histograms as separate figures."""
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.Pour_long, df.Pour_lat), crs='EPSG:4326')
    states = load_state_boundaries()
    joined = gpd.sjoin(gdf, states[['name', 'geometry']], how='left', predicate='within')
    present = states.name.isin(joined.name.dropna().unique())
    if not present.any():
        raise ValueError('No study lakes overlap the bundled state boundaries')
    study = states.loc[present].to_crs(epsg=3857)
    other = states.loc[~present].to_crs(epsg=3857)
    projected = gdf.to_crs(epsg=3857)
    fig, ax = plt.subplots(figsize=(8, 7))
    other.plot(ax=ax, facecolor='#f0f0f0', edgecolor='gray', linewidth=0.5, alpha=0.5)
    study.plot(ax=ax, facecolor='#e8f4e8', edgecolor='#2d5a2d', linewidth=1.5, alpha=0.6)
    minx, miny, maxx, maxy = study.total_bounds
    ax.set_xlim(minx - 100000, maxx + 100000)
    ax.set_ylim(miny - 100000, maxy + 100000)
    scatter = ax.scatter(projected.geometry.x, projected.geometry.y, c=df.Depth_avg,
                         s=df.Lake_area * 2, cmap='viridis', alpha=0.7,
                         edgecolors='black', linewidth=0.5, zorder=5)
    colorbar = fig.colorbar(scatter, ax=ax, orientation='horizontal', pad=0.03, fraction=0.04)
    colorbar.set_label('Average depth (m)')
    handles = [ax.scatter([], [], s=size*2, c='gray', alpha=0.7, edgecolors='black',
                          linewidth=0.5, label=f'{size} km²') for size in (10, 50, 100)]
    ax.legend(handles=handles, loc='lower right', title='Lake area', fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    close_frame(ax)
    # Web Mercator stretches distances by 1/cos(latitude); the bar uses the median lake latitude
    latitude = float(df.Pour_lat.median())
    length = 200000 / np.cos(np.radians(latitude))
    x, y = minx + 50000, miny + 50000
    ax.plot([x, x + length], [y, y], 'k-', linewidth=3)
    ax.text(x + length / 2, y + 30000, f'200 km (at {latitude:.0f}°N)', ha='center', fontsize=9)
    save_figure(fig, output_dir / 'study_area_map.png', facecolor='white')

    fig, ax = plt.subplots(figsize=(5, 4))
    _, bins, patches = ax.hist(df.Depth_avg, bins=25, edgecolor='none', alpha=0.8)
    low, high = df.Depth_avg.min(), df.Depth_avg.max()
    for center, patch in zip((bins[:-1] + bins[1:]) / 2, patches):
        patch.set_facecolor(plt.cm.viridis((center - low) / max(high - low, 1e-8)))
    ax.set(xlabel='Average depth (m)', ylabel='Number of lakes')  # one row per Hylak_id
    save_figure(fig, output_dir / 'lake_average_depth_distribution.png', facecolor='white')

    fig, ax = plt.subplots(figsize=(5, 4))
    areas = np.log10(df.loc[df.Lake_area.gt(0), 'Lake_area'])
    ax.hist(areas, bins=25, color=PALETTE['blue'], edgecolor='none', alpha=0.8)
    ticks = np.arange(np.floor(areas.min()), np.ceil(areas.max()) + 1)
    ax.set_xticks(ticks, [f'{10**value:g}' for value in ticks])
    ax.set(xlabel='Lake area (km²)', ylabel='Number of lakes')
    save_figure(fig, output_dir / 'lake_area_distribution.png', facecolor='white')
    print(f'Lake objects: {len(df)}; sites: {int(df.n_sites.sum())}; median depth: {df.Depth_avg.median():.1f} m; '
          f'median area: {df.Lake_area.median():.2f} km²')


def main():
    """Plot the study-area figures."""
    config = Config()
    plot_study_area(load_lake_data(config), figure_directory(config.fixed.output_path, 'study_area'))


if __name__ == '__main__':
    with step(Config()):
        main()
