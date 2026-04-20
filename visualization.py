"""
Visualize common lakes: spatial distribution and attribute histograms
Combined figure with (a) map, (b) depth histogram, (c) area histogram
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import geopandas as gpd
import numpy as np
import contextily as ctx
from collections import Counter
from config import Config
from data_loader import MultiStateDataLoader


def load_lake_data():
    """Load and prepare lake data"""
    print("Loading data...")
    config = Config()
    loader = MultiStateDataLoader(config)
    data = loader.load_all_data()
    
    # Get metadata for common lakes
    df = data['metadata'][
        data['metadata']['site_id'].isin(data['common_lakes'])
    ].copy()
    
    return df


def plot_study_area_combined(df, output_path='study_area_combined.png'):
    """
    Combined figure: map on left, two histograms stacked on right
    (a) Map: lake distribution with size=area, color=depth
    (b) Depth histogram with viridis gradient
    (c) Area histogram with log scale
    """
    
    print(f"Total lakes: {len(df)}")
    print(f"Depth range: {df['Depth_avg'].min():.1f} - {df['Depth_avg'].max():.1f} m")
    print(f"Area range: {df['Lake_area'].min():.1f} - {df['Lake_area'].max():.1f} km²")
    
    # Calculate medians for caption
    median_depth = np.median(df['Depth_avg'])
    median_area = np.median(df['Lake_area'])
    print(f"Median depth: {median_depth:.1f} m")
    print(f"Median area: {median_area:.2f} km²")
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df['Pour_long'], df['Pour_lat']),
        crs='EPSG:4326'
    )
    
    # Load US states shapefile
    us_states = gpd.read_file(
        'https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json'
    )
    
    # Study states
    study_states = ['Minnesota', 'Wisconsin', 'Michigan', 'Illinois', 'Indiana', 
                    'Iowa', 'Ohio', 'South Dakota', 'North Dakota', 'Missouri', 'Arkansas']
    
    # Count lakes per state using spatial join
    gdf_temp = gdf.copy()
    us_states_4326 = us_states.copy()
    lakes_with_state = gpd.sjoin(gdf_temp, us_states_4326[['name', 'geometry']], 
                                  how='left', predicate='within')
    
    # Count per state
    state_counts = Counter(lakes_with_state['name'].dropna())
    
    print("\nLakes per state:")
    for state in study_states:
        count = state_counts.get(state, 0)
        print(f"  {state}: {count}")
    
    # Only highlight states with lakes
    states_with_lakes = [s for s in study_states if state_counts.get(s, 0) > 0]
    print(f"\nStates with lakes: {len(states_with_lakes)}")
    
    # Filter to states with data
    study_states_gdf = us_states[us_states['name'].isin(states_with_lakes)]
    other_states_gdf = us_states[~us_states['name'].isin(states_with_lakes)]
    
    # Reproject to Web Mercator
    gdf = gdf.to_crs(epsg=3857)
    study_states_gdf = study_states_gdf.to_crs(epsg=3857)
    other_states_gdf = other_states_gdf.to_crs(epsg=3857)
    
    # Create figure with gridspec
    fig = plt.figure(figsize=(14, 8))
    
    # Gridspec: left column for map, right column for histograms
    # bottom parameter ensures (c) xlabel aligns with (a) bottom
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.8, 1], height_ratios=[1, 1],
                           left=0.05, right=0.95, top=0.95, bottom=0.12,
                           wspace=0.25, hspace=0.35)
    
    # (a) Map - spans both rows on left
    ax_map = fig.add_subplot(gs[:, 0])
    
    # (b) Depth histogram - top right
    ax_depth = fig.add_subplot(gs[0, 1])
    
    # (c) Area histogram - bottom right
    ax_area = fig.add_subplot(gs[1, 1])
    
    # ==================== (a) MAP ====================
    # Plot other states (light gray background)
    other_states_gdf.plot(ax=ax_map, facecolor='#f0f0f0', edgecolor='gray', 
                          linewidth=0.5, alpha=0.5)
    
    # Plot study states (highlighted with green border)
    study_states_gdf.plot(ax=ax_map, facecolor='#e8f4e8', edgecolor='#2d5a2d', 
                          linewidth=1.5, alpha=0.6)
    
    # Add basemap
    ctx.add_basemap(ax_map, source=ctx.providers.CartoDB.Positron, zoom=6)
    
    # Plot lakes (size = area, color = depth)
    scatter = ax_map.scatter(
        gdf.geometry.x, 
        gdf.geometry.y,
        c=df['Depth_avg'],
        s=df['Lake_area'] * 2,
        cmap='viridis',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        zorder=5
    )
    
    # Colorbar
    pos = ax_map.get_position()
    cax = fig.add_axes([pos.x0, 0.06, pos.width, 0.02])
    cbar = plt.colorbar(scatter, cax=cax, orientation='horizontal')
    cbar.set_label('Average Depth (m)', fontsize=11, fontweight='bold')
    cbar.ax.tick_params(labelsize=9)
    
    # Size legend for lake area
    sizes = [10, 50, 100]
    labels = ['10 km²', '50 km²', '100 km²']
    legend_elements = [
        plt.scatter([], [], s=s*2, c='gray', alpha=0.7, 
                   edgecolors='black', linewidth=0.5, label=l)
        for s, l in zip(sizes, labels)
    ]
    legend1 = ax_map.legend(handles=legend_elements, loc='lower right', 
                            title='Lake Area', framealpha=0.9, fontsize=9)
    ax_map.add_artist(legend1)
    
    # Set extent to study area with buffer
    minx, miny, maxx, maxy = study_states_gdf.total_bounds
    ax_map.set_xlim(minx - 100000, maxx + 100000)
    ax_map.set_ylim(miny - 100000, maxy + 100000)
    
    # Remove axis ticks
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    
    # Add scale bar
    scalebar_x = minx + 50000
    scalebar_y = miny + 50000
    ax_map.plot([scalebar_x, scalebar_x + 200000], [scalebar_y, scalebar_y], 
                'k-', linewidth=3)
    ax_map.text(scalebar_x + 100000, scalebar_y + 30000, '200 km', 
                ha='center', fontsize=9, fontweight='bold')
    
    # Add (a) label - top right
    ax_map.text(0.98, 0.98, '(a)', transform=ax_map.transAxes, 
                fontsize=12, fontweight='bold', va='top', ha='right')
    
    # ==================== (b) DEPTH HISTOGRAM ====================
    depths = df['Depth_avg'].values
    n_bins = 25
    n, bins, patches = ax_depth.hist(depths, bins=n_bins, edgecolor='none', alpha=0.8)
    
    # Apply viridis gradient to match map colorbar
    cm = plt.cm.viridis
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    depth_min, depth_max = df['Depth_avg'].min(), df['Depth_avg'].max()
    for i, p in enumerate(patches):
        norm_val = (bin_centers[i] - depth_min) / (depth_max - depth_min)
        p.set_facecolor(cm(norm_val))
    
    ax_depth.set_xlabel('Average Depth (m)', fontweight='bold', fontsize=10)
    ax_depth.set_ylabel('Number of Lakes', fontweight='bold', fontsize=10)
    ax_depth.spines['top'].set_visible(False)
    ax_depth.spines['right'].set_visible(False)
    ax_depth.tick_params(axis='both', labelsize=9)
    
    # Add (b) label - top right
    ax_depth.text(0.98, 0.98, '(b)', transform=ax_depth.transAxes, 
                  fontsize=12, fontweight='bold', va='top', ha='right')
    
    # ==================== (c) AREA HISTOGRAM ====================
    areas = df['Lake_area'].values
    log_areas = np.log10(areas[areas > 0])
    n_bins = 25
    ax_area.hist(log_areas, bins=n_bins, color='#3498db', edgecolor='none', alpha=0.8)
    
    ax_area.set_xlabel('Lake Area (km²)', fontweight='bold', fontsize=10)
    ax_area.set_ylabel('Number of Lakes', fontweight='bold', fontsize=10)
    tick_values = np.arange(np.floor(log_areas.min()), np.ceil(log_areas.max()) + 1)
    ax_area.set_xticks(tick_values)
    ax_area.set_xticklabels([f'{10**v:g}' for v in tick_values])
    ax_area.spines['top'].set_visible(False)
    ax_area.spines['right'].set_visible(False)
    ax_area.tick_params(axis='both', labelsize=9)
    
    # Add (c) label - top right
    ax_area.text(0.98, 0.98, '(c)', transform=ax_area.transAxes, 
                 fontsize=12, fontweight='bold', va='top', ha='right')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {output_path}")
    plt.close()
    
    return len(df), median_depth, median_area


if __name__ == "__main__":
    from pathlib import Path
    output_dir = Path('/content/drive/MyDrive/Lake_Temperature_Models/figures/')
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load data
    df = load_lake_data()
    
    # Generate combined figure
    n_lakes, med_depth, med_area = plot_study_area_combined(
        df, output_dir / 'study_area_combined.png'
    )
    
    print(f"\n=== For LaTeX caption ===")
    print(f"Total lakes: {n_lakes}")
    print(f"Median depth: {med_depth:.1f} m")
    print(f"Median area: {med_area:.2f} km²")