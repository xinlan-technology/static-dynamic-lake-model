"""
Data loader for multi-state lake temperature prediction
Handles GLM predictions, observations, embeddings, and metadata
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class MultiStateDataLoader:
    """Load and process multi-state lake data"""
    
    def __init__(self, config):
        self.config = config.fixed  # Access fixed configuration
        self.states = config.fixed.states  # List of states
        self.max_n_depths = config.fixed.max_n_depths  # Maximum possible depth layers
        
    def load_static_features(self) -> pd.DataFrame:
        """Load lake metadata with HydroLakes features"""
        # Load original metadata for NLDAS paths
        metadata_path = self.config.base_path / 'lake_metadata.csv'
        metadata_df = pd.read_csv(metadata_path)
        metadata_df['site_id'] = metadata_df['site_id'].astype(str)
        
        # Load HydroLakes data
        hydrolakes_df = pd.read_csv(self.config.hydrolakes_path)
        hydrolakes_df['site_id'] = hydrolakes_df['site_id'].astype(str)
        
        # Define HydroLakes feature columns
        hydrolakes_features = [
            'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev', 
            'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time', 
            'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
        ]
        
        # Keep NLDAS path columns from original metadata
        nldas_cols = []
        if 'driver_nldas_filepath' in metadata_df.columns:
            nldas_cols.append('driver_nldas_filepath')
        if 'driver_nldas_zipfile' in metadata_df.columns:
            nldas_cols.append('driver_nldas_zipfile')
        
        # Merge metadata with HydroLakes (inner join to keep only matched lakes)
        merged_df = pd.merge(
            metadata_df[['site_id'] + nldas_cols],
            hydrolakes_df[['site_id'] + hydrolakes_features],
            on='site_id',
            how='inner'
        )
        
        print(f"Original metadata lakes: {len(metadata_df)}")
        print(f"HydroLakes matched lakes: {len(hydrolakes_df)}")
        print(f"Final merged lakes: {len(merged_df)}")
        
        return merged_df
    
    def load_glm_predictions(self) -> Dict:
        """
        Load GLM predictions for all states
        Returns: Dictionary of GLM data organized by state
        """
        all_glm_data = {}
        self.global_depth_grid = None  # Store the longest depth grid across all states
        
        for state in self.states:
            file_path = self.config.base_path / f'lake_temp_preds_GLM_NLDAS_{state}.nc'
            
            if not file_path.exists():
                print(f"Warning: GLM file not found for {state}, skipping...")
                continue
            
            with xr.open_dataset(file_path) as ds:

                # Time filtering
                times = pd.to_datetime(ds.time.values)
                start_date = pd.to_datetime(self.config.data_range[0])
                end_date = pd.to_datetime(self.config.data_range[1])
                
                time_mask = (times >= start_date) & (times <= end_date)

                # Ice-free months filtering
                ice_free_mask = times.month.isin(self.config.ice_free_months)
                time_mask = time_mask & ice_free_mask

                if not time_mask.any():
                    print(f"Warning: No data in specified time range for {state}")
                    continue
                
                ds_subset = ds.isel(time=time_mask)
                
                # Process site IDs
                site_ids = [sid.decode('utf-8') if isinstance(sid, bytes) else str(sid)
                        for sid in ds_subset.site_id.values]
                
                n_depths_state = min(ds.dims['depth'], self.max_n_depths)  # Use config max depth layers

                # Extract temperature data
                temp_values = ds_subset['temp'].values[:n_depths_state, :, :]
                depths = ds_subset.depth.values[:n_depths_state]

                # Save the longest depth grid (truncated to max_n_depths)
                full_depths = ds_subset.depth.values
                if self.global_depth_grid is None or len(full_depths) > len(self.global_depth_grid):
                    self.global_depth_grid = full_depths[:self.max_n_depths].copy()
                
                # Clean temperature values
                valid_mask = (temp_values >= -10) & (temp_values <= 50)
                temp_values = np.where(valid_mask, temp_values, np.nan)
                
                glm_data = {
                    'temp': temp_values,  # [n_depths_state, n_sites, n_times]
                    'depths': depths,      # [n_depths_state]
                    'times': times[time_mask],
                    'site_ids': site_ids,
                    'n_depths': n_depths_state,
                    'state': state
                }
                
                # Store by state
                all_glm_data[state] = glm_data
                
                print(f"Loaded {state}: {len(site_ids)} lakes, {n_depths_state} depth layers")
        
        if not all_glm_data:
            raise ValueError("No GLM data loaded for any state")
        
        print(f"Total GLM data loaded: {len(all_glm_data)} states")
        
        return all_glm_data

    def get_lake_depth_info_from_observations(self, interp_df: pd.DataFrame) -> Dict:
        """
        Get depth information for each lake from interpolated observations
        """
        lake_depth_info = {}
        
        for site_id, group in interp_df.groupby('site_id'):
            site_id = str(site_id)
            unique_depths = sorted(group['depth'].unique())
            
            lake_depth_info[site_id] = {
                'n_depths': len(unique_depths),
                'depths': unique_depths,
                'max_depth': max(unique_depths),
                'min_depth': min(unique_depths),
                'depth_array': np.array(unique_depths)
            }
        
        return lake_depth_info
    
    def load_satellite_embeddings(self) -> Dict:
        """Load satellite embeddings for 2017-2021"""
        embeddings_by_year = {}
        
        for year in range(2017, 2022):
            embedding_file = self.config.embedding_path / f'lake_embeddings_{year}.csv'
            
            if not embedding_file.exists():
                print(f"Warning: Embedding file not found for {year}")
                continue
            
            df = pd.read_csv(embedding_file)
            
            # Extract embedding columns
            embed_cols = [f'dim{i:02d}' for i in range(64)]
            
            # Convert to dictionary {site_id: embedding_array}
            year_embeddings = {}
            for _, row in df.iterrows():
                site_id = str(row['site_id'])
                embedding = row[embed_cols].values.astype(np.float32)
                year_embeddings[site_id] = embedding
            
            embeddings_by_year[year] = year_embeddings
        
        if not embeddings_by_year:
            raise FileNotFoundError("No embedding files found")
        
        return embeddings_by_year
    
    def load_interpolated_observations(self) -> pd.DataFrame:
        """
        Load pre-interpolated observation data
        """
        interp_path = self.config.interpolated_data_path
        
        if not interp_path.exists():
            raise FileNotFoundError(f"Interpolated data not found: {interp_path}")
        
        # Read interpolated data (long format: site_id, date, depth, temp)
        interp_df = pd.read_csv(interp_path)
        interp_df['date'] = pd.to_datetime(interp_df['date'])
        interp_df['site_id'] = interp_df['site_id'].astype(str)
        
        # Filter by time range
        start_dt = pd.to_datetime(self.config.analysis_range[0])
        end_dt = pd.to_datetime(self.config.analysis_range[1])
        interp_df = interp_df[
            (interp_df['date'] >= start_dt) &
            (interp_df['date'] <= end_dt)
        ]
        
        print(f"Loaded interpolated observations: {len(interp_df)} records")
        print(f"Unique lakes: {interp_df['site_id'].nunique()}")
        print(f"Date range: {interp_df['date'].min()} to {interp_df['date'].max()}")
        
        return interp_df
    
    def get_common_lakes(self, metadata_df: pd.DataFrame, 
                        interp_obs_df: pd.DataFrame, 
                        embeddings_by_year: Dict,
                        all_glm_data: Dict) -> List[str]: 
        """Find lakes present in all data sources"""
        
        # Get lake sets from each source
        metadata_lakes = set(metadata_df['site_id'].astype(str))
        obs_lakes = set(interp_obs_df['site_id'].astype(str)) 
        
        # Get GLM lakes from all states
        glm_lakes = set()
        for state_data in all_glm_data.values():
            glm_lakes.update(state_data['site_ids'])
        
        # Lakes with embeddings in all years
        embed_lakes = None
        for year_embeddings in embeddings_by_year.values():
            year_lakes = set(year_embeddings.keys())
            if embed_lakes is None:
                embed_lakes = year_lakes
            else:
                embed_lakes = embed_lakes.intersection(year_lakes)
        
        if embed_lakes is None:
            embed_lakes = set()
        
        # Intersection of all sources
        common_lakes = metadata_lakes.intersection(obs_lakes).intersection(
            embed_lakes).intersection(glm_lakes)
        
        if len(common_lakes) == 0:
            raise ValueError("No lakes found in all data sources")
        
        return sorted(list(common_lakes))
    
    def load_all_data(self) -> Dict:
        """Load all data sources and find common lakes"""
        
        # Load each data source
        metadata_df = self.load_static_features()
        all_glm_data = self.load_glm_predictions()
        embeddings_by_year = self.load_satellite_embeddings()
        
        # Load interpolated observations
        interp_observations_df = self.load_interpolated_observations()
        lake_depth_info = self.get_lake_depth_info_from_observations(interp_observations_df) 
        
        # Find common lakes
        common_lakes = self.get_common_lakes(
            metadata_df, interp_observations_df, embeddings_by_year, all_glm_data
        )
        
        # Filter metadata to common lakes
        metadata_df = metadata_df[metadata_df['site_id'].isin(common_lakes)]
        
        # Filter observations to common lakes
        common_obs_df = interp_observations_df[interp_observations_df['site_id'].isin(common_lakes)]
        n_obs_records = len(common_obs_df)
        n_unique_dates = common_obs_df['date'].nunique()
        n_unique_lake_dates = common_obs_df.groupby(['site_id', 'date']).ngroups

        print(f"\nData loading complete")
        print(f"Common lakes: {len(common_lakes)}")
        print(f"Observation statistics for common lakes:")
        print(f"  Total observation records: {n_obs_records:,}")
        print(f"  Unique dates: {n_unique_dates}")
        print(f"  Unique lake-date combinations: {n_unique_lake_dates:,}")
        print(f"  Average obs per lake-date: {n_obs_records/n_unique_lake_dates:.1f}")
        
        return {
            'metadata': metadata_df,
            'glm_data': all_glm_data,
            'lake_depth_info': lake_depth_info, 
            'embeddings': embeddings_by_year,
            'observations': interp_observations_df, 
            'common_lakes': common_lakes,
            'depth_grid': self.global_depth_grid  # Global depth grid for all lakes
        }
