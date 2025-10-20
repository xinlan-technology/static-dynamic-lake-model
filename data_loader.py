"""
Data loader for Minnesota lake temperature prediction
Handles GLM predictions, observations, embeddings, and metadata
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')


class MinnesotaDataLoader:
    """Load and process Minnesota lake data"""
    
    def __init__(self, config):
        self.config = config.fixed  # Access fixed configuration
        self.state = 'MN'
        self.n_depths = 57  # Minnesota specific
        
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
    
    def load_glm_predictions(self) -> Tuple[Dict, Dict]:
        """
        Load GLM predictions for Minnesota
        Returns: (glm_data_dict, lake_min_depths_dict)
        """
        file_path = self.config.base_path / f'lake_temp_preds_GLM_NLDAS_{self.state}.nc'
        
        if not file_path.exists():
            raise FileNotFoundError(f"GLM file not found: {file_path}")
        
        with xr.open_dataset(file_path) as ds:
            # Time filtering
            times = pd.to_datetime(ds.time.values)
            start_date = pd.to_datetime(self.config.data_range[0])
            end_date = pd.to_datetime(self.config.data_range[1])
            
            time_mask = (times >= start_date) & (times <= end_date)

            # Summer filtering - only keep June, July, August
            summer_mask = times.month.isin(self.config.summer_months)
            time_mask = time_mask & summer_mask

            if not time_mask.any():
                raise ValueError("No data in specified time range")
            
            ds_subset = ds.isel(time=time_mask)
            
            # Process site IDs
            site_ids = [sid.decode('utf-8') if isinstance(sid, bytes) else str(sid)
                       for sid in ds_subset.site_id.values]
            
            # Extract temperature data (57 layers for Minnesota)
            temp_values = ds_subset['temp'].values[:self.n_depths, :, :]
            depths = ds_subset.depth.values[:self.n_depths]
            
            # Validate depth layers
            assert len(depths) == self.n_depths, \
                f"Expected {self.n_depths} depths, got {len(depths)}"
            
            # Clean temperature values
            valid_mask = (temp_values >= -10) & (temp_values <= 50)
            temp_values = np.where(valid_mask, temp_values, np.nan)
            
            glm_data = {
                'temp': temp_values,  # [57, n_sites, n_times]
                'depths': depths,      # [57]
                'times': times[time_mask],
                'site_ids': site_ids
            }
            
            # Calculate minimum valid depth for each lake
            lake_min_depths = self._calculate_lake_min_depths(glm_data)
            
            return glm_data, lake_min_depths
    
    def _calculate_lake_min_depths(self, glm_data: Dict) -> Dict:
        """Calculate minimum valid depth for each lake"""
        lake_min_depths = {}
        
        temp_data = glm_data['temp']
        depths = glm_data['depths']
        site_ids = glm_data['site_ids']
        
        for site_idx, site_id in enumerate(site_ids):
            site_id = str(site_id)
            lake_temps = temp_data[:, site_idx, :]
            
            # Find maximum valid depth for each day
            daily_max_depths = []
            for time_idx in range(lake_temps.shape[1]):
                profile = lake_temps[:, time_idx]
                valid_mask = ~np.isnan(profile)
                
                if valid_mask.any():
                    last_valid_idx = np.where(valid_mask)[0][-1]
                    max_depth = depths[last_valid_idx]
                    daily_max_depths.append(max_depth)
            
            # Minimum of all daily maximum depths
            if daily_max_depths:
                lake_min_depths[site_id] = min(daily_max_depths)
            else:
                lake_min_depths[site_id] = 0.0
        
        return lake_min_depths
    
    def load_satellite_embeddings(self) -> Dict:
        """Load satellite embeddings for 2017-2020"""
        embeddings_by_year = {}
        
        for year in range(2017, 2021):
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
    
    def load_observations(self) -> pd.DataFrame:
        """Load temperature observations"""
        obs_path = self.config.base_path / 'lake_temperature_observations.csv'
        observations_df = pd.read_csv(obs_path)
        
        # Convert dates
        observations_df['date'] = pd.to_datetime(observations_df['date'])
        
        # Filter by time range
        start_dt = pd.to_datetime(self.config.analysis_range[0])
        end_dt = pd.to_datetime(self.config.analysis_range[1])
        observations_df = observations_df[
            (observations_df['date'] >= start_dt) &
            (observations_df['date'] <= end_dt)
        ].copy()

        # Summer filtering - only keep June, July, August
        summer_mask = observations_df['date'].dt.month.isin(self.config.summer_months)
        observations_df = observations_df[summer_mask]
        
        print(f"Summer observations: {len(observations_df)} records")
        
        # Convert site_id to string
        observations_df['site_id'] = observations_df['site_id'].astype(str)
        
        return observations_df[['site_id', 'date', 'depth', 'temp']]
    
    def get_common_lakes(self, metadata_df: pd.DataFrame, 
                        observations_df: pd.DataFrame,
                        embeddings_by_year: Dict,
                        glm_data: Dict) -> List[str]:
        """Find lakes present in all data sources"""
        
        # Get lake sets from each source
        metadata_lakes = set(metadata_df['site_id'].astype(str))
        obs_lakes = set(observations_df['site_id'].astype(str))
        glm_lakes = set(glm_data['site_ids'])
        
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
        glm_data, lake_min_depths = self.load_glm_predictions()
        embeddings_by_year = self.load_satellite_embeddings()
        observations_df = self.load_observations()
        
        # Find common lakes
        common_lakes = self.get_common_lakes(
            metadata_df, observations_df, embeddings_by_year, glm_data
        )
        
        # Filter metadata to common lakes
        metadata_df = metadata_df[metadata_df['site_id'].isin(common_lakes)]
        
        print(f"Data loading complete")
        
        return {
            'metadata': metadata_df,
            'glm_data': glm_data,
            'lake_min_depths': lake_min_depths,
            'embeddings': embeddings_by_year,
            'observations': observations_df,
            'common_lakes': common_lakes
        }


# Test the loader
if __name__ == "__main__":
    from config import Config
    
    config = Config()
    loader = MinnesotaDataLoader(config)
    
    # Load all data
    data = loader.load_all_data()
    
    print(f"\nLoaded {len(data['common_lakes'])} lakes with complete data")