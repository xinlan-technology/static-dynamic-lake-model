"""
NLDAS meteorological data preprocessor for Minnesota lakes
Handles 90-day lookback weather data extraction
"""

import numpy as np
import pandas as pd
import re
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import pickle


class NLDASProcessor:
    """Process NLDAS meteorological data for Minnesota lakes"""
    
    def __init__(self, config, metadata_df):
        self.config = config.fixed
        self.metadata_df = metadata_df
        self.nldas_base = self.config.nldas_path
        self.lookback_days = self.config.lookback_days  # 90 days
        
        # Cache for loaded NLDAS files
        self.nldas_cache = {}
        self.cache_file = Path('./nldas_cache.pkl')
        
        # Mapping from site_id to NLDAS coordinates
        self.site_to_coord = {}
        
    def build_site_mapping(self, target_site_ids: List[str] = None):
        """Build mapping from site_id to NLDAS grid coordinates"""
        
        # Filter metadata for target sites if specified
        if target_site_ids:
            target_set = set(str(sid) for sid in target_site_ids)
            filtered_df = self.metadata_df[self.metadata_df['site_id'].isin(target_set)]
        else:
            filtered_df = self.metadata_df
        
        mapped_count = 0
        missing_count = 0
        
        for _, row in filtered_df.iterrows():
            site_id = str(row['site_id'])
            
            # Check if NLDAS filepath exists in metadata
            if 'driver_nldas_filepath' in row and pd.notna(row['driver_nldas_filepath']):
                filepath = row['driver_nldas_filepath']
                
                # Extract coordinates using regex
                # Pattern: NLDAS_x[123]_y[456].csv
                coord_pattern = r'x\[(\d+)\]_y\[(\d+)\]'
                match = re.search(coord_pattern, filepath)
                
                if match:
                    x_coord = match.group(1)
                    y_coord = match.group(2)
                    
                    # Determine which NLDAS folder to use
                    folder_name = 'meteorological_inputs_NLDAS_1'
                    if 'driver_nldas_zipfile' in row and pd.notna(row['driver_nldas_zipfile']):
                        if 'NLDAS_2' in str(row['driver_nldas_zipfile']):
                            folder_name = 'meteorological_inputs_NLDAS_2'
                    
                    self.site_to_coord[site_id] = {
                        'x': x_coord,
                        'y': y_coord,
                        'folder': folder_name,
                        'coord_key': f"{x_coord}_{y_coord}"
                    }
                    mapped_count += 1
                else:
                    missing_count += 1
            else:
                missing_count += 1
        
        print(f"Mapped {mapped_count} sites to NLDAS coordinates")
        if missing_count > 0:
            print(f"Warning: {missing_count} sites have no NLDAS mapping")
        
        return self.site_to_coord
    
    def load_nldas_file(self, coord_key: str, folder: str) -> pd.DataFrame:
        """Load a single NLDAS file and cache it"""
        
        # Check cache first
        if coord_key in self.nldas_cache:
            return self.nldas_cache[coord_key]
        
        # Parse coordinate key
        x, y = coord_key.split('_')
        
        # Build file path
        csv_path = self.nldas_base / folder / f"NLDAS_x[{x}]_y[{y}].csv"
        
        if not csv_path.exists():
            # Try alternative path formats
            csv_path = self.nldas_base / f"NLDAS_x[{x}]_y[{y}].csv"
            if not csv_path.exists():
                return None
        
        # Load CSV
        try:
            df = pd.read_csv(csv_path)
            
            # Process time column
            if 'time' in df.columns:
                df['date'] = pd.to_datetime(df['time'])
            elif 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            else:
                print(f"Warning: No time column in {csv_path}")
                return None
            
            # Sort by date
            df = df.sort_values('date')
            
            # Cache the dataframe
            self.nldas_cache[coord_key] = df
            
            return df
            
        except Exception as e:
            print(f"Error loading {csv_path}: {e}")
            return None
    
    def get_features_for_date(self, site_id: str, target_date, 
                             feature_cols: List[str] = None) -> Optional[np.ndarray]:
        """
        Extract 90-day meteorological features for a specific date
        
        Args:
            site_id: Lake site ID
            target_date: Target prediction date
            feature_cols: List of feature columns to extract
        
        Returns:
            Array of shape [90, n_features] or None if not available
        """
        
        site_id = str(site_id)
        
        # Check if site has NLDAS mapping
        if site_id not in self.site_to_coord:
            return None
        
        coord_info = self.site_to_coord[site_id]
        
        # Load NLDAS data
        nldas_df = self.load_nldas_file(coord_info['coord_key'], coord_info['folder'])
        if nldas_df is None:
            return None
        
        # Calculate date range (90 days before target date, inclusive)
        target_date = pd.to_datetime(target_date)
        start_date = target_date - timedelta(days=self.lookback_days - 1)
        end_date = target_date
        
        # Filter to date range
        mask = (nldas_df['date'] >= start_date) & (nldas_df['date'] <= end_date)
        period_data = nldas_df[mask].copy()
        
        # Check if we have enough data
        if len(period_data) < self.lookback_days:
            return None
        
        # Take exactly 90 days
        period_data = period_data.tail(self.lookback_days)
        
        # Select feature columns
        if feature_cols is None:
            # Use all numeric columns except date
            feature_cols = [col for col in period_data.columns 
                          if col != 'date' and pd.api.types.is_numeric_dtype(period_data[col])]
        
        # Extract features
        features = period_data[feature_cols].values
        
        # Handle missing values
        if np.isnan(features).any():
            # Forward fill then backward fill
            features_df = pd.DataFrame(features)
            features_df = features_df.fillna(method='ffill').fillna(method='bfill')
            features = features_df.values
        
        return features.astype(np.float32)
    
    def save_cache(self):
        """Save cache to disk"""
        if self.nldas_cache:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self.nldas_cache, f)
            print(f"Saved NLDAS cache with {len(self.nldas_cache)} files")
    
    def load_cache(self):
        """Load cache from disk"""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, 'rb') as f:
                    self.nldas_cache = pickle.load(f)
                print(f"Loaded NLDAS cache with {len(self.nldas_cache)} files")
            except Exception as e:
                print(f"Could not load cache: {e}")
                self.nldas_cache = {}
    
    def process_batch(self, site_ids: List[str], dates: List, 
                     feature_cols: List[str] = None) -> Dict:
        """
        Process multiple sites and dates
        
        Returns:
            Dictionary with successfully processed samples
        """
        
        # First build mapping for all sites
        self.build_site_mapping(site_ids)
        
        # Load cache if exists
        self.load_cache()
        
        processed_samples = []
        failed_count = 0
        
        for site_id in site_ids:
            for date in dates:
                features = self.get_features_for_date(site_id, date, feature_cols)
                
                if features is not None:
                    processed_samples.append({
                        'site_id': site_id,
                        'date': date,
                        'met_features': features  # [90, n_features]
                    })
                else:
                    failed_count += 1
        
        # Save cache after processing
        self.save_cache()
        
        print(f"Processed {len(processed_samples)} samples")
        if failed_count > 0:
            print(f"Failed to process {failed_count} samples")
        
        return processed_samples


# Test the preprocessor
if __name__ == "__main__":
    from config import Config
    from data_loader import MinnesotaDataLoader
    
    # Load configuration and data
    config = Config()
    loader = MinnesotaDataLoader(config)
    data = loader.load_all_data()
    
    # Initialize preprocessor
    preprocessor = NLDASProcessor(config, data['metadata'])
    
    # Test with a few lakes
    test_lakes = data['common_lakes'][:5]
    test_dates = pd.date_range('2017-01-15', '2017-01-20', freq='D')
    
    print(f"\nTesting NLDAS preprocessing for {len(test_lakes)} lakes")
    
    # Process batch
    samples = preprocessor.process_batch(test_lakes, test_dates)
    
    if samples:
        print(f"\nSample output shape: {samples[0]['met_features'].shape}")
        print(f"Expected shape: [90, n_features]")