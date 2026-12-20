"""Load GLM file inventories, observations, satellite embeddings and lake metadata."""

import numpy as np
import pandas as pd
from typing import Dict, List
from lake_model.data.glm import validate_depth_grids


# HydroLAKES static model inputs, in input order
HYDROLAKES_FEATURES = [
    'Lake_type', 'Lake_area', 'Shore_len', 'Shore_dev',
    'Vol_total', 'Depth_avg', 'Dis_avg', 'Res_time',
    'Elevation', 'Slope_100', 'Wshd_area', 'Pour_long', 'Pour_lat'
]


class MultiStateDataLoader:
    """Load the data sources of all configured states."""

    def __init__(self, config):
        self.config = config.fixed
        self.states = config.fixed.states
        self.max_n_depths = config.fixed.max_n_depths

    def load_static_features(self) -> pd.DataFrame:
        """Return NLDAS file references and HydroLAKES features for the sites present in both tables."""
        metadata_path = self.config.base_path / 'lake_metadata.csv'
        metadata_df = pd.read_csv(metadata_path, dtype={'site_id': str})
        metadata_df['site_id'] = metadata_df['site_id'].astype(str)

        hydrolakes_df = pd.read_csv(self.config.hydrolakes_path, dtype={'site_id': str})
        hydrolakes_df['site_id'] = hydrolakes_df['site_id'].astype(str)

        nldas_cols = []
        if 'driver_nldas_filepath' in metadata_df.columns:
            nldas_cols.append('driver_nldas_filepath')
        if 'driver_nldas_zipfile' in metadata_df.columns:
            nldas_cols.append('driver_nldas_zipfile')

        merged_df = pd.merge(
            metadata_df[['site_id'] + nldas_cols],
            hydrolakes_df[['site_id'] + HYDROLAKES_FEATURES],
            on='site_id',
            how='inner'
        )

        print(f"Metadata sites: {len(metadata_df)}")
        print(f"HydroLAKES matched sites: {len(hydrolakes_df)}")
        print(f"Final merged sites: {len(merged_df)}")

        return merged_df

    def load_glm_inventory(self) -> Dict:
        """Return each state's GLM inventory (path, sites, dates, depths) without reading temperatures.

        Dates are those within data_range and the analysis months; depths are cut to max_n_depths.
        Also sets global_depth_grid, the longest state grid; every state's grid must be its leading part.
        """
        import xarray as xr
        all_glm_data = {}

        for state in self.states:
            file_path = self.config.base_path / f'lake_temp_preds_GLM_NLDAS_{state}.nc'

            if not file_path.exists():
                raise FileNotFoundError(
                    f"GLM file not found for {state}: {file_path}. "
                    "All configured states are required."
                )

            with xr.open_dataset(file_path) as ds:
                if not {'temp', 'site_id', 'depth', 'time'}.issubset(ds.variables):
                    raise ValueError(f'{state}: GLM file must contain temp, site_id, depth and time')
                if ds.site_id.ndim != 1:
                    raise ValueError(f'{state}: GLM site_id must be one-dimensional')
                site_dimension = ds.site_id.dims[0]
                if set(ds.temp.dims) != {'depth', site_dimension, 'time'} or ds.temp.ndim != 3:
                    raise ValueError(f'{state}: expected a depth/site/time GLM temperature array')

                times = pd.to_datetime(ds.time.values)
                start_date = pd.to_datetime(self.config.data_range[0])
                end_date = pd.to_datetime(self.config.data_range[1])

                time_mask = (times >= start_date) & (times <= end_date)

                month_mask = times.month.isin(self.config.analysis_months)
                time_mask = time_mask & month_mask

                if not time_mask.any():
                    raise ValueError(
                        f"No GLM dates within the configured data range and analysis months for {state}"
                    )

                site_ids = [sid.decode('utf-8') if isinstance(sid, bytes) else str(sid)
                        for sid in ds.site_id.values]

                n_depths_state = min(ds.sizes['depth'], self.max_n_depths)

                depths = ds.depth.values[:n_depths_state]

                units = str(ds.depth.attrs.get('units', '')).strip().lower()
                if units and units not in ('m', 'meter', 'meters', 'metre', 'metres'):
                    raise ValueError(f"{state}: expected depth units in meters, got {units!r}")
                if len(set(site_ids)) != len(site_ids) or times.has_duplicates or times.hasnans:
                    raise ValueError(f"{state}: GLM site IDs and dates must be unique")

                glm_data = {
                    'path': file_path,
                    'site_dimension': site_dimension,
                    'time_indices': np.flatnonzero(time_mask),
                    'depths': depths,
                    'times': times[time_mask],
                    'site_ids': site_ids,
                    'n_depths': n_depths_state,
                }

                all_glm_data[state] = glm_data

                print(f"Loaded {state}: {len(site_ids)} sites, {n_depths_state} depth layers")

        self.global_depth_grid = validate_depth_grids(all_glm_data)
        print(f"Validated GLM inventories: {len(all_glm_data)} states (temperatures read on demand)")

        return all_glm_data

    def get_lake_depth_info_from_observations(self, observations: pd.DataFrame) -> Dict:
        """Return {site_id: {'observed_max_depth': deepest depth (m) of all the site's observation rows}}."""
        max_depths = observations.groupby('site_id')['depth'].max()
        return {
            str(site_id): {'observed_max_depth': observed_max_depth}
            for site_id, observed_max_depth in zip(max_depths.index, max_depths.to_numpy())
        }

    def load_satellite_embeddings(self) -> Dict:
        """Return {year: {site_id: float32 embedding [64]}} for 2017-2021."""
        embeddings_by_year = {}

        for year in range(2017, 2022):
            embedding_file = self.config.embedding_path / f'lake_embeddings_{year}.csv'

            if not embedding_file.exists():
                raise FileNotFoundError(
                    f"Embedding file not found for {year}: {embedding_file}"
                )

            df = pd.read_csv(embedding_file, dtype={'site_id': str})

            embed_cols = [f'dim{i:02d}' for i in range(64)]

            year_embeddings = {}
            for _, row in df.iterrows():
                site_id = str(row['site_id'])
                embedding = row[embed_cols].values.astype(np.float32)
                year_embeddings[site_id] = embedding

            embeddings_by_year[year] = year_embeddings

        return embeddings_by_year

    def load_observations(self) -> pd.DataFrame:
        """Return the prepared observations, at their grid depths, within the analysis range and analysis months."""
        observations_path = self.config.observations_path

        if not observations_path.exists():
            raise FileNotFoundError(f"Observation data not found: {observations_path}")

        # Long format: site_id, date, depth, temp
        observations = pd.read_csv(observations_path, dtype={'site_id': str})
        observations['date'] = pd.to_datetime(observations['date'])
        observations['site_id'] = observations['site_id'].astype(str)

        start_dt = pd.to_datetime(self.config.analysis_range[0])
        end_dt = pd.to_datetime(self.config.analysis_range[1])
        observations = observations[
            (observations['date'] >= start_dt) &
            (observations['date'] <= end_dt)
        ].copy()

        allowed_months = tuple(
            int(month) for month in self.config.analysis_months
        )

        records_before_month_filter = len(observations)
        observations = observations[
            observations['date'].dt.month.isin(allowed_months)
        ].copy()
        records_removed = records_before_month_filter - len(observations)
        if observations.empty:
            raise ValueError(
                "No observations remain after applying the analysis range "
                "and analysis month filter"
            )

        print(f"Loaded filtered observations: {len(observations)} records")
        print(
            f"Analysis month filter {allowed_months}: "
            f"retained {len(observations)} of {records_before_month_filter} "
            f"records; removed {records_removed}"
        )
        print(f"Unique sites: {observations['site_id'].nunique()}")
        print(f"Date range: {observations['date'].min()} to {observations['date'].max()}")

        return observations

    def get_common_lakes(self, metadata_df: pd.DataFrame,
                        observations: pd.DataFrame,
                        embeddings_by_year: Dict,
                        all_glm_data: Dict) -> List[str]:
        """Return the sorted site IDs present in every data source."""
        metadata_lakes = set(metadata_df['site_id'].astype(str))
        obs_lakes = set(observations['site_id'].astype(str))

        glm_lakes = set()
        for state_data in all_glm_data.values():
            glm_lakes.update(state_data['site_ids'])

        embed_lakes = None
        for year_embeddings in embeddings_by_year.values():
            year_lakes = set(year_embeddings.keys())
            if embed_lakes is None:
                embed_lakes = year_lakes
            else:
                embed_lakes = embed_lakes.intersection(year_lakes)

        common_lakes = metadata_lakes.intersection(obs_lakes).intersection(
            embed_lakes).intersection(glm_lakes)

        if len(common_lakes) == 0:
            raise ValueError("No sites found in all data sources")

        return sorted(common_lakes)

    def load_all_data(self) -> Dict:
        """Load all data sources and the site IDs common to them."""
        metadata_df = self.load_static_features()
        all_glm_data = self.load_glm_inventory()
        embeddings_by_year = self.load_satellite_embeddings()

        observations = self.load_observations()
        lake_depth_info = self.get_lake_depth_info_from_observations(observations)

        common_lakes = self.get_common_lakes(
            metadata_df, observations, embeddings_by_year, all_glm_data
        )

        metadata_df = metadata_df[metadata_df['site_id'].isin(common_lakes)]

        common_obs_df = observations[observations['site_id'].isin(common_lakes)]
        n_obs_records = len(common_obs_df)
        n_unique_dates = common_obs_df['date'].nunique()
        n_unique_site_dates = common_obs_df.groupby(['site_id', 'date']).ngroups

        print("\nData loading complete")
        print(f"Common sites: {len(common_lakes)}")
        print("Observation statistics for common sites:")
        print(f"  Total observation records: {n_obs_records:,}")
        print(f"  Unique dates: {n_unique_dates}")
        print(f"  Unique site-date combinations: {n_unique_site_dates:,}")
        print(f"  Average obs per site-date: {n_obs_records/n_unique_site_dates:.1f}")

        return {
            'metadata': metadata_df,
            'glm_data': all_glm_data,
            'lake_depth_info': lake_depth_info,
            'embeddings': embeddings_by_year,
            'observations': common_obs_df,
            'common_lakes': common_lakes,
            'depth_grid': self.global_depth_grid  # longest state depth grid (m), used for all sites
        }
