"""Daily lake temperature predictions and prediction intervals for the analysis months of 2017-2021."""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm

from lake_model.checkpoints import load_base_models, load_selected_ensemble
from lake_model.config import Config, ENCODER_TYPES
from lake_model.data.datasets import preprocess_static_features
from lake_model.data.loading import HYDROLAKES_FEATURES, MultiStateDataLoader
from lake_model.data.preprocessing import NLDASProcessor
from lake_model.evaluation.uncertainty import load_prediction_calibration, prediction_bounds
from lake_model.experiment.protocol import load_protocol
from lake_model.experiment.workflow import step
from lake_model.io_utils import print_banner, write_csv_atomic, write_npy_atomic


class LakeTemperatureSimulator:
    """Predict the temperature profile of every common site on every date."""

    def __init__(self, config, device):
        self.config = config
        self.device = device

    def load_models(self):
        """Load the four final base models, the selected ensemble and the interval calibration."""
        print_banner("Loading Models")

        self.base_models, checkpoints = load_base_models(self.config, self.device)
        # load_base_models requires the four checkpoints to share their normalization statistics
        self.norm_stats = checkpoints[ENCODER_TYPES[0]]['normalization_stats']
        for encoder_type in ENCODER_TYPES:
            print(f"  {encoder_type.upper()}: loaded")

        self.ensemble_model, selected = load_selected_ensemble(
            self.config,
            self.device,
        )
        self.ensemble_depth_grid = np.asarray(selected['depth_grid'])
        self.input_ranges = selected['input_ranges']
        print('Selected predictor:', selected['selected_candidate'])
        self.interval_calibration = load_prediction_calibration(
            self.config.fixed.output_path, self.ensemble_depth_grid,
        )
        print('  Predictor and empirical interval calibration loaded')

        print(f"\n  Loaded {len(self.base_models)}/4 base models")

    def load_data(self):
        """Load all required data and map sites to NLDAS files; call after load_models."""
        print_banner("Loading Data")

        self.data = MultiStateDataLoader(self.config).load_all_data()
        self.depth_grid = self.data['depth_grid']
        if (np.asarray(self.depth_grid).shape != self.ensemble_depth_grid.shape
                or not np.allclose(self.depth_grid, self.ensemble_depth_grid, rtol=0.0, atol=1e-8)):
            raise ValueError("Checkpoint and simulation depth grids do not match")

        self.preprocessor = NLDASProcessor(self.config, self.data['metadata'])
        self.preprocessor.build_site_mapping()

        print(f"  Common sites: {len(self.data['common_lakes'])}")
        print("  Years: 2017-2021")
        print(f"  Months: {list(self.config.fixed.analysis_months)}")

    def _normalize_features(self, static: np.ndarray, met: np.ndarray,
                            embed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize features with the checkpoint statistics."""
        static_norm = (static - self.norm_stats['static_mean']) / self.norm_stats['static_std']
        met_norm = (met - self.norm_stats['met_mean']) / self.norm_stats['met_std']
        embed_norm = (embed - self.norm_stats['embedding_mean']) / self.norm_stats['embedding_std']

        return static_norm.astype(np.float32), met_norm.astype(np.float32), embed_norm.astype(np.float32)

    def generate_all_dates(self) -> List[pd.Timestamp]:
        """Return every date of the configured analysis months in 2017-2021, by year then month."""
        month_starts = (
            pd.Timestamp(year=year, month=month, day=1)
            for year in range(2017, 2022)
            for month in self.config.fixed.analysis_months
        )
        return [
            date
            for start in month_starts
            for date in pd.date_range(start, periods=start.days_in_month)
        ]

    def create_sample(self, site_id: str, date: pd.Timestamp, static_features: np.ndarray) -> Dict:
        """Return the sample of one site and date, or None without a complete, finite weather window ending on date.

        static_features: the lake's HydroLAKES inputs after preprocess_static_features, before normalization.
        """
        met_features = self.preprocessor.get_features_for_date(site_id, date)
        if met_features is None:
            return None

        # Common sites have embeddings for every year 2017-2021
        static_norm, met_norm, embed_norm = self._normalize_features(
            static_features, met_features, self.data['embeddings'][date.year][site_id]
        )

        return {
            'date': date,
            'static_features': static_norm,
            'met_features': met_norm,
            'embedding': embed_norm,
            'air_temperature': float(met_features[-1, 2]),  # AirTemp on the target date
            'outside_training_ranges': any(
                np.any((values < np.asarray(self.input_ranges[key]['min'])) |
                       (values > np.asarray(self.input_ranges[key]['max'])))
                for key, values in [('static_features', static_features), ('met_features', met_features),
                                    ('embedding', self.data['embeddings'][date.year][site_id])]
            ),
        }

    def predict_batch(self, samples: List[Dict]) -> Dict[str, np.ndarray]:
        """Return the ensemble prediction 'temp' and interval bounds 'lower' and 'upper' [batch_size, num_depths].

        samples: a non-empty list of create_sample results.
        """
        batch = {
            key: torch.FloatTensor(np.stack([s[key] for s in samples])).to(self.device)
            for key in ('static_features', 'met_features', 'embedding')
        }

        with torch.no_grad():
            model_preds = [
                self.base_models[encoder_type](batch)
                for encoder_type in ENCODER_TYPES
            ]
            stacked = torch.stack(model_preds, dim=1)
            batch_size, num_models, num_depths = stacked.shape
            ensemble_input = stacked.reshape(batch_size, num_models * num_depths)
            predictions = self.ensemble_model(ensemble_input)

        center = predictions.cpu().numpy()
        spread = stacked.std(dim=1, unbiased=False).cpu().numpy()
        lower, upper = prediction_bounds(
            center, spread, np.arange(center.shape[1]), self.interval_calibration,
        )
        return {'temp': center, 'lower': lower.astype(np.float32), 'upper': upper.astype(np.float32)}

    def _result_columns(self):
        """Return the column order of simulation_results.csv."""
        return [
            'site_id',
            'date',
            'max_depth',
            'air_temperature',
            'outside_training_ranges',
            *(f'{kind}_{depth:.2f}m' for kind in ('temp', 'lower', 'upper') for depth in self.depth_grid),
        ]

    def run_simulation(self, batch_size: int = 256) -> pd.DataFrame:
        """Return one row per common site and date, in _result_columns() order.

        Depths deeper than the site's observed maximum depth are NaN.
        """
        print_banner("Running Simulation")

        all_dates = self.generate_all_dates()
        sites = self.data['common_lakes']

        print(f"  Sites: {len(sites)}")
        print(f"  Dates: {len(all_dates)}")
        print(f"  Total combinations: {len(sites) * len(all_dates):,}")

        metadata = self.data['metadata'].set_index('site_id')
        if not metadata.index.is_unique:
            raise ValueError("Site metadata contain duplicate site IDs")
        results = []

        for site_id in tqdm(sites, desc="Processing sites"):
            static_features = preprocess_static_features(
                metadata.loc[site_id, HYDROLAKES_FEATURES].to_numpy(dtype=np.float32)
            )
            observed_max_depth = self.data['lake_depth_info'][site_id]['observed_max_depth']
            site_samples = []
            for date in all_dates:
                sample = self.create_sample(site_id, date, static_features)
                if sample is None:
                    raise ValueError(f"No complete weather window for {site_id} on {date:%Y-%m-%d}")
                site_samples.append(sample)

            for i in range(0, len(site_samples), batch_size):
                batch_samples = site_samples[i:i+batch_size]
                predictions = self.predict_batch(batch_samples)
                frame = pd.DataFrame({
                    'site_id': site_id, 'date': [sample['date'] for sample in batch_samples],
                    'max_depth': observed_max_depth,
                    'air_temperature': [sample['air_temperature'] for sample in batch_samples],
                    'outside_training_ranges': [sample['outside_training_ranges'] for sample in batch_samples],
                })
                columns = {}
                for kind, values in predictions.items():
                    for depth_idx, depth in enumerate(self.depth_grid):
                        columns[f'{kind}_{depth:.2f}m'] = (
                            values[:, depth_idx] if depth <= observed_max_depth
                            else np.full(len(frame), np.nan, dtype=np.float32)
                        )
                results.append(pd.concat([frame, pd.DataFrame(columns)], axis=1))

        results_df = pd.concat(results, ignore_index=True)[self._result_columns()]
        if len(results_df) != len(sites) * len(all_dates) or results_df.duplicated(['site_id', 'date']).any():
            raise RuntimeError("Simulation results do not hold each site and date exactly once")

        print(f"\n  Generated {len(results_df):,} predictions")

        return results_df

    def compute_aggregations(self, results_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Return the 'daily_mean' and 'monthly_spatial' tables.

        daily_mean: per date, over the sites predicted at each depth; monthly_spatial: per site, year and month.
        """
        print_banner("Computing Aggregations")

        results_df = results_df.copy()
        results_df['year'] = results_df['date'].dt.year
        results_df['month'] = results_df['date'].dt.month

        temp_cols = [f'temp_{d:.2f}m' for d in self.depth_grid]

        daily_mean = (
            results_df.groupby('date')[['air_temperature', *temp_cols]]
            .mean()
            .reset_index()
            .rename(columns={'air_temperature': 'AirTemp'})
        )
        daily_mean['year'] = daily_mean['date'].dt.year
        daily_mean['month'] = daily_mean['date'].dt.month
        daily_mean['day'] = daily_mean['date'].dt.day

        print(f"  Daily mean: {len(daily_mean)} records")

        monthly_spatial = results_df.groupby(['site_id', 'year', 'month'])[temp_cols].mean().reset_index()

        print(f"  Monthly spatial: {len(monthly_spatial)} records")

        return {
            'daily_mean': daily_mean,
            'monthly_spatial': monthly_spatial
        }

    def simulation_metadata(self) -> pd.DataFrame:
        """Return the site_metadata.csv table: attributes, observed maximum depth, Hylak_id and role of each site."""
        metadata_columns = [
            'site_id',
            'Pour_long',
            'Pour_lat',
            'Depth_avg',
            'Lake_area',
            'Elevation',
            'Res_time',
            'Vol_total',
        ]
        metadata = self.data['metadata'][metadata_columns].copy()
        metadata['max_depth'] = metadata['site_id'].map(
            lambda site_id: self.data['lake_depth_info'][site_id]['observed_max_depth']
        )
        roles = pd.DataFrame(load_protocol(self.config)['lakes']).set_index('site_id')
        metadata['Hylak_id'] = metadata.site_id.map(roles.Hylak_id)
        metadata['data_role'] = metadata.site_id.map(roles.role)
        return metadata.sort_values('site_id').reset_index(drop=True)

    def write_products(self, results_df: pd.DataFrame, output_dir: Path) -> Dict[str, pd.DataFrame]:
        """Write the predictions, their aggregations, the site metadata and the depth grid; return the aggregations."""
        results_path = output_dir / 'simulation_results.csv'
        write_csv_atomic(results_df, results_path)
        print(f"\n  Results saved to: {results_path}")
        print(f"  File size: {results_path.stat().st_size / 1024 / 1024:.1f} MB")

        aggregations = self.compute_aggregations(results_df)
        for name, table in aggregations.items():
            write_csv_atomic(table, output_dir / f'{name}.csv')
        print(f"\n  Aggregations saved to: {output_dir}")

        write_csv_atomic(self.simulation_metadata(), output_dir / 'site_metadata.csv')
        write_npy_atomic(self.depth_grid, output_dir / 'depth_grid.npy')
        return aggregations

    def run(self) -> Dict:
        """Simulate and write the product to <output_path>/simulation; return its tables."""
        self.load_models()
        self.load_data()
        results_df = self.run_simulation()
        aggregations = self.write_products(results_df, self.config.fixed.output_path / 'simulation')

        print_banner("Simulation Complete")
        return {'results': results_df, **aggregations}


def main():
    """Write the simulation product for every common site."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    simulator = LakeTemperatureSimulator(Config(), device)
    results = simulator.run()
    print("\nSummary:")
    print(f"  Total predictions: {len(results['results']):,}")
    print(f"  Daily aggregations: {len(results['daily_mean'])}")
    print(f"  Monthly spatial records: {len(results['monthly_spatial'])}")


if __name__ == "__main__":
    with step(Config()):
        main()
