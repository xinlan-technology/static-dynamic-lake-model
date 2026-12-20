"""Compute the inputs of the performance figures and the prediction intervals, and save the evaluation tables."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lake_model.evaluation.metrics import calculate_ensemble_site_metrics
from lake_model.evaluation.uncertainty import create_prediction_interval_tables
from lake_model.config import ENCODER_TYPES
from lake_model.io_utils import print_banner, write_csv_atomic


@dataclass(frozen=True)
class EvaluationArtifacts:
    """Values needed to render the performance figures."""

    depth_grid: np.ndarray
    sample_counts: dict
    test_lake_counts: np.ndarray
    learned_weights: np.ndarray
    selected_candidate: str
    rmse_by_depth: dict
    site_rmse: pd.DataFrame


class PerformanceEvaluator:
    """Compute the figure inputs and write the evaluation tables."""

    def __init__(self, inference_artifacts):
        self.depth_grid = inference_artifacts.depth_grid
        self.sample_counts = inference_artifacts.sample_counts
        self.test_lake_counts = inference_artifacts.test_lake_counts
        self.learned_weights = inference_artifacts.learned_weights
        self.selected_candidate = inference_artifacts.selected_candidate
        self.predictions_df = inference_artifacts.predictions_df
        self.metadata = inference_artifacts.metadata
        self.glm_matched_predictions = inference_artifacts.glm_matched_predictions
        self.validation_predictions_df = inference_artifacts.validation_predictions_df

    def compute_metrics(self):
        """Compute the pooled RMSE on T by depth of each predictor, and the ensemble RMSE of each T waterbody."""
        print_banner('Computing Metrics')

        self.rmse_by_depth = {}
        num_depths = len(self.depth_grid)
        for model_name in (*ENCODER_TYPES, 'ensemble'):
            squared_errors = (
                self.predictions_df[f'pred_{model_name}']
                - self.predictions_df['true_temp']
            ) ** 2
            depth_mse = squared_errors.groupby(
                self.predictions_df['depth_idx']
            ).mean()
            self.rmse_by_depth[model_name] = np.sqrt(
                depth_mse.reindex(range(num_depths))
            ).to_numpy()

        self.site_rmse = calculate_ensemble_site_metrics(
            self.predictions_df,
            self.metadata,
        )
        print(f"  Sites with RMSE: {len(self.site_rmse)}")
        print(
            f"  Mean per-site RMSE: "
            f"{self.site_rmse['rmse'].mean():.2f}°C"
        )

    def compute_prediction_intervals(self):
        """Calibrate the prediction intervals on C and apply them to T."""
        print_banner('Computing Empirically Calibrated Prediction Intervals')
        interval_artifacts = create_prediction_interval_tables(
            self.validation_predictions_df,
            self.predictions_df,
        )
        self.prediction_intervals = interval_artifacts.intervals
        self.prediction_interval_calibration = interval_artifacts.calibration

    def save_evaluation_tables(self, output_dir):
        """Save the prediction, interval and calibration tables as CSV files."""
        tables = [
            ('test_predictions.csv', self.predictions_df),
            ('validation_predictions.csv', self.validation_predictions_df),
            ('glm_matched_predictions.csv', self.glm_matched_predictions),
            (
                'prediction_intervals.csv',
                self.prediction_intervals.sort_values(
                    ['site_id', 'date', 'depth_idx']
                ),
            ),
            (
                'prediction_interval_calibration.csv',
                self.prediction_interval_calibration,
            ),
        ]
        for filename, table in tables:
            write_csv_atomic(table, output_dir / filename)
            print(f"Saved: {output_dir / filename}")

    def get_figure_artifacts(self):
        """Return the inputs of PerformancePlotter."""
        return EvaluationArtifacts(
            depth_grid=self.depth_grid,
            sample_counts=self.sample_counts,
            test_lake_counts=self.test_lake_counts,
            learned_weights=self.learned_weights,
            selected_candidate=self.selected_candidate,
            rmse_by_depth=self.rmse_by_depth,
            site_rmse=self.site_rmse,
        )

    def run(self, table_output_dir):
        """Compute the metrics and intervals, write the tables to table_output_dir and return the figure inputs."""
        self.compute_metrics()
        self.compute_prediction_intervals()
        self.save_evaluation_tables(table_output_dir)
        return self.get_figure_artifacts()
