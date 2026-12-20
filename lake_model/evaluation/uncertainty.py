"""Empirically calibrate prediction intervals on C lake objects and apply them to T and to products."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import group_column, lake_balanced_weights, weighted_quantile


PREDICTION_INTERVAL_LEVEL = 0.90
# A depth layer of C with fewer lake objects or observations than these is pooled with adjacent layers
MIN_DEPTH_CALIBRATION_LAKES = 10
MIN_DEPTH_CALIBRATION_OBSERVATIONS = 30
MINIMUM_SCALE = 1e-6  # degC, lower bound of uncertainty_scale
SCALE_TERTILES = ('low', 'middle', 'high')
KEY_COLUMNS = ('site_id', 'date', 'depth_idx')
BASE_PREDICTION_COLUMNS = tuple(
    f'pred_{encoder_type}' for encoder_type in ENCODER_TYPES
)


@dataclass(frozen=True)
class PredictionIntervalArtifacts:
    """Row-level intervals and their calibration."""

    intervals: pd.DataFrame
    calibration: pd.DataFrame


def _prepare_predictions(predictions, split_name):
    """Select the interval columns, parse the dates, and check that values are finite and keys unique."""
    required = [
        *KEY_COLUMNS,
        'depth_value',
        'true_temp',
        'pred_ensemble',
        *BASE_PREDICTION_COLUMNS,
        'Hylak_id',
    ]
    data = predictions[required].copy()
    if (data['site_id'].str.strip() == '').any():
        raise ValueError(f"{split_name} predictions contain empty site_id")

    data['date'] = pd.to_datetime(data['date'])

    numeric_columns = [
        'depth_idx',
        'depth_value',
        'true_temp',
        'pred_ensemble',
        *BASE_PREDICTION_COLUMNS,
    ]
    numeric_values = data[numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{split_name} uncertainty inputs must contain only finite values"
        )

    if data.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{split_name} prediction keys must be unique")
    return data


def _add_model_spread(data):
    """Add model_spread: the population standard deviation of the four encoder predictions."""
    data = data.copy()
    base_predictions = data[
        list(BASE_PREDICTION_COLUMNS)
    ].to_numpy(dtype=np.float64)
    data['model_spread'] = np.std(base_predictions, axis=1, ddof=0)
    return data


def _residual_components(data):
    """Return the lake-weighted mean squared residual and spread, and the residual term sqrt(max(difference, 0))."""
    weights = lake_balanced_weights(data)
    residuals = (
        data['true_temp'].to_numpy(dtype=np.float64)
        - data['pred_ensemble'].to_numpy(dtype=np.float64)
    )
    spread = data['model_spread'].to_numpy(dtype=np.float64)
    residual_mse = float(np.sum(weights * residuals ** 2))
    spread_mse = float(np.sum(weights * spread ** 2))
    residual_floor = float(np.sqrt(max(residual_mse - spread_mse, 0.0)))
    return residual_mse, spread_mse, residual_floor


def _residual_quantile(data, interval_level):
    """Return the lake-weighted quantile of the absolute ensemble residuals."""
    return weighted_quantile(
        (data['true_temp'] - data['pred_ensemble']).abs(),
        lake_balanced_weights(data), interval_level,
    )


def _pooled_depth_windows(validation):
    """Map each depth layer of C to the window of adjacent layers pooled for it, or to None if all of C is too small.

    A window holds at least MIN_DEPTH_CALIBRATION_LAKES lake objects and MIN_DEPTH_CALIBRATION_OBSERVATIONS rows.
    """
    lakes = validation.groupby('depth_idx')[group_column(validation)].unique()
    counts = validation.groupby('depth_idx').size()

    def enough(low, high):
        return (len(set().union(*lakes.iloc[low:high + 1])) >= MIN_DEPTH_CALIBRATION_LAKES
                and counts.iloc[low:high + 1].sum() >= MIN_DEPTH_CALIBRATION_OBSERVATIONS)

    windows, last = {}, len(lakes) - 1
    for position, depth_idx in enumerate(lakes.index):
        low = high = position
        # Widen alternately, shallower first, until the pooled rows suffice or all layers are pooled
        while not enough(low, high) and (low > 0 or high < last):
            if low > 0 and (position - low <= high - position or high == last):
                low -= 1
            else:
                high += 1
        windows[int(depth_idx)] = lakes.index[low:high + 1] if enough(low, high) else None
    return windows


def at_nearest_calibrated(values, depth_indices):
    """Look up {depth_idx: value} at depth_indices; a missing index takes the nearest one (shallower on ties)."""
    values = pd.Series(values).sort_index()
    distance = np.abs(np.asarray(depth_indices, dtype=int)[..., None] - values.index.to_numpy(int))
    return values.to_numpy()[distance.argmin(axis=-1)]


def _fit_calibration(validation, interval_level):
    """Fit on C: residual terms by depth, the factor q, comparator half-widths and the tertile edges of the scale."""
    validation = _add_model_spread(validation)
    if validation[group_column(validation)].nunique() < 2:
        raise ValueError("At least two validation lakes are required")

    global_residual_mse, global_spread_mse, global_floor = (
        _residual_components(validation)
    )
    calibration_rows = [{
        'scope': 'overall',
        'depth_idx': np.nan,
        'depth_value': np.nan,
        'n_lakes': int(validation[group_column(validation)].nunique()),
        'n_observations': int(len(validation)),
        'lake_balanced_residual_rmse': np.sqrt(global_residual_mse),
        'lake_balanced_model_spread_rms': np.sqrt(global_spread_mse),
        'residual_floor': global_floor,
        'floor_source': 'global',
    }]
    floors, floor_sources, half_widths = {}, {}, {}
    for depth_idx, window in _pooled_depth_windows(validation).items():
        group = validation.loc[validation['depth_idx'] == depth_idx]
        pooled = validation if window is None else validation.loc[validation['depth_idx'].isin(window)]
        residual_mse, spread_mse, _ = _residual_components(group)
        floors[depth_idx] = _residual_components(pooled)[2]
        floor_sources[depth_idx] = (
            'global_fallback' if window is None else 'depth' if len(window) == 1 else 'pooled_adjacent'
        )
        half_widths[depth_idx] = _residual_quantile(pooled, interval_level)
        calibration_rows.append({
            'scope': 'depth',
            'depth_idx': depth_idx,
            'depth_value': float(group['depth_value'].iloc[0]),
            'n_lakes': int(group[group_column(group)].nunique()),
            'n_observations': int(len(group)),
            'lake_balanced_residual_rmse': np.sqrt(residual_mse),
            'lake_balanced_model_spread_rms': np.sqrt(spread_mse),
            'residual_floor': floors[depth_idx],
            'floor_source': floor_sources[depth_idx],
            'pooled_depth_min': float(pooled['depth_value'].min()),
            'pooled_depth_max': float(pooled['depth_value'].max()),
            'pooled_n_lakes': int(pooled[group_column(pooled)].nunique()),
            'pooled_n_observations': int(len(pooled)),
        })

    validation['residual_floor'] = validation['depth_idx'].map(floors)
    validation['uncertainty_scale'] = np.maximum(
        np.sqrt(
            validation['model_spread'].to_numpy() ** 2
            + validation['residual_floor'].to_numpy() ** 2
        ),
        MINIMUM_SCALE,
    )
    scores = np.abs(
        validation['true_temp'].to_numpy()
        - validation['pred_ensemble'].to_numpy()
    ) / validation['uncertainty_scale'].to_numpy()
    weights = lake_balanced_weights(validation)
    calibration_q = weighted_quantile(scores, weights, interval_level)

    calibration = pd.DataFrame(calibration_rows)
    calibration['calibration_q'] = calibration_q
    calibration['interval_level'] = interval_level
    calibration['constant_half_width'] = _residual_quantile(validation, interval_level)

    return {
        'calibration': calibration,
        'floors': floors, 'floor_sources': floor_sources,
        'calibration_q': calibration_q, 'half_widths': half_widths,
        'scale_edges': [weighted_quantile(validation['uncertainty_scale'], weights, p) for p in (1 / 3, 2 / 3)],
    }


def _apply_calibration(test, fit, interval_level):
    """Apply the calibration to the T rows: bounds, width and coverage of the spread_plus_floor intervals."""
    test = _add_model_spread(test)
    test['residual_floor'] = at_nearest_calibrated(fit['floors'], test['depth_idx'])
    test['floor_source'] = test['depth_idx'].map(fit['floor_sources']).fillna('nearest_calibrated')
    test['uncertainty_scale'] = np.maximum(
        np.hypot(test['model_spread'], test['residual_floor']), MINIMUM_SCALE,
    )
    # prediction_bounds also gives the bounds of the simulation product
    test['interval_lower'], test['interval_upper'] = prediction_bounds(
        test['pred_ensemble'], test['model_spread'], test['depth_idx'], fit['calibration'],
    )
    test['interval_width'] = 2 * fit['calibration_q'] * test['uncertainty_scale']
    test['covered'] = test['true_temp'].between(test['interval_lower'], test['interval_upper'])
    test['calibration_q'] = fit['calibration_q']
    test['interval_level'] = interval_level
    return test.drop(columns=list(BASE_PREDICTION_COLUMNS))


def _fixed_width_intervals(intervals, method, half_width):
    """Replace the bounds with center +/- half_width, without the model spread."""
    data = intervals.assign(
        method=method,
        interval_lower=intervals['pred_ensemble'] - half_width,
        interval_upper=intervals['pred_ensemble'] + half_width,
        interval_width=2 * half_width,
        residual_floor=np.nan, uncertainty_scale=np.nan, calibration_q=np.nan,
    )
    return data.assign(covered=data['true_temp'].between(data['interval_lower'], data['interval_upper']))


def create_prediction_interval_tables(validation_predictions, test_predictions):
    """Calibrate the intervals on C and apply them to T; return the T intervals and the calibration table.

    The T intervals hold three methods: spread_plus_floor and the two residual-quantile comparators.
    """
    validation = _prepare_predictions(validation_predictions, 'validation')
    test = _prepare_predictions(test_predictions, 'test')
    if set(validation[group_column(validation)]).intersection(test[group_column(test)]):
        raise ValueError("Validation and test lakes must be disjoint")

    fit = _fit_calibration(validation, PREDICTION_INTERVAL_LEVEL)
    calibration = fit['calibration']
    intervals = _apply_calibration(test, fit, PREDICTION_INTERVAL_LEVEL)
    intervals['method'] = 'spread_plus_floor'
    intervals['scale_tertile'] = pd.Categorical.from_codes(
        np.searchsorted(fit['scale_edges'], intervals['uncertainty_scale'], side='left'), SCALE_TERTILES,
    )
    constant_width = float(calibration['constant_half_width'].iloc[0])
    methods = [
        intervals,
        _fixed_width_intervals(
            intervals, 'depth_residual_quantile', at_nearest_calibrated(fit['half_widths'], intervals['depth_idx']),
        ),
        _fixed_width_intervals(intervals, 'constant_residual_quantile', constant_width).assign(
            floor_source='not_used',
        ),
    ]
    return PredictionIntervalArtifacts(
        intervals=pd.concat(methods, ignore_index=True),
        calibration=calibration,
    )


def prediction_bounds(center, model_spread, depth_indices, calibration):
    """Return the lower and upper bounds for centers, model spreads and depth indices from the calibration table."""
    center = np.asarray(center, dtype=np.float64)
    spread = np.asarray(model_spread, dtype=np.float64)
    if (center.shape != spread.shape or not np.isfinite(center).all()
            or not np.isfinite(spread).all() or (spread < 0).any()):
        raise ValueError('Centers and spreads must be aligned finite arrays')
    overall = calibration.loc[calibration['scope'] == 'overall']
    depth_rows = calibration.loc[calibration['scope'] == 'depth']
    if len(overall) != 1 or depth_rows.empty or depth_rows['depth_idx'].duplicated().any():
        raise ValueError('Calibration must have one global row and unique depth rows')
    parameters = calibration[['residual_floor', 'calibration_q', 'interval_level']].to_numpy(float)
    if (not np.isfinite(parameters).all() or (parameters[:, :2] < 0).any()
            or not ((parameters[:, 2] > 0) & (parameters[:, 2] < 1)).all()
            or calibration['calibration_q'].nunique() != 1
            or calibration['interval_level'].nunique() != 1):
        raise ValueError('Invalid prediction interval calibration parameters')
    selected = at_nearest_calibrated(
        depth_rows.set_index(depth_rows['depth_idx'].astype(int))['residual_floor'], depth_indices,
    )
    scale = np.maximum(np.hypot(spread, selected), MINIMUM_SCALE)
    margin = float(overall.iloc[0]['calibration_q']) * scale
    return center - margin, center + margin


def load_prediction_calibration(output_path, depth_grid):
    """Read the interval calibration and check it against the product depth grid."""
    table_path = output_path / 'performance_tables' / 'prediction_interval_calibration.csv'
    if not table_path.exists():
        raise FileNotFoundError('Run the evaluate stage before simulation to calibrate intervals')
    calibration = pd.read_csv(table_path)
    depths = calibration.loc[calibration['scope'] == 'depth']
    indices = depths['depth_idx'].to_numpy(float)
    if (not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all()
            or (indices < 0).any() or (indices >= len(depth_grid)).any()
            or not np.allclose(depths['depth_value'], np.asarray(depth_grid)[indices.astype(int)], rtol=0, atol=1e-8)):
        raise ValueError('Calibration and simulation physical depths do not match')
    prediction_bounds(
        np.zeros(len(depth_grid)), np.zeros(len(depth_grid)), np.arange(len(depth_grid)), calibration,
    )
    return calibration
