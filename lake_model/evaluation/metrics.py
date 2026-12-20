"""Error metrics, lake-object bootstrap intervals, lake-weighted row weights and the weighted quantile."""

import numpy as np
import pandas as pd


BOOTSTRAP_ITERATIONS = 10000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.90
BOOTSTRAP_SEED = 42


def group_column(data):
    """Return the lake-object column (Hylak_id); every row must name its lake object."""
    if 'Hylak_id' not in data or data.Hylak_id.isna().any():
        raise ValueError('Missing HydroLAKES object in statistical analysis')
    return 'Hylak_id'


def sample_counts(data):
    """Count lake objects and observations."""
    return {'n_lakes': int(data[group_column(data)].nunique()), 'n_observations': int(len(data))}


def error_summary(data, prediction_column):
    """Return the counts, pooled RMSE, lake-weighted RMSE and mean bias over the finite rows of a prediction column."""
    observed = pd.to_numeric(data['true_temp'], errors='coerce')
    predicted = pd.to_numeric(data[prediction_column], errors='coerce')
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if not valid.any():
        return {
            **sample_counts(data.loc[valid]),
            'rmse': np.nan,
            'lake_weighted_rmse': np.nan,
            'bias': np.nan,
        }

    errors = predicted.loc[valid].to_numpy() - observed.loc[valid].to_numpy()
    error_data = pd.DataFrame({
        'squared_error': errors ** 2,
        'group': data.loc[valid, group_column(data)].astype(str).to_numpy(),
    })
    lake_mse = error_data.groupby('group')['squared_error'].mean()
    return {
        **sample_counts(data.loc[valid]),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'lake_weighted_rmse': float(np.sqrt(lake_mse.mean())),
        'bias': float(np.mean(errors)),
    }


def calculate_ensemble_site_metrics(predictions_df, metadata):
    """Return the ensemble RMSE of each waterbody (site_id), joined to its metadata row."""
    site_data = predictions_df[
        ['site_id', 'true_temp', 'pred_ensemble']
    ].copy()

    site_data['squared_error'] = (
        site_data['pred_ensemble'] - site_data['true_temp']
    ) ** 2
    site_metrics = site_data.groupby('site_id', as_index=False).agg(
        squared_error_sum=('squared_error', 'sum'),
        n_observations=('squared_error', 'size')
    )
    site_metrics['rmse'] = np.sqrt(
        site_metrics['squared_error_sum'] / site_metrics['n_observations']
    )
    return site_metrics[['site_id', 'rmse']].merge(
        metadata,
        on='site_id',
        how='left',
        validate='one_to_one',
    )


def bootstrap_metrics_by_lake(predictions_df, comparison_pairs=(), with_bias=False):
    """Return lake-object bootstrap intervals for every pred_ column and for paired differences, model minus reference.

    A replicate resamples the lake objects with replacement and keeps all their rows; the draws come from one
    generator seeded with BOOTSTRAP_SEED in each call. Metrics: observation_weighted_rmse (pooled RMSE) and
    lake_weighted_rmse. comparison_pairs: (model, reference) names without the pred_ prefix.
    with_bias: also return the mean bias (predicted minus observed over the observations) as the metric 'bias',
    from the same resampled lake objects.
    """
    prediction_columns = {
        column[5:]: column
        for column in predictions_df.columns
        if column.startswith('pred_')
    }

    numeric_columns = ['true_temp', *prediction_columns.values()]
    numeric_data = predictions_df[numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_data).all():
        invalid_counts = {
            column: int((~np.isfinite(numeric_data[:, column_idx])).sum())
            for column_idx, column in enumerate(numeric_columns)
            if (~np.isfinite(numeric_data[:, column_idx])).any()
        }
        raise ValueError(
            f"Non-finite values are not allowed in lake-level bootstrap: {invalid_counts}"
        )

    # Lake-object index k of the resampling draws is the k-th id in string order
    bootstrap_data = pd.DataFrame({'cluster_id': predictions_df[group_column(predictions_df)].astype(str).to_numpy()})
    lake_ids = np.sort(bootstrap_data['cluster_id'].unique())
    n_lakes = len(lake_ids)
    if n_lakes < 2:
        raise ValueError("At least two lakes are required for lake-level bootstrap")

    observation_counts = (
        bootstrap_data.groupby('cluster_id', sort=True)
        .size()
        .reindex(lake_ids)
        .to_numpy(dtype=np.float64)
    )

    model_names = list(prediction_columns.keys())
    observed = numeric_data[:, 0]
    prediction_matrix = numeric_data[:, 1:]
    squared_error_data = pd.DataFrame(
        (prediction_matrix - observed[:, None]) ** 2,
        columns=model_names,
    )
    squared_error_data.insert(
        0,
        'cluster_id',
        bootstrap_data['cluster_id'].to_numpy(),
    )
    squared_error_sums = (
        squared_error_data.groupby('cluster_id', sort=True)[model_names]
        .sum()
        .reindex(lake_ids)
        .to_numpy(dtype=np.float64)
    )

    lake_mean_squared_errors = squared_error_sums / observation_counts[:, None]
    observation_weighted_estimates = np.sqrt(
        squared_error_sums.sum(axis=0) / observation_counts.sum()
    )
    lake_weighted_estimates = np.sqrt(
        lake_mean_squared_errors.mean(axis=0)
    )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_lake_indices = rng.integers(
        0,
        n_lakes,
        size=(BOOTSTRAP_ITERATIONS, n_lakes)
    )
    sampled_observation_counts = observation_counts[sampled_lake_indices].sum(axis=1)

    sampled_squared_error_sums = squared_error_sums[
        sampled_lake_indices
    ].sum(axis=1)
    observation_weighted_samples = np.sqrt(
        sampled_squared_error_sums / sampled_observation_counts[:, None]
    )
    lake_weighted_samples = np.sqrt(
        lake_mean_squared_errors[sampled_lake_indices].mean(axis=1)
    )

    alpha = (1.0 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2.0
    quantiles = [alpha, 1.0 - alpha]
    metric_definitions = {
        'observation_weighted_rmse': (
            observation_weighted_estimates,
            observation_weighted_samples
        ),
        'lake_weighted_rmse': (
            lake_weighted_estimates,
            lake_weighted_samples
        )
    }
    if with_bias:
        error_data = pd.DataFrame(
            prediction_matrix - observed[:, None],
            columns=model_names,
        )
        error_data.insert(
            0,
            'cluster_id',
            bootstrap_data['cluster_id'].to_numpy(),
        )
        error_sums = (
            error_data.groupby('cluster_id', sort=True)[model_names]
            .sum()
            .reindex(lake_ids)
            .to_numpy(dtype=np.float64)
        )
        metric_definitions['bias'] = (
            error_sums.sum(axis=0) / observation_counts.sum(),
            error_sums[sampled_lake_indices].sum(axis=1) / sampled_observation_counts[:, None]
        )

    interval_rows = []
    for metric_name, (estimates, bootstrap_samples) in metric_definitions.items():
        confidence_intervals = np.quantile(
            bootstrap_samples,
            quantiles,
            axis=0
        )
        for model_idx, model_name in enumerate(model_names):
            interval_rows.append({
                'model': model_name,
                'metric': metric_name,
                'estimate': estimates[model_idx],
                'ci_lower': confidence_intervals[0, model_idx],
                'ci_upper': confidence_intervals[1, model_idx],
                'confidence_level': BOOTSTRAP_CONFIDENCE_LEVEL,
                'n_lakes': n_lakes,
                'n_observations': int(observation_counts.sum()),
                'n_bootstrap': BOOTSTRAP_ITERATIONS
            })

    bootstrap_intervals = pd.DataFrame(interval_rows)

    comparison_rows = []
    for ensemble_model_name, base_model_name in comparison_pairs:
        if (ensemble_model_name == base_model_name
                or ensemble_model_name not in model_names
                or base_model_name not in model_names):
            raise ValueError('Comparison pairs must name two distinct available models')
        ensemble_idx = model_names.index(ensemble_model_name)
        base_model_idx = model_names.index(base_model_name)
        for metric_name, (estimates, bootstrap_samples) in metric_definitions.items():
            paired_differences = (
                bootstrap_samples[:, ensemble_idx]
                - bootstrap_samples[:, base_model_idx]
            )
            ci_lower, ci_upper = np.quantile(
                paired_differences,
                quantiles,
            )
            comparison_rows.append({
                'model': ensemble_model_name,
                'base_model': base_model_name,
                'metric': metric_name,
                'estimate': (
                    estimates[ensemble_idx] - estimates[base_model_idx]
                ),
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
            })

    paired_model_comparisons = pd.DataFrame(comparison_rows)

    return bootstrap_intervals, paired_model_comparisons


def lake_balanced_weights(data):
    """Return row weights that give every lake object the same total weight; they sum to 1."""
    key = group_column(data)
    counts = data.groupby(key)[key].transform('size').to_numpy()
    weights = 1.0 / counts.astype(np.float64)
    return weights / weights.sum()


def weighted_quantile(values, weights, probability):
    """Return the left-continuous weighted quantile.

    It is the smallest value whose cumulative weight reaches probability x the total weight.
    """
    if not 0 < probability < 1:
        raise ValueError("probability must be between zero and one")
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = (
        values.shape == weights.shape
        and values.ndim == 1
        and len(values) > 0
        and np.isfinite(values).all()
        and np.isfinite(weights).all()
        and (weights > 0).all()
    )
    if not valid:
        raise ValueError("values and weights must be finite positive vectors")

    order = np.argsort(values, kind='mergesort')
    cumulative_weight = np.cumsum(weights[order])
    threshold = probability * cumulative_weight[-1]
    index = min(
        np.searchsorted(cumulative_weight, threshold, side='left'),
        len(values) - 1,
    )
    return float(values[order[index]])
