"""Table 2, Table S2 and Table S3, and the ensemble numbers of Section 3.1.1 (Figure 4b and 4c).

Table 2: lake-weighted and pooled RMSE of the ten candidate predictors on T with bootstrap intervals.
Table S2: paired differences between the selected ensemble and each other candidate on T.
Table S3: ranges of the encoder-depth weights over the fold-omission refits.
Text: candidate rankings on T, weights of the selected ensemble (Figure 4b) and its pooled RMSE
by depth against the four encoders (Figure 4c).
"""

import numpy as np
import pandas as pd

from analysis.common import LABELS, read_csv, selected_candidate, window_id, write_table
from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import bootstrap_metrics_by_lake, error_summary
from lake_model.experiment.candidates import CANDIDATES, ENSEMBLE_CANDIDATES, apply_candidates

REFIT_LABELS = {'global': 'Global least squares', 'depth_band': 'Depth-band least squares',
                'depthwise': 'Depth-wise least squares', 'shrunk_depthwise': 'Shrunk depth-wise',
                'inverse_mse': 'Inverse-MSE'}
METRICS = {'lake_rmse': ('lake_weighted_rmse', 'Lake-weighted RMSE', 'lake object',
                         'sqrt(mean over lake objects of the lake MSE)'),
           'pooled_rmse': ('observation_weighted_rmse', 'Pooled RMSE', 'observation',
                           'sqrt(mean over observations of the squared error)')}
BOUNDS = {'estimate': '', 'ci_lower': '_ci_lower', 'ci_upper': '_ci_upper'}

# Depth windows (m, inclusive) of the statements on depth-resolved RMSE and weights.
RMSE_WINDOWS = ((0, 2), (5, 7), (10, 30))
GAIN_WINDOW = (5, 7)
WEIGHT_WINDOWS = (('lstm', 'largest', 0, 5), ('cnn_lstm', 'smallest', 0, 3), ('cnn_lstm', 'largest', 7, 20))


def run(context):
    """Add the tables and numbers of this script."""
    add = context.numbers.add
    selected = selected_candidate(context)
    add('S.selected', selected, decimals=None, unit='name', sample='S', stat_unit='lake object', n={},
        rule='candidate marked selected (lowest lake-weighted RMSE on S among the six ensembles)',
        inputs=['selection_scores'])

    rows = read_csv(context.file('test_predictions'))
    intervals, pairs = candidate_intervals(context, rows, selected)
    n = {'lake_objects': int(intervals.n_lakes.iloc[0]), 'waterbodies': rows.site_id.nunique(),
         'observations': int(intervals.n_observations.iloc[0]),
         'bootstrap_replicates': int(intervals.n_bootstrap.iloc[0])}
    level = intervals.confidence_level.iloc[0]

    table = [[LABELS[name], 'Encoder' if name in ENCODER_TYPES else 'Ensemble',
              *interval_cells(add, intervals[intervals.model.eq(name)], [name], n, level)] for name in CANDIDATES]
    write_table(context.out, '2', pd.DataFrame(table, columns=[
        'Predictor', 'Type', *(f'{METRICS[key][1]} (°C)' for key in METRICS)]))
    table = [[LABELS[name], *interval_cells(add, pairs[pairs.base_model.eq(name)], [selected, name], n, level)]
             for name in CANDIDATES if name != selected]
    write_table(context.out, 'S2', pd.DataFrame(table, columns=[
        'Compared predictor', *(f'{METRICS[key][1]} difference (°C)' for key in METRICS)]))

    rankings(add, intervals, pairs, selected, n)
    depth_rmse(add, rows)
    selected_weights(add, read_csv(context.file(f'weights_{selected}')), selected)
    weight_ranges(context, add)


def inputs(names):
    """Input keys of the predictions and of the weights of the ensembles among names."""
    return ['test_predictions', *(f'weights_{name}' for name in names if name in ENSEMBLE_CANDIDATES)]


def predictor(name):
    """Rule text naming the predictor column of a candidate."""
    if name in ENCODER_TYPES:
        return f'pred_{name}'
    return f'the encoder columns fused with weights_{name}.csv (apply_candidates)'


def interval_cells(add, frame, names, n, level):
    """Add the estimate and interval of both metrics for one candidate, or for the difference of two;
    return the two printed cells."""
    subject = ' minus that of '.join(predictor(name) for name in names)
    quantiles = {'ci_lower': (1 - level) / 2, 'ci_upper': (1 + level) / 2}
    cells = []
    for key, (metric, _, stat_unit, formula) in METRICS.items():
        row = frame[frame.metric.eq(metric)].squeeze()
        rule = f'{formula} of {subject}'
        texts = []
        for bound, suffix in BOUNDS.items():
            text = rule if bound == 'estimate' else (
                f'{quantiles[bound]:g} quantile over the lake-object bootstrap replicates of: {rule}')
            texts.append(add(f'T.{"_minus_".join(names)}.{key}{suffix}', row[bound], decimals=3, unit='degC',
                             sample='T', stat_unit=stat_unit, n=n, rule=text, inputs=inputs(names)))
        cells.append('{} [{}, {}]'.format(*texts))
    return cells


def candidate_intervals(context, rows, selected):
    """Point estimates and bootstrap intervals of the ten candidates on T and the paired differences
    selected minus each other candidate (bootstrap_metrics_by_lake)."""
    candidate_weights = {}
    for name in ENSEMBLE_CANDIDATES:
        table = read_csv(context.file(f'weights_{name}'))
        if not np.array_equal(table.depth_m.to_numpy()[rows.depth_idx.to_numpy()], rows.depth_value):
            raise ValueError(f'weights_{name}.csv rows do not follow depth_idx of test_predictions.csv')
        candidate_weights[name] = table[list(ENCODER_TYPES)].to_numpy()
    fused = apply_candidates(rows, candidate_weights)
    columns = ['Hylak_id', 'true_temp', *(f'pred_{name}' for name in CANDIDATES)]
    return bootstrap_metrics_by_lake(fused[columns], comparison_pairs=[
        (selected, name) for name in CANDIDATES if name != selected])


def rankings(add, intervals, pairs, selected, n):
    """Order of the candidates on T, ranks among the ensembles and the comparisons with the encoders."""
    sources = inputs(ENSEMBLE_CANDIDATES)
    estimates = intervals.pivot(index='model', columns='metric', values='estimate').loc[list(CANDIDATES)]
    for key, (metric, _, stat_unit, formula) in METRICS.items():
        values = estimates[metric]
        add(f'T.order.{key}', list(values.sort_values(kind='stable').index), decimals=None, unit='name',
            sample='T', stat_unit=stat_unit, n=n, rule=f'ten candidates by {formula}, lowest first',
            inputs=sources)
        ranks = values.loc[list(ENSEMBLE_CANDIDATES)].rank(method='min')
        for name in ENSEMBLE_CANDIDATES:
            add(f'T.{name}.ensemble_rank.{key}', int(ranks[name]), decimals=0, unit='rank', sample='T',
                stat_unit=stat_unit, n=n, rule=f'rank among the six ensembles by {formula}, 1 = lowest',
                inputs=sources)
    lake, pooled = estimates[METRICS['lake_rmse'][0]], estimates[METRICS['pooled_rmse'][0]]
    add(f'T.{selected}.lake_rmse_above_lowest', lake[selected] - lake.min(), decimals=4, unit='degC',
        sample='T', stat_unit='lake object', n=n, inputs=sources,
        rule='lake-weighted RMSE of the selected ensemble minus the lowest of the ten candidates')
    below = pooled.loc[list(ENSEMBLE_CANDIDATES)] < pooled.loc[list(ENCODER_TYPES)].min()
    add('T.ensembles_below_every_encoder.pooled_rmse', int(below.sum()), decimals=0, unit='count',
        sample='T', stat_unit='observation', n=n, inputs=sources,
        rule='ensembles whose pooled RMSE is below the pooled RMSE of each of the four encoders')
    encoders = pairs[pairs.base_model.isin(ENCODER_TYPES)]
    add(f'T.{selected}_minus_encoders.ci_upper_below_zero', int((encoders.ci_upper < 0).sum()), decimals=0,
        unit='count', sample='T', stat_unit='lake object', n={**n, 'comparisons': len(encoders)},
        inputs=sources, rule='paired differences (selected minus an encoder, both metrics) whose interval '
                            'upper bound is below zero')


def depth_rmse(add, rows):
    """Pooled RMSE by depth of pred_ensemble against the four encoders (Figure 4c)."""
    names = (*ENCODER_TYPES, 'ensemble')
    groups = list(rows.groupby('depth_value'))
    rmse = pd.DataFrame({name: {depth: error_summary(group, f'pred_{name}')['rmse'] for depth, group in groups}
                         for name in names})
    best = rmse[list(ENCODER_TYPES)].min(axis=1)
    gain = best - rmse.ensemble
    depths = rmse.index.to_series()
    common = dict(sample='T', inputs=['test_predictions'])

    def counts(inside):
        return {'depth_layers': int(inside.sum()), 'observations': int(rows.depth_value.isin(depths[inside]).sum())}

    lowest = rmse[list(ENCODER_TYPES)].idxmin(axis=1)
    for name in ENCODER_TYPES:
        add(f'T.depth.{name}.lowest_encoder_layers', int(lowest.eq(name).sum()), decimals=0, unit='count',
            stat_unit='depth layer', n=counts(depths.notna()),
            rule='depth layers at which this encoder has the lowest pooled RMSE of the four encoders', **common)
    for low, high in RMSE_WINDOWS:
        inside = depths.between(low, high)
        for stat in ('min', 'max'):
            add(f'T.{window_id(low, high)}.ensemble_pooled_rmse.{stat}', getattr(rmse.ensemble[inside], stat)(),
                decimals=2, unit='degC', stat_unit='observation', n=counts(inside),
                rule=f'{stat} over depth layers in [{low}, {high}] m of the pooled RMSE of pred_ensemble', **common)
    low, high = GAIN_WINDOW
    inside = depths.between(low, high)
    add(f'T.{window_id(low, high)}.ensemble_lowest_layers', int((gain[inside] > 0).sum()), decimals=0, unit='count',
        stat_unit='depth layer', n=counts(inside),
        rule=f'depth layers in [{low}, {high}] m at which pred_ensemble has a lower pooled RMSE than each encoder',
        **common)
    add(f'T.{window_id(low, high)}.ensemble_gain.max', gain[inside].max(), decimals=2, unit='degC',
        stat_unit='observation', n=counts(inside),
        rule=f'max over depth layers in [{low}, {high}] m of the lowest encoder pooled RMSE minus the pooled '
             'RMSE of pred_ensemble', **common)
    add('T.depth.ensemble_gain.argmax', gain.idxmax(), decimals=1, unit='m', stat_unit='depth layer',
        n=counts(depths.notna()),
        rule='depth layer at which the lowest encoder pooled RMSE minus the pooled RMSE of pred_ensemble is '
             'largest', **common)


def selected_weights(add, table, selected):
    """Range of the selected ensemble's weights (Figure 4b)."""
    table = table.set_index('depth_m')[list(ENCODER_TYPES)]
    common = dict(sample='R out-of-fold', inputs=[f'weights_{selected}'])
    for stat in ('min', 'max'):
        add(f'weights.{selected}.{stat}', getattr(table.to_numpy(), stat)(), decimals=2, unit='weight',
            stat_unit='encoder-depth weight', n={'depth_layers': len(table), 'weights': table.size},
            rule=f'{stat} over all depth layers and encoders', **common)
    for encoder, extreme, low, high in WEIGHT_WINDOWS:
        part = table[(table.index >= low) & (table.index <= high)]
        others = part.drop(columns=encoder)
        alone = part[encoder] > others.max(axis=1) if extreme == 'largest' else part[encoder] < others.min(axis=1)
        prefix = f'weights.{selected}.{encoder}.{window_id(low, high)}'
        add(f'{prefix}.{extreme}_layers', int(alone.sum()), decimals=0, unit='count',
            stat_unit='depth layer', n={'depth_layers': len(part)},
            rule=f'depth layers in [{low}, {high}] m where the {encoder} weight is strictly the {extreme} of the four',
            **common)
        for stat in ('min', 'max'):
            add(f'{prefix}.{stat}', getattr(part[encoder], stat)(), decimals=2, unit='weight',
                stat_unit='encoder-depth weight', n={'depth_layers': len(part)},
                rule=f'{stat} of the {encoder} weight over depth layers in [{low}, {high}] m', **common)


def weight_ranges(context, add):
    """Table S3: largest minus smallest value of each encoder-depth weight over the refits."""
    folds = read_csv(context.file('fold_weights'))
    table = []
    for name, label in REFIT_LABELS.items():
        refits = folds[folds.candidate.eq(name)]
        grouped = refits.groupby('depth_idx')[list(ENCODER_TYPES)]
        ranges = (grouped.max() - grouped.min()).to_numpy()
        n = {'refits': refits.held_out_fold.nunique(), 'depth_layers': len(ranges), 'weights': ranges.size}
        texts = [add(f'fold_refits.{name}.weight_range.{stat}', getattr(ranges, stat)(), decimals=3, unit='weight',
                     sample='R out-of-fold', stat_unit='encoder-depth weight', n=n, inputs=['fold_weights'],
                     rule=f'{stat} over encoder-depth weights of the largest minus smallest weight across refits')
                 for stat in ('max', 'mean')]
        table.append([label, *texts])
    write_table(context.out, 'S3', pd.DataFrame(table, columns=['Weighting method', 'Maximum range', 'Mean range']))
