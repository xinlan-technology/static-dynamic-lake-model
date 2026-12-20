"""Table 2, Tables S2 and S3, and the ensemble numbers of Section 3.1.1.

table_2.csv: Table 2, lake-weighted and pooled RMSE of the ten candidates on T with bootstrap intervals.
table_S2.csv: Table S2, paired differences between the selected ensemble and each other candidate on T.
table_selection_scores.csv: RMSE columns of Table S3(a), the six ensembles on S with bootstrap intervals.
table_S3.csv: weight-range columns of Table S3(a), largest minus smallest weight over the fold-omission refits.
table_ensemble_weights.csv: Table S3(b), weights of the selected ensemble by depth layer with their smallest and
largest values over the refits; S3(b) prints the layers that are not fitted as one row.
Numbers: the selected ensemble, the table cells, the candidate order on T, the selected ensemble against the other
candidates, weights (Figure 4b), RMSE by depth (Figure 4c) and the weight with the largest range over the refits.
"""

import json

import numpy as np
import pandas as pd

from analysis.common import LABELS, add_intervals, depth_id, read_csv, selected_candidate, window_id, write_table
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
LAYER_WISE = ('depthwise', 'shrunk_depthwise', 'inverse_mse')  # ensembles whose weights are fitted layer by layer

# Depth windows (m, inclusive) of the statements on depth-resolved RMSE and weights.
RMSE_WINDOWS = ((0, 2), (5, 7), (10, 30))
GAIN_WINDOW = (5, 7)
WEIGHT_WINDOWS = (('lstm', 'largest', 0, 5), ('cnn_lstm', 'smallest', 0, 3), ('cnn_lstm', 'largest', 7, 20))


def run(context):
    """Add the numbers and tables of this script; Table 2 and Table S2 are written here."""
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
    selection_scores(context)
    layer_weights(context, add, selected)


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
    """Order of the candidates on T, and the selected ensemble against the lowest candidate and the encoders."""
    sources = inputs(ENSEMBLE_CANDIDATES)
    estimates = intervals.pivot(index='model', columns='metric', values='estimate').loc[list(CANDIDATES)]
    for key, (metric, _, stat_unit, formula) in METRICS.items():
        add(f'T.order.{key}', list(estimates[metric].sort_values(kind='stable').index), decimals=None, unit='name',
            sample='T', stat_unit=stat_unit, n=n, rule=f'ten candidates by {formula}, lowest first',
            inputs=sources)
    lake = estimates[METRICS['lake_rmse'][0]]
    add(f'T.{selected}.lake_rmse_above_lowest', lake[selected] - lake.min(), decimals=4, unit='degC',
        sample='T', stat_unit='lake object', n=n, inputs=sources,
        rule='lake-weighted RMSE of the selected ensemble minus the lowest of the ten candidates')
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
    """table_S3.csv, the weight-range columns of Table S3(a): largest minus smallest value of each encoder-depth
    weight over the refits."""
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


def selection_scores(context):
    """table_selection_scores.csv, the RMSE columns of Table S3(a): the six ensembles on S with lake-object
    bootstrap intervals."""
    rows = read_csv(context.file('selection_predictions'))
    intervals = bootstrap_metrics_by_lake(
        rows[['Hylak_id', 'true_temp', *(f'pred_{name}' for name in ENSEMBLE_CANDIDATES)]])[0]
    first = intervals.iloc[0]
    n = {'lake_objects': int(first.n_lakes), 'waterbodies': rows.site_id.nunique(),
         'observations': int(first.n_observations), 'bootstrap_replicates': int(first.n_bootstrap)}
    fields = dict(sample='S', n=n, inputs=['selection_predictions'], stats=tuple(METRICS))
    table = []
    for name in ENSEMBLE_CANDIDATES:
        cells = add_intervals(context.numbers, f'S.{name}', intervals[intervals.model.eq(name)], f'pred_{name}',
                              **fields)
        table.append([REFIT_LABELS.get(name, LABELS[name]), *(cells[key] for key in METRICS)])
    write_table(context.out, 'selection_scores', pd.DataFrame(table, columns=[
        'Weighting method', *(f'{METRICS[key][1]} (°C)' for key in METRICS)]))


def layer_weights(context, add, selected):
    """table_ensemble_weights.csv, Table S3(b): the weight of each encoder in the selected ensemble by depth layer
    with its smallest and largest value over the refits, and the out-of-fold lake objects of the layer; also the
    weight with the largest range over the refits. Written when the weights of the selected ensemble are fitted
    layer by layer."""
    if selected not in LAYER_WISE:
        print(f'Table S3(b) is not written: the weights of the selected ensemble ({selected}) are not fitted by layer.')
        return
    weights = read_csv(context.file(f'weights_{selected}'))
    support = read_csv(context.file('weight_support'))
    folds = read_csv(context.file('fold_weights'))
    refits = folds[folds.candidate.eq(selected)]
    if not (np.array_equal(support.depth_idx, np.arange(len(weights)))
            and np.array_equal(support.depth_m, weights.depth_m)
            and np.array_equal(weights.depth_m.to_numpy()[refits.depth_idx.to_numpy()], refits.depth_m)):
        raise ValueError(f'weight_support.csv or fold_weights.csv does not follow the layers of weights_{selected}.csv')
    grouped = refits.groupby('depth_idx')[list(ENCODER_TYPES)]
    extremes = {'min': grouped.min().reindex(weights.index), 'max': grouped.max().reindex(weights.index)}
    # The weight whose range over the refits is largest (the maximum range of Table S3(a)).
    spread = (extremes['max'] - extremes['min']).to_numpy()
    at_layer, at_encoder = np.unravel_index(np.nanargmax(spread), spread.shape)
    largest = 'of the encoder-depth weight with the largest difference between its largest and smallest refit value'
    where = dict(sample='R out-of-fold', stat_unit='encoder-depth weight', inputs=['fold_weights'],
                 n={'refits': refits.held_out_fold.nunique(), 'weights': int(np.isfinite(spread).sum())})
    add(f'fold_refits.{selected}.weight_range.argmax.depth', weights.depth_m.iloc[at_layer], decimals=1, unit='m',
        rule=f'depth layer {largest}', **where)
    add(f'fold_refits.{selected}.weight_range.argmax.encoder', ENCODER_TYPES[at_encoder], decimals=None,
        unit='name', rule=f'encoder {largest}', **where)
    settings = json.loads(context.file('protocol').read_text())['settings']
    rows, objects = settings['minimum_weight_rows'], settings['minimum_weight_objects']
    table = []
    for layer, depth in enumerate(weights.depth_m):
        key = f'layer_{depth_id(depth)}'
        size = {'lake_objects': int(support.n_objects[layer]), 'observations': int(support.n_observations[layer])}
        lake_objects = add(f'weight_support.{key}.lake_objects', size['lake_objects'], decimals=0, unit='count',
                           sample='R out-of-fold', stat_unit='lake object', n=size, inputs=['weight_support'],
                           rule=f'distinct Hylak_id of the out-of-fold rows at the depth layer {depth:g} m')
        fitted = bool(support.fitted[layer])
        row = {'Depth (m)': f'{depth:g}', 'Lake objects': lake_objects}
        fields = dict(decimals=3, unit='weight', sample='R out-of-fold', stat_unit='encoder-depth weight')
        suffix = '' if fitted else f'; the layer is not fitted and takes the all-depth weights of {selected}'
        for encoder in ENCODER_TYPES:
            cell = [add(f'weights.{selected}.{encoder}.{key}', weights[encoder][layer], n=size,
                        inputs=[f'weights_{selected}'], **fields,
                        rule=f'weight of {encoder} at the depth layer {depth:g} m{suffix}')]
            cell += [add(f'fold_refits.{selected}.{encoder}.{key}.{stat}', extremes[stat][encoder][layer],
                         n={**size, 'refits': refits.held_out_fold.nunique()}, inputs=['fold_weights'], **fields,
                         rule=f'{stat} over the refits of the weight of {encoder} at the depth layer {depth:g} m; a '
                              f'refit with fewer than {rows} out-of-fold rows or {objects} lake objects at the '
                              'layer takes its all-depth weights there')
                     for stat in ('min', 'max')]
            row[LABELS[encoder]] = '{} [{}, {}]'.format(*cell)
        table.append(row)
    write_table(context.out, 'ensemble_weights', pd.DataFrame(table))
