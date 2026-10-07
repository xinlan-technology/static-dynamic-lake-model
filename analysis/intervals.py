"""Table S6, Table S7, Section 3.1.3 and Figure 9: prediction intervals.

Calibration on C: encoder spread, ensemble error, scaling factor q and the interval-width class thresholds.
Table S6: coverage and mean width of the three intervals on T, overall and by interval-width class.
Table S7: the proposed intervals by depth layer, and their mean width and coverage ranges over depth windows.
Figure 9: the waterbody-year-depth cases, their mean product interval width and the observations inside.
"""

import numpy as np
import pandas as pd

from analysis.common import add_errors, depth_bands, depth_id, read_csv, window_id, write_table
from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import error_summary, lake_balanced_weights, weighted_quantile
from lake_model.evaluation.uncertainty import MINIMUM_SCALE

PROPOSED = 'spread_plus_floor'
# Method: (row label in Table S6a, column label in Table S6b).
METHODS = {PROPOSED: ('Encoder spread and residual term', 'Proposed'),
           'depth_residual_quantile': ('Depth-specific width', 'Depth-specific'),
           'constant_residual_quantile': ('Constant width', 'Constant')}
CLASSES = {'low': 'narrow', 'middle': 'medium', 'high': 'wide'}
# Depth windows (m, inclusive) of the statements on mean width and coverage by depth layer.
WIDTH_WINDOWS = ((4, 12), (0, 2.5))
COVERAGE_WINDOW = (5, 7)
# Scale of an interval as written in the rules; f_d is the residual term of the depth.
SCALE = f'max(sqrt(spread^2 + f_d^2), {MINIMUM_SCALE:g})'
T_INPUTS = ['prediction_intervals']
C_INPUTS = ['prediction_interval_calibration']
CASE_INPUTS = ['interval_case_selection', 'simulation_results', 'prediction_intervals']


def run(context):
    """Add the tables and numbers of this script."""
    intervals = read_csv(context.file('prediction_intervals'))
    methods = {method: intervals[intervals.method.eq(method)] for method in METHODS}
    thresholds = calibration(context, methods[PROPOSED])
    write_table(context.out, 'S6', table_s6(context.numbers, methods, thresholds))
    write_table(context.out, 'S7', table_s7(context.numbers, methods[PROPOSED]))
    cases(context, methods[PROPOSED])


def calibration(context, proposed):
    """Add the calibration numbers of C; return the printed lower and upper width-class thresholds."""
    add = context.numbers.add
    table = read_csv(context.file('prediction_interval_calibration'))
    overall = table[table.scope.eq('overall')].squeeze()
    n = {'lake_objects': int(overall.n_lakes), 'observations': int(overall.n_observations)}
    add('C.intervals.spread_rms', overall.lake_balanced_model_spread_rms, decimals=2, unit='degC', sample='C',
        stat_unit='lake object', n=n, inputs=C_INPUTS,
        rule='sqrt(lake-weighted mean of the squared population SD of the four encoder predictions)')
    add('C.intervals.lake_rmse', overall.lake_balanced_residual_rmse, decimals=2, unit='degC', sample='C',
        stat_unit='lake object', n=n, inputs=C_INPUTS,
        rule='sqrt(lake-weighted mean of the squared ensemble residual)')
    add('C.intervals.q', overall.calibration_q, decimals=2, unit='dimensionless', sample='C',
        stat_unit='lake object', n=n, inputs=C_INPUTS,
        rule=f'lake-weighted {overall.interval_level:g} quantile of |residual| / {SCALE}')

    # Width-class edges: lake-weighted tertiles of the scale on C; width = 2 q scale.
    validation = read_csv(context.file('validation_predictions'))
    depth = table[table.scope.eq('depth')]
    floor = validation.depth_idx.map(depth.set_index(depth.depth_idx.astype(int)).residual_floor)
    if floor.isna().any():
        raise ValueError('prediction_interval_calibration.csv lacks the residual term of some depths of C')
    predictions = validation[[f'pred_{encoder}' for encoder in ENCODER_TYPES]].to_numpy(np.float64)
    spread = np.std(predictions, axis=1, ddof=0)
    scale = np.maximum(np.sqrt(spread ** 2 + floor.to_numpy() ** 2), MINIMUM_SCALE)
    edges = [weighted_quantile(scale, lake_balanced_weights(validation), p) for p in (1 / 3, 2 / 3)]
    classes = np.array(list(CLASSES))[np.searchsorted(edges, proposed.uncertainty_scale, side='left')]
    if not (classes == proposed.scale_tertile.to_numpy()).all():
        raise ValueError('scale_tertile in prediction_intervals.csv differs from the width classes of C')
    return [add(f'C.intervals.width_threshold_{bound}', 2 * overall.calibration_q * edge, decimals=2, unit='degC',
                sample='C', stat_unit='lake object', n=n, inputs=['validation_predictions', *C_INPUTS],
                rule=f'2 q times the lake-weighted {p} quantile of {SCALE}')
            for bound, p, edge in zip(('lower', 'upper'), ('1/3', '2/3'), edges)]


def coverage(numbers, id, rows, decimals, sample, rule='100 * covered / observations'):
    """Add the share of rows inside their interval; return its text."""
    covered, total = int(rows.covered.sum()), len(rows)
    return numbers.add_percent(id, covered, total, decimals, sample=sample, stat_unit='observation',
                               n={'covered': covered, 'observations': total}, rule=rule, inputs=T_INPUTS)


def width(numbers, id, rows, sample, decimals=2, rule='mean interval width over observations'):
    """Add the mean interval width of rows; return its text."""
    return numbers.add(id, rows.interval_width.mean(), decimals=decimals, unit='degC', sample=sample,
                       stat_unit='observation', n={'observations': len(rows)}, rule=rule, inputs=T_INPUTS)


def errors(numbers, prefix, rows, sample, stats=('lake_objects', 'observations', 'pooled_rmse')):
    """Add stats of the ensemble on rows, temperatures with 2 decimals; return error_summary and the texts."""
    summary = error_summary(rows, 'pred_ensemble')
    return summary, add_errors(numbers, prefix, summary, stats, 2, sample, T_INPUTS)


def table_s6(numbers, methods, thresholds):
    """Table S6: (a) the three intervals on T, (b) by interval-width class."""
    errors(numbers, 'T.intervals', methods[PROPOSED], 'T', ('lake_objects', 'observations'))
    table = []
    for method, (label, _) in METHODS.items():
        rows, prefix = methods[method], f'T.intervals.{method}'
        lakes = rows.groupby('Hylak_id').covered.mean()
        lake_coverage = numbers.add(
            f'{prefix}.lake_coverage', 100 * lakes.mean(), decimals=1, unit='percent', sample='T',
            stat_unit='lake object', n={'lake_objects': len(lakes), 'observations': len(rows)},
            rule='100 * mean over lake objects of the share of observations inside the interval', inputs=T_INPUTS)
        table.append({'panel': 'a', 'Interval': label,
                      'Coverage, observations (%)': coverage(numbers, f'{prefix}.coverage', rows, 1, 'T'),
                      'Coverage, lake-object mean (%)': lake_coverage,
                      'Mean width': width(numbers, f'{prefix}.mean_width', rows, 'T')})

    labels = {'narrow': f'Narrow (≤{thresholds[0]} °C)', 'medium': 'Medium', 'wide': f'Wide (>{thresholds[1]} °C)'}
    groups = {}
    for tertile, group in CLASSES.items():
        subset = {method: rows[rows.scale_tertile.eq(tertile)] for method, rows in methods.items()}
        prefix, sample = f'T.intervals.width_{group}', f'T, {group} interval-width class'
        summary, texts = errors(numbers, prefix, subset[PROPOSED], sample)
        row = {'panel': 'b', 'Width class': labels[group], 'Lake objects': texts['lake_objects'],
               'Obs.': f"{summary['n_observations']:,}",
               'Mean width': width(numbers, f'{prefix}.{PROPOSED}.mean_width', subset[PROPOSED], sample),
               'Pooled RMSE': texts['pooled_rmse']}
        for method, (_, column) in METHODS.items():
            row[f'Coverage (%) / {column}'] = coverage(numbers, f'{prefix}.{method}.coverage', subset[method], 1,
                                                       sample)
        table.append(row)
        groups[group] = subset[PROPOSED]
    shares = {group: rows.covered.mean() for group, rows in groups.items() if len(rows)}
    for stat, pick in (('min', min), ('max', max)):
        coverage(numbers, f'T.intervals.width_classes.{PROPOSED}.coverage_{stat}',
                 groups[pick(shares, key=shares.get)], 0, 'T, interval-width classes',
                 rule=f'{stat} over the non-empty classes of 100 * covered / observations')
    columns = ['panel', 'Interval', 'Width class', 'Lake objects', 'Obs.', 'Coverage, observations (%)',
               'Coverage, lake-object mean (%)', 'Mean width', 'Pooled RMSE',
               *(f'Coverage (%) / {column}' for _, column in METHODS.values())]
    return pd.DataFrame(table, columns=columns).fillna('')


def table_s7(numbers, proposed):
    """Table S7: the proposed intervals by depth layer; ranges over depth windows and the depth of the largest RMSE."""
    layers = dict(tuple(proposed.groupby('depth_value')))
    table, pooled = [], {}
    for depth, rows in layers.items():
        prefix, sample = f'T.intervals.depth_{depth_id(depth)}', f'T, depth layer {depth:g} m'
        summary, texts = errors(numbers, prefix, rows, sample)
        pooled[depth] = summary['rmse']
        table.append({'Depth (m)': f'{depth:g}', 'Lake objects': texts['lake_objects'],
                      'Obs.': f"{summary['n_observations']:,}", 'Pooled RMSE': texts['pooled_rmse'],
                      'Coverage (%)': coverage(numbers, f'{prefix}.{PROPOSED}.coverage', rows, 1, sample),
                      'Mean width': width(numbers, f'{prefix}.{PROPOSED}.mean_width', rows, sample)})
    peak = max(pooled, key=pooled.get)
    numbers.add('T.intervals.depth_peak_rmse', peak, decimals=1, unit='m', sample='T', stat_unit='depth layer',
                n={'depth_layers': len(layers)}, rule='depth layer with the largest pooled RMSE', inputs=T_INPUTS)

    def window(low, high):
        prefix = f'T.intervals.{window_id(low, high)}.{PROPOSED}'
        return prefix, f'T, depth layers {low:g}-{high:g} m', {
            depth: rows for depth, rows in layers.items() if low <= depth <= high}

    for low, high in WIDTH_WINDOWS:
        prefix, sample, rows = window(low, high)
        means = {depth: group.interval_width.mean() for depth, group in rows.items()}
        for stat, pick in (('min', min), ('max', max)):
            width(numbers, f'{prefix}.mean_width_{stat}', rows[pick(means, key=means.get)], sample, decimals=1,
                  rule=f'{stat} over the depth layers of the mean interval width over observations')
    prefix, sample, rows = window(*COVERAGE_WINDOW)
    shares = {depth: group.covered.mean() for depth, group in rows.items()}
    for stat, pick in (('min', min), ('max', max)):
        coverage(numbers, f'{prefix}.coverage_{stat}', rows[pick(shares, key=shares.get)], 1, sample,
                 rule=f'{stat} over the depth layers of 100 * covered / observations')
    return pd.DataFrame(table)


def cases(context, proposed):
    """Figure 9: per case the waterbody, year and depth, the mean product interval width over the dates of the
    year, and the T observations of the case inside the product interval of their date."""
    add = context.numbers.add
    selection = read_csv(context.file('interval_case_selection')).sort_values('depth_value')
    bounds = {depth: (f'lower_{depth:.2f}m', f'upper_{depth:.2f}m') for depth in selection.depth_value}
    product = read_csv(context.file('simulation_results'),
                       usecols=['site_id', 'date', *(column for pair in bounds.values() for column in pair)])
    product = product[product.site_id.isin(selection.site_id)]
    sample = 'T, waterbody-year-depth case with the most observations in its depth band'
    totals = {'n_observations': 0, 'n_inside': 0}
    for case, band in zip(selection.itertuples(), depth_bands(selection.depth_value).astype(str)):
        lower, upper = bounds[case.depth_value]
        days = product[product.site_id.eq(case.site_id) & product.date.dt.year.eq(case.year)]
        observed = proposed[proposed.site_id.eq(case.site_id) & proposed.date.dt.year.eq(case.year)
                            & proposed.depth_value.eq(case.depth_value)]
        observed = observed.merge(days[['date', lower, upper]], on='date', how='left', validate='one_to_one')
        counts = {'n_observations': len(observed),
                  'n_inside': int(observed.true_temp.between(observed[lower], observed[upper]).sum())}
        n = {'dates': len(days), 'observations': counts['n_observations']}
        prefix = f'T.interval_cases.{band}'
        for key, value, decimals, unit in (('site_id', case.site_id, None, 'site_id'), ('year', case.year, 0, 'year'),
                                           ('depth', case.depth_value, 1, 'm')):
            add(f'{prefix}.{key}', value, decimals=decimals, unit=unit, sample=sample, stat_unit='waterbody', n={},
                rule='case of interval_case_selection.csv', inputs=CASE_INPUTS)
        add(f'{prefix}.mean_width', (days[upper] - days[lower]).mean(), decimals=2, unit='degC', sample=sample,
            stat_unit='waterbody-date', n=n, rule='mean over the product dates of the year of upper minus lower',
            inputs=CASE_INPUTS)
        for key, value in counts.items():
            add(f'{prefix}.{key}', value, decimals=0, unit='count', sample=sample, stat_unit='observation', n=n,
                rule='T observations of the case' + (', inside the product interval' if key == 'n_inside' else ''),
                inputs=CASE_INPUTS)
            totals[key] += value
    add('T.interval_cases.n_waterbodies', selection.site_id.nunique(), decimals=0, unit='count', sample=sample,
        stat_unit='waterbody', n={'cases': len(selection)}, rule='distinct site_id of the cases', inputs=CASE_INPUTS)
    for key, value in totals.items():
        add(f'T.interval_cases.{key}', value, decimals=0, unit='count', sample=sample, stat_unit='observation',
            n={'cases': len(selection)}, rule=f'sum over the cases of {key}', inputs=CASE_INPUTS)
