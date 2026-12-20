"""Table 3 and Table S8 (Sections 3.1.1 and 4): errors of the selected ensemble on T by stratum.

table_3.csv: Table 3, errors by attribute tertile and state group, with lake-object bootstrap intervals. The mean
bias of the stratum with the highest lake-weighted RMSE, quoted in the text, goes only to paper_numbers.json.
table_S8.csv: Table S8, errors by month and depth band, with the monthly prediction-interval coverage.
"""

import calendar

import numpy as np
import pandas as pd

from analysis.common import (DEPTH_BANDS, ERRORS, TERTILE_LABELS, add_errors, depth_bands, read_csv, tertile_groups,
                             waterbodies, write_table)
from lake_model.evaluation.metrics import BOOTSTRAP_CONFIDENCE_LEVEL, bootstrap_metrics_by_lake, error_summary

PREDICTION = 'pred_ensemble'
INTERVAL_METHOD = 'spread_plus_floor'
# Id part, site_metadata.csv column, row label, unit, decimals of the printed thresholds.
TERTILE_ATTRIBUTES = (
    ('mean_depth', 'Depth_avg', 'Mean depth (m)', 'm', 1),
    ('surface_area', 'Lake_area', 'Surface area (km²)', 'km2', 2),
    ('volume', 'Vol_total', 'Volume (10⁶ m³)', '10^6 m3', 2),
    ('latitude', 'Pour_lat', 'Latitude (°N)', 'degN', 2),
)
# State: id part of its state group; the groups and their states are printed in this order (Table 3).
STATE_REGIONS = {
    'MN': 'MN', 'WI': 'WI_MI', 'MI': 'WI_MI',
    **dict.fromkeys(('IA', 'IL', 'IN', 'MO', 'AR'), 'IA_IL_IN_MO_AR'),
    'ND': 'ND_SD', 'SD': 'ND_SD',
}
CI = f'{BOOTSTRAP_CONFIDENCE_LEVEL:.0%} CI'
# Quantile of each interval bound over the bootstrap replicates, as in analysis.common.add_intervals.
QUANTILES = {'lower': (1 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2, 'upper': (1 + BOOTSTRAP_CONFIDENCE_LEVEL) / 2}
WATERBODY_INPUTS = ['site_roles', 'site_metadata', 'lake_metadata']
TEST_INPUTS = ['test_predictions', *WATERBODY_INPUTS]


def run(context):
    """Write table_3.csv (Table 3) and table_S8.csv (Table S8) and add their numbers."""
    lakes = waterbodies(context)
    rows = read_csv(context.file('test_predictions'),
                    usecols=['site_id', 'Hylak_id', 'date', 'depth_value', 'true_temp', PREDICTION])
    rows = rows.merge(lakes, on=['site_id', 'Hylak_id'], how='left', validate='many_to_one', indicator=True)
    if not rows.pop('_merge').eq('both').all():
        raise ValueError('test_predictions.csv has waterbodies that site_roles.csv does not list')
    table_3(context, rows, lakes)
    table_s8(context, rows)


def strata(numbers, rows, lakes):
    """Add the tertile thresholds; return (attribute label, stratum label, id prefix, sample, rows) of the
    tertile strata and of the state groups present in rows."""
    reference = np.isfinite(lakes[[column for _, column, *_ in TERTILE_ATTRIBUTES]]).all(axis=1)
    numbers.add('tertiles.reference_waterbodies', int(reference.sum()), decimals=0, unit='count',
                sample='all waterbodies', stat_unit='waterbody', n={},
                rule='waterbodies with finite Depth_avg, Lake_area, Vol_total and Pour_lat', inputs=WATERBODY_INPUTS)
    result = []
    for key, column, label, unit, decimals in TERTILE_ATTRIBUTES:
        groups, lower, upper = tertile_groups(rows[column], lakes[column])
        n = {'waterbodies': int(np.isfinite(lakes[column]).sum())}
        t1, t2 = (numbers.add(f'tertiles.{key}.threshold_{i}', value, decimals=decimals, unit=unit,
                              sample='all waterbodies', stat_unit='waterbody', n=n,
                              rule=f'np.quantile of {column} over the waterbodies, q = {i}/3',
                              inputs=WATERBODY_INPUTS)
                  for i, value in ((1, lower), (2, upper)))
        labels = (f'≤{t1}', f'{t1}–{t2}', f'>{t2}')
        conditions = (f'{column} <= threshold_1', f'threshold_1 < {column} <= threshold_2', f'{column} > threshold_2')
        result += [(label, stratum, f'T.{key}_tertile.{tertile}', f'T, {condition}', rows[groups == tertile])
                   for tertile, stratum, condition in zip(TERTILE_LABELS, labels, conditions)]
    regions = rows.state.map(STATE_REGIONS)
    if regions.isna().any():
        raise ValueError(f'No state group for {sorted(set(rows.state[regions.isna()]))}')
    for region in dict.fromkeys(STATE_REGIONS.values()):
        group = rows[regions == region]
        present = set(group.state)
        states = ', '.join(state for state, name in STATE_REGIONS.items() if name == region and state in present)
        if states:
            result.append(('State', states, f'T.state_group.{region}', f'T, state in {states}', group))
    return result


def table_3(context, rows, lakes):
    """Table 3: lake objects, lake-weighted and pooled RMSE with bootstrap intervals per stratum; also the mean
    bias of the stratum with the highest lake-weighted RMSE."""
    numbers = context.numbers
    table, summaries = [], {}
    for attribute, stratum, prefix, sample, group in strata(numbers, rows, lakes):
        summary = error_summary(group, PREDICTION)
        summaries[prefix] = summary, sample
        texts = add_errors(numbers, prefix, summary, ('lake_objects', 'lake_rmse', 'pooled_rmse'), 3, sample,
                           TEST_INPUTS)
        intervals = bootstrap_metrics_by_lake(group[['Hylak_id', 'true_temp', PREDICTION]])[0]
        for interval in intervals.itertuples():
            name = 'lake_rmse' if interval.metric == 'lake_weighted_rmse' else 'pooled_rmse'
            _, unit, stat_unit, rule = ERRORS[name]
            n = {'lake_objects': interval.n_lakes, 'observations': interval.n_observations,
                 'bootstrap_replicates': interval.n_bootstrap}
            for bound in ('lower', 'upper'):
                texts[f'{name}_ci_{bound}'] = numbers.add(
                    f'{prefix}.{name}_ci_{bound}', getattr(interval, f'ci_{bound}'), decimals=3, unit=unit,
                    sample=sample, stat_unit=stat_unit, n=n, inputs=TEST_INPUTS,
                    rule=f'{QUANTILES[bound]:g} quantile over the lake-object bootstrap replicates of: {rule}')
        row = {'Attribute': attribute, 'Stratum': stratum, 'Lake objects': texts['lake_objects']}
        for label, name in (('Lake-weighted RMSE', 'lake_rmse'), ('Pooled RMSE', 'pooled_rmse')):
            row[f'{label} / Estimate'] = texts[name]
            row[f'{label} / {CI}'] = f"{texts[f'{name}_ci_lower']}–{texts[f'{name}_ci_upper']}"
        table.append(row)
    top = max(summaries, key=lambda key: np.nan_to_num(summaries[key][0]['lake_weighted_rmse'], nan=-np.inf))
    add_errors(numbers, top, summaries[top][0], ('bias',), 2, summaries[top][1], TEST_INPUTS)
    write_table(context.out, '3', pd.DataFrame(table))


def table_s8(context, rows):
    """Table S8: (a) errors and interval coverage by month, (b) lake-weighted RMSE and bias, (c) lake objects
    by month and depth band."""
    numbers = context.numbers
    rows = rows.assign(month=rows.date.dt.month, band=depth_bands(rows.depth_value))
    intervals = read_csv(context.file('prediction_intervals'), usecols=['date', 'method', 'covered'])
    intervals = intervals[intervals.method.eq(INTERVAL_METHOD)]
    coverage = intervals.groupby(intervals.date.dt.month).covered.agg(['sum', 'size'])
    panels = {'a': [], 'b': [], 'c': []}
    for month, group in rows.groupby('month'):
        name = calendar.month_name[month]
        prefix, sample = f'T.month.{name.lower()}', f'T, month {month}'
        a = add_errors(numbers, prefix, error_summary(group, PREDICTION),
                       ('lake_objects', 'observations', 'lake_rmse', 'pooled_rmse', 'bias'), 3, sample,
                       ['test_predictions'])
        covered, total = (int(value) for value in coverage.loc[month])
        a['coverage'] = numbers.add_percent(f'{prefix}.coverage', covered, total, 1, stat_unit='observation',
                                            sample=f'{sample}, {INTERVAL_METHOD} intervals',
                                            n={'covered': covered, 'observations': total},
                                            rule='100 * covered / observations', inputs=['prediction_intervals'])
        panels['a'].append({'panel': 'a', 'Month': name, 'Lake objects': a['lake_objects'],
                            'Obs.': f"{int(a['observations']):,}",
                            'Lake-weighted RMSE': a['lake_rmse'], 'Pooled RMSE': a['pooled_rmse'],
                            'Mean bias': a['bias'], 'Coverage (%)': a['coverage']})
        b, c = {'panel': 'b', 'Month': name}, {'panel': 'c', 'Month': name}
        for band, cell in group.groupby('band', observed=True):
            label = DEPTH_BANDS[band]
            texts = add_errors(numbers, f'{prefix}.{band}', error_summary(cell, PREDICTION),
                               ('lake_objects', 'lake_rmse', 'bias'), 3, f'{sample}, {label}', ['test_predictions'])
            b[f'{label} / RMSE'], b[f'{label} / Bias'] = texts['lake_rmse'], texts['bias']
            c[label] = texts['lake_objects']
        panels['b'].append(b)
        panels['c'].append(c)
    write_table(context.out, 'S8', pd.DataFrame([row for panel in panels.values() for row in panel]).fillna(''))
