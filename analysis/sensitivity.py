"""Tables S9 and S10 and the grouping numbers, from RUN/sensitivity/ (module 7) and other files of the run folder.

table_embedding_ablation.csv, Table S10: ensemble with the embedding, and without minus with, on S and T over all depths
and by depth band.
table_shap_groupings.csv, Table S9: share of each group and of the meteorological groups by depth, for the merged
groups and the input types; the shares of the groups of Table 1 come from shap_correlation.py and are checked here.
Groupings: merge threshold and groups (Section 2.6); input pairs with |r| >= the threshold, within one group and
linking two groups.
Section 3.1.3: ranges over S and T of the paired differences in mean bias at >= 10 m and in RMSE at >= 20 m, and
the largest absolute RMSE difference in the upper 10 m except S at 5-10 m.
Section 3.2: range over the groupings of the meteorological share at <= 3 m and of the other groups' share at >= 5 m.
"""

import json

import numpy as np
import pandas as pd

from analysis.common import (DEPTH_BANDS, add_errors, add_intervals, depth_bands, depth_id, read_csv, runtime_settings,
                             same_rows, slug, write_table)
from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import bootstrap_metrics_by_lake
from lake_model.interpretability.features import DEPTH_LABELS, MET_FEATURES
from lake_model.sensitivity import GROUPINGS

ALL_DEPTHS = ('all_depths', 'All depths')
ROWS = ['site_id', 'date', 'depth_idx', 'Hylak_id', 'depth_value', 'true_temp']  # columns that name a row
HEADERS = {'lake_rmse': 'Lake-weighted RMSE', 'pooled_rmse': 'Pooled RMSE', 'bias': 'Mean bias'}
# Predictors of the bootstrap over all depths: only the ensemble is reported, but the call takes the encoders too,
# since the column set can change the last bits of the ensemble intervals.
PREDICTORS = (*ENCODER_TYPES, 'ensemble')
FITS = {'with_embedding': 'with', 'without_embedding': 'without'}  # fit of lake_model.sensitivity.embedding -> id part
WITH = 'the fit with the embedding'  # its name in the rules
# Grouping of lake_model.sensitivity.groupings: row label, with the merge threshold of groupings.json.
GROUPING_LABELS = {'physics': 'Feature groups of Table 1', 'merged': 'Groups merged at |r| ≥ {threshold:g}',
                   'source': 'Input types'}
SHARE_TOLERANCE = 0.05  # percentage points: largest difference of a group share of Table 1 between modules 5 and 7
SHALLOW, DEEP = 3, 5  # m: share ranges of the meteorological groups at depths <= SHALLOW, of the others at >= DEEP
# Ranges over S and T of the paired differences of Section 3.1.3: id part, depth bands, statistics.
DIFFERENCE_RANGES = (('bias.depth_ge_10m', ('depth_10_20', 'depth_20_plus'), ('bias',)),
                     ('rmse.depth_ge_20m', ('depth_20_plus',), ('lake_rmse', 'pooled_rmse')))
# RMSE differences in the upper 10 m bounded in Section 3.1.3, which describes S at 5-10 m separately.
UPPER_RMSE = (('S', 'depth_0_5'), ('T', 'depth_0_5'), ('T', 'depth_5_10'))


def run(context):
    """Write Tables S10 and S9 and add their numbers."""
    write_table(context.out, 'embedding_ablation', embedding(context))
    write_table(context.out, 'shap_groupings', groupings(context))


def embedding(context):
    """Table S10: the ensemble of the fit with the embedding and the paired difference without minus with, on S and T
    over all depths and by depth band, with lake-object bootstrap intervals; the rows of both fits must be those of
    the final models. Also the Section 3.1.3 numbers taken from these differences (DIFFERENCE_RANGES, UPPER_RMSE)."""
    numbers = context.numbers
    primary = f"{round(100 * runtime_settings(context)['glm_sampling_rate']):03d}"
    table = []
    for role in 'ST':
        final = f'predictions_{role}_{primary}'
        sources = {name: f'predictions_{role}_{name}' for name in FITS}
        frames = {name: read_csv(context.file(key)) for name, key in {'final': final, **sources}.items()}
        if not same_rows(frames.values(), ROWS):
            raise ValueError(f'The {role} predictions of the two fits and of the final models differ in rows')
        data = frames['final'][['Hylak_id', 'true_temp']].copy()
        for name, arm in FITS.items():
            for predictor in PREDICTORS:
                data[f'pred_{arm}_{predictor}'] = frames[name][f'pred_{predictor}'].to_numpy()
        bands = depth_bands(frames['final'].depth_value)
        parts = [(ALL_DEPTHS, PREDICTORS, data),
                 *((band, ('ensemble',), data[bands == band[0]]) for band in DEPTH_BANDS.items())]
        for (key, label), predictors, part in parts:
            columns = [f'pred_{arm}_{predictor}' for predictor in predictors for arm in FITS.values()]
            intervals, pairs = bootstrap_metrics_by_lake(
                part[['Hylak_id', 'true_temp', *columns]], with_bias=True,
                comparison_pairs=[('without_ensemble', 'with_ensemble')])
            first = intervals.iloc[0]
            n = {'lake_objects': int(first.n_lakes), 'observations': int(first.n_observations),
                 'bootstrap_replicates': int(first.n_bootstrap)}
            add_errors(numbers, f'{role}.embedding.{key}', first, ('lake_objects', 'observations'), 0,
                       f'{role}, {label}', list(sources.values()))
            fit = add_intervals(
                numbers, f'{role}.embedding.with.ensemble.{key}', intervals[intervals.model.eq('with_ensemble')],
                f'pred_ensemble of {WITH}', f'{role}, {WITH}, {label}', n, [sources['with_embedding']])
            difference = add_intervals(
                numbers, f'{role}.embedding.without_minus_with.ensemble.{key}', pairs,
                f'pred_ensemble of the fit without the embedding minus that of {WITH}', f'{role}, {label}', n,
                list(sources.values()))
            row = {'Set': role, 'Depth band': label}
            table += [{**row, 'Fit': 'With embedding', 'Lake objects': f"{n['lake_objects']:,}",
                       'Obs.': f"{n['observations']:,}", **{HEADERS[stat]: fit[stat] for stat in HEADERS}},
                      {**row, 'Fit': 'Without minus with', 'Lake objects': '', 'Obs.': '',
                       **{HEADERS[stat]: difference[stat] for stat in HEADERS}}]
    for part, bands, stats in DIFFERENCE_RANGES:
        ids = [f'{role}.embedding.without_minus_with.ensemble.{band}.{stat}'
               for role in 'ST' for band in bands for stat in stats]
        values = [numbers.entries[number]['value'] for number in ids]
        for stat, word, pick in (('min', 'smallest', min), ('max', 'largest', max)):
            numbers.add(f'embedding.without_minus_with.ensemble.{part}.{stat}', pick(values), decimals=2,
                        unit='degC', sample='S and T', stat_unit='paired difference', n={'differences': len(ids)},
                        rule=f'{word} of ' + ', '.join(ids),
                        inputs=[f'predictions_{role}_{name}' for role in 'ST' for name in FITS])
    upper = [f'{role}.embedding.without_minus_with.ensemble.{band}.{stat}'
             for role, band in UPPER_RMSE for stat in ('lake_rmse', 'pooled_rmse')]
    numbers.add('embedding.without_minus_with.ensemble.rmse.depth_lt_10m.max_abs',
                max(abs(numbers.entries[number]['value']) for number in upper), decimals=2, unit='degC',
                sample='; '.join(f'{role}, {DEPTH_BANDS[band]}' for role, band in UPPER_RMSE),
                stat_unit='paired difference', n={'differences': len(upper)},
                rule='largest absolute value of ' + ', '.join(upper),
                inputs=[f'predictions_{role}_{name}' for role in 'ST' for name in FITS])
    return pd.DataFrame(table, columns=['Set', 'Depth band', 'Fit', 'Lake objects', 'Obs.', *HEADERS.values()])


def correlated_pairs(context, record):
    """Input pairs with |r| >= the merge threshold, and those of them within one group of PHYSICS_GROUPS; the others
    must be the linking pairs of groupings.json."""
    groups = record['groupings']['physics']
    features = [feature for names in groups.values() for feature in names]
    group = np.repeat(np.arange(len(groups)), [len(names) for names in groups.values()])  # group of each feature
    correlation = read_csv(context.file('correlation_features'), index_col=0).loc[features, features]
    correlated = np.triu(correlation.abs().to_numpy() >= record['merge_threshold'], k=1)  # each pair once
    within = correlated & (group[:, None] == group[None, :])
    linking = {frozenset((features[i], features[j])) for i, j in zip(*np.nonzero(correlated & ~within))}
    if linking != {frozenset((link['first'], link['second'])) for link in record['links']}:
        raise ValueError('The input pairs of different groups with |r| at or above the merge threshold are not the '
                         'links of groupings.json')
    fields = dict(decimals=0, unit='count', sample='all waterbody-date profiles', stat_unit='input pair',
                  inputs=['correlation_features', 'groupings'])
    context.numbers.add('shap_groupings.correlated_pairs', int(correlated.sum()),
                        n={'pairs': len(features) * (len(features) - 1) // 2},
                        rule='pairs of inputs of PHYSICS_GROUPS with |r| at or above the merge threshold', **fields)
    context.numbers.add('shap_groupings.correlated_pairs.within_group', int(within.sum()),
                        n={'pairs': int(correlated.sum())},
                        rule='pairs of shap_groupings.correlated_pairs whose two inputs are in the same group of '
                             'PHYSICS_GROUPS', **fields)


def groupings(context):
    """Table S9 under the merged and source groupings, the numbers of the groupings, and the ranges over the
    groupings of the share of the meteorological groups at depths <= SHALLOW and of the other groups at depths >=
    DEEP. The shares of the physics grouping (the groups of Table 1) are written by shap_correlation.py and only
    checked here."""
    add = context.numbers.add
    record = json.loads(context.file('groupings').read_text())
    depths = [float(label.removesuffix('m')) for label in DEPTH_LABELS]
    origin = dict(sample='model inputs', n={}, inputs=['groupings'])
    add('shap_groupings.merge_threshold', record['merge_threshold'], decimals=1, unit='r', stat_unit='input pair',
        rule='|r| of two inputs of different groups of PHYSICS_GROUPS from which their groups are merged',
        **origin)
    add('shap_groupings.merged.linking_pairs', len(record['links']), decimals=0, unit='count', stat_unit='input pair',
        rule='pairs of inputs of different groups of PHYSICS_GROUPS with |r| at or above the merge threshold',
        **origin)
    correlated_pairs(context, record)
    table, meteorological_shares, other_shares = [], [], []
    for name in GROUPINGS:
        key, members = f'ensemble_grouped_shap_{name}', record['groupings'][name]
        grouping = GROUPING_LABELS[name].format(threshold=record['merge_threshold'])
        shap = read_csv(context.file(key), index_col=0)
        if list(shap.columns) != DEPTH_LABELS or list(shap.index) != list(members):
            raise ValueError(f'{key}.csv needs the groups of groupings.json as rows and the columns DEPTH_LABELS')
        shap = shap.set_axis(depths, axis=1)
        add(f'shap_groupings.{name}.groups', len(members), decimals=0, unit='count', stat_unit='group',
            rule=f'groups of the {name} grouping', **origin)
        fields = dict(sample='T', stat_unit='profile', n={'groups': len(members), 'depths': len(depths)})
        total = shap.sum()
        meteorological = [group for group, names in members.items() if set(names) <= set(MET_FEATURES)]
        other = [group for group, names in members.items() if set(names).isdisjoint(MET_FEATURES)]
        if len(meteorological) + len(other) != len(members):
            raise ValueError(f'A group of the {name} grouping has both meteorological and other inputs')
        met = shap.loc[meteorological].sum()
        series = {slug(group): (group, shap.loc[group], f'mean absolute grouped SHAP value of {group}')
                  for group in members}
        if len(meteorological) > 1:
            series['meteorological_sum'] = (
                'Meteorological groups', met,
                'sum over the meteorological groups of the mean absolute grouped SHAP value')
        for part, (label, values, rule) in series.items():
            if name == 'physics':
                shares = [100 * values[at] / total[at] for at in depths]
                written = np.array([context.numbers.entries[f'shap.{part}.share.{depth_id(at)}']['value']
                                    for at in depths], dtype=float)
                if not np.allclose(shares, written, rtol=0, atol=SHARE_TOLERANCE, equal_nan=True):
                    raise ValueError(f'The shares of {label} differ between modules 5 and 7')
                continue
            cells = [add(f'shap_groupings.{name}.{part}.share.{depth_id(at)}', 100 * values[at] / total[at],
                         decimals=1, unit='percent', inputs=[key], **fields,
                         rule=f'100 * {rule} / its sum over the {len(members)} groups, at {at:g} m')
                     for at in depths]
            table.append([grouping, label, *cells])
        meteorological_shares.append(100 * met / total)
        other_shares.append(100 * shap.loc[other].sum() / total)

    ranges = {f'meteorological_sum.share.depth_le_{depth_id(SHALLOW)}':
              (meteorological_shares, 'meteorological', [at for at in depths if at <= SHALLOW], f'<= {SHALLOW} m'),
              f'static_embedding_sum.share.depth_ge_{depth_id(DEEP)}':
              (other_shares, 'lake attribute and embedding', [at for at in depths if at >= DEEP], f'>= {DEEP} m')}
    for part, (shares, kind, window, where) in ranges.items():
        values = [share[at] for share in shares for at in window]
        for stat, word, pick in (('min', 'smallest', min), ('max', 'largest', max)):
            add(f'shap_groupings.{part}.{stat}', pick(values), decimals=1, unit='percent', sample='T',
                stat_unit='profile', n={'groupings': len(GROUPINGS), 'depths': len(window)},
                inputs=[f'ensemble_grouped_shap_{name}' for name in GROUPINGS],
                rule=f'{word}, over the {len(GROUPINGS)} groupings and the depths {where}, of 100 * the sum over the '
                     f'{kind} groups of the mean absolute grouped SHAP value / its sum over the groups')
    return pd.DataFrame(table, columns=['Grouping', 'Group', *(f'{at:g} m' for at in depths)])
