"""Table 1, Figure 5, Figure S2 and Table S9: feature groups, grouped SHAP values and input correlations.

table_1.csv, Table 1: the groups of PHYSICS_GROUPS with their inputs; numbers of inputs by group and by input type.
Figure 5 and Section 3.2: grouped SHAP value of the ensemble by group and depth; sums, peaks, means, ranks, crossings.
Section 3.2: the T waterbodies with an observation at each SHAP depth.
table_shap_shares.csv, Table S9: shares under the groups of Table 1, and the T profiles and waterbodies by depth.
Figure S2 and Section 3.2: r of named input pairs, pairs with |r| > THRESHOLD, largest |r| of latitude with embedding.
"""

import numpy as np
import pandas as pd

from analysis.common import depth_id, exact_decimals, read_csv, slug, window_id, write_table
from lake_model.interpretability.features import (ALL_FEATURES, DEPTH_INDICES, DEPTH_LABELS, EMBED_FEATURES,
                                                  MET_FEATURES, PHYSICS_GROUPS, STATIC_FEATURES)

# PHYSICS_GROUPS index key -> input type and its feature names, in the row order of Table 1.
INPUT_TYPES = {'met_var': ('meteorological', MET_FEATURES), 'static_idx': ('static', STATIC_FEATURES),
               'embed_idx': ('embedding', EMBED_FEATURES)}
RANK_WINDOW = (5, 10)       # depth window (m, inclusive) of the largest rank of each group
# Input pairs whose r is reported: matrix file, feature, feature.
PAIRS = (('correlation_met', 'LongWave', 'AirTemp'), ('correlation_static', 'Lake_area', 'Vol_total'),
         ('correlation_static', 'Lake_area', 'Wshd_area'))
THRESHOLD = 0.5             # |r| above which an input pair counts as correlated
LATITUDE = 'Pour_lat'
SHAP = ['ensemble_grouped_shap']


def top_run(holds, condition):
    """Deepest depth d such that holds is true at every depth <= d (None if there is none), and its rule."""
    run = np.logical_and.accumulate(holds.to_numpy())
    return (holds.index[run][-1] if run.any() else None,
            f'deepest depth d such that {condition} at every depth <= d')


def bottom_run(holds, condition):
    """Shallowest depth d such that holds is true at every depth >= d (None if there is none), and its rule."""
    run = np.logical_and.accumulate(holds.to_numpy()[::-1])[::-1]
    return (holds.index[run][0] if run.any() else None,
            f'shallowest depth d such that {condition} at every depth >= d')


def run(context):
    """Write Tables 1 and S9 (table_1.csv, table_shap_shares.csv) and add the group, SHAP and correlation numbers."""
    members = feature_groups(context)
    shares(context, members, *grouped_shap(context, members))
    correlations(context)


def feature_groups(context):
    """Table 1 and the number of inputs by group and type; returns group -> (input type, inputs) in table order."""
    members = {}
    for key, (kind, names) in INPUT_TYPES.items():
        members.update({group: (kind, [names[i] for i in spec[key]])
                        for group, spec in PHYSICS_GROUPS.items() if key in spec})
    add = context.numbers.add
    fields = dict(decimals=0, unit='count', sample='model inputs', stat_unit='input feature', n={}, inputs=[])
    for group, (_, names) in members.items():
        add(f'feature_groups.{slug(group)}.features', len(names), rule=f'inputs of {group} in PHYSICS_GROUPS',
            **fields)
    for kind, _ in INPUT_TYPES.values():
        add(f'features.{kind}.count', sum(len(names) for k, names in members.values() if k == kind),
            rule=f'{kind} inputs over the groups of PHYSICS_GROUPS', **fields)
    add('features.count', sum(len(names) for _, names in members.values()),
        rule='inputs over the groups of PHYSICS_GROUPS', **fields)
    add('feature_groups.count', len(members), rule='groups in PHYSICS_GROUPS', **fields)
    write_table(context.out, '1', pd.DataFrame(
        [[group, str(len(names)), ', '.join(names)] for group, (_, names) in members.items()],
        columns=['Feature group', 'Number of features', 'Input features']))
    return members


def depth_support(context, depths):
    """T profiles and waterbodies with an observation at each SHAP depth."""
    rows = read_csv(context.file('test_predictions'), usecols=['site_id', 'date', 'depth_idx'])
    support = (rows[rows.depth_idx.isin(DEPTH_INDICES)].groupby('depth_idx')
               .agg(profiles=('date', 'size'), waterbodies=('site_id', 'nunique'))
               .reindex(DEPTH_INDICES, fill_value=0).set_axis(depths))
    for (depth, row), index in zip(support.iterrows(), DEPTH_INDICES):
        context.numbers.add(f'T.shap_depth.{depth_id(depth)}.waterbodies', int(row.waterbodies), decimals=0,
                            unit='count', sample='T', stat_unit='waterbody', n={'profiles': int(row.profiles)},
                            rule=f'distinct site_id of the rows at depth_idx {index}', inputs=['test_predictions'])
    return support


def grouped_shap(context, members):
    """Figure 5: grouped SHAP values by group and depth, the meteorological and the static and embedding sums, peak
    depths, means over the depths, ranks, and the depths at which the order reverses; returns the values and
    depth_support."""
    shap = read_csv(context.file('ensemble_grouped_shap'), index_col=0)
    if list(shap.columns) != DEPTH_LABELS or sorted(shap.index) != sorted(members):
        raise ValueError('ensemble_grouped_shap.csv needs one row per group and the columns DEPTH_LABELS')
    depths = [float(label.removesuffix('m')) for label in DEPTH_LABELS]
    shap = shap.loc[list(members)].set_axis(depths, axis=1)
    support = depth_support(context, depths)
    meteorological = [group for group, (kind, _) in members.items() if kind == 'meteorological']
    met, other = shap.loc[meteorological].sum(), shap.drop(index=meteorological).sum()
    series = {slug(group): (shap.loc[group], f'mean absolute grouped SHAP value of {group}') for group in members}
    series['meteorological_sum'] = (met, 'sum over the meteorological groups of the mean absolute grouped SHAP value')
    series['static_embedding_sum'] = (other, 'sum over the static and embedding groups of the mean absolute grouped '
                                              'SHAP value')

    add = context.numbers.add
    every = {'depths': len(depths)}
    value = dict(decimals=3, unit='degC', sample='T', stat_unit='profile', inputs=SHAP)
    place = dict(unit='m', sample='T', stat_unit='depth', n=every, inputs=SHAP)
    rank = dict(decimals=0, unit='rank', sample='T', stat_unit='group', n=every, inputs=SHAP)
    for key, (values, rule) in series.items():
        for at in depths:
            add(f'shap.{key}.{depth_id(at)}', values[at], rule=f'{rule} at {at:g} m',
                n={'profiles': int(support.profiles[at]), 'waterbodies': int(support.waterbodies[at])}, **value)
        if key != 'meteorological_sum':  # peak depths of the groups and of the static and embedding sum
            peak = values.idxmax()
            add(f'shap.{key}.peak_depth', peak, decimals=exact_decimals(peak), rule=f'depth of the largest {rule}',
                **place)

    overall, ranks = shap.mean(axis=1), shap.rank(ascending=False, method='min')
    low, high = RANK_WINDOW
    inside = [at for at in depths if low <= at <= high]
    for group in members:
        key = slug(group)
        add(f'shap.{key}.overall', overall[group], n=every,
            rule=f'mean over the depths of the mean absolute grouped SHAP value of {group}', **value)
        add(f'shap.{key}.{window_id(low, high)}.max_rank', int(ranks.loc[group, inside].max()), **rank,
            rule=f'largest rank of {group} among the {len(members)} groups over the depths in [{low}, {high}] m, '
                 '1 = largest')

    largest = shap.idxmax()
    surface = largest.iloc[0]
    add('shap.largest_at_surface.group', surface, decimals=None, unit='name', sample='T', stat_unit='group',
        n=every, rule='group with the largest value at the shallowest depth', inputs=SHAP)
    changes = {
        'shap.meteorological_sum_larger.deepest_depth':
            top_run(met > other, 'the meteorological sum exceeds the static and embedding sum'),
        'shap.static_embedding_sum_larger.shallowest_depth':
            bottom_run(other > met, 'the static and embedding sum exceeds the meteorological sum'),
        'shap.largest_at_surface.deepest_depth': top_run(largest.eq(surface), f'{surface} is the largest group'),
    }
    for group in members:
        if group != surface:
            changes[f'shap.{slug(group)}.above_largest_at_surface.shallowest_depth'] = bottom_run(
                shap.loc[group] > shap.loc[surface], f'{group} exceeds {surface}')
    for name, (at, rule) in changes.items():
        if at is not None:
            add(name, at, decimals=exact_decimals(at), rule=rule, **place)
    through = changes['shap.largest_at_surface.deepest_depth'][0]
    add('shap.largest_at_surface.min', shap.loc[surface, :through].min(), n=every,
        rule=f'smallest value of {surface} over the depths from the surface at which it is the largest group',
        **value)
    return shap, support


def shares(context, members, shap, support):
    """Table S9, table_shap_shares.csv: 100 * the mean absolute grouped SHAP value of each group, and of the
    meteorological groups together, / the sum over the groups, by depth; and the T profiles and waterbodies."""
    total = shap.sum()
    series = {slug(group): (group, shap.loc[group], f'mean absolute grouped SHAP value of {group}')
              for group in members}
    meteorological = [group for group, (kind, _) in members.items() if kind == 'meteorological']
    series['meteorological_sum'] = ('Meteorological groups', shap.loc[meteorological].sum(),
                                    'sum over the meteorological groups of the mean absolute grouped SHAP value')
    add, table = context.numbers.add, []
    for key, (label, values, rule) in series.items():
        cells = [add(f'shap.{key}.share.{depth_id(at)}', 100 * values[at] / total[at], decimals=1, unit='percent',
                     sample='T', stat_unit='profile', inputs=SHAP,
                     n={'profiles': int(support.profiles[at]), 'waterbodies': int(support.waterbodies[at])},
                     rule=f'100 * {rule} / its sum over the {len(members)} groups, at {at:g} m')
                 for at in shap.columns]
        table.append([label, *cells])
    table += [[label, *(f'{int(count):,}' for count in support[column])]
              for label, column in (('Profiles', 'profiles'), ('Waterbodies', 'waterbodies'))]
    write_table(context.out, 'shap_shares',
                pd.DataFrame(table, columns=['Row', *(f'{at:g} m' for at in shap.columns)]))


def correlations(context):
    """Figure S2 and Section 3.2: Pearson r of the input pairs in PAIRS, the input pairs with |r| > THRESHOLD among
    all inputs and among the embedding dimensions, and the largest |r| of LATITUDE with an embedding dimension."""
    add = context.numbers.add
    for key, first, second in PAIRS:
        add(f'corr.{first}.{second}', read_csv(context.file(key), index_col=0).at[first, second], decimals=2,
            unit='r', sample='all waterbody-date profiles', stat_unit='profile', n={},
            rule=f'Pearson r of {first} and {second}', inputs=[key])
    matrix = read_csv(context.file('correlation_features'), index_col=0).loc[ALL_FEATURES, ALL_FEATURES]
    above = np.triu(np.abs(matrix.to_numpy()) > THRESHOLD, k=1)
    embedding = matrix.index.isin(EMBED_FEATURES)
    dimensions = int(embedding.sum())
    prefix = 'corr.abs_r_above_' + f'{THRESHOLD:g}'.replace('.', 'p')
    fields = dict(sample='all waterbody-date profiles', stat_unit='input pair', inputs=['correlation_features'])
    count = dict(decimals=0, unit='count', **fields)
    add(f'{prefix}.pairs', int(above.sum()), n={'pairs': len(matrix) * (len(matrix) - 1) // 2},
        rule=f'input pairs with |r| > {THRESHOLD:g}', **count)
    add(f'{prefix}.embedding_pairs', int(above[np.ix_(embedding, embedding)].sum()),
        n={'pairs': dimensions * (dimensions - 1) // 2},
        rule=f'input pairs of two embedding dimensions with |r| > {THRESHOLD:g}', **count)
    add(f'corr.{LATITUDE}.embedding.max_abs_r', matrix.loc[LATITUDE, EMBED_FEATURES].abs().max(), decimals=2,
        unit='r', n={'pairs': dimensions}, rule=f'largest |r| of {LATITUDE} with an embedding dimension', **fields)
