"""Table S1 and Figure 1: study population, subsets, depth grid and raw records (Sections 2.2, 3.1 and 4)."""

import calendar
from itertools import groupby

import numpy as np
import pandas as pd

from analysis.common import (ATTRIBUTES, USED_INPUTS, exact_decimals, read_csv, runtime_settings, used_profiles,
                             waterbodies, write_table)

WINTER_MONTHS = (12, 1, 2, 3)
SUBSETS = (  # id, row label, purpose, sample
    ('R', 'R', 'Model development', 'R'),
    ('H', 'H', 'Hyperparameter tuning', 'H (tuning subset of R)'),
    ('R_minus_H', 'R∖H', 'Out-of-fold predictions', 'R excluding H'),
    ('S', 'S', 'Ensemble selection', 'S'),
    ('C', 'C', 'Interval calibration', 'C'),
    ('T', 'T', 'Final evaluation', 'T'),
    ('all', 'Total', '', 'all waterbodies'),
)
COUNTS = (  # id, column, statistical unit, rule, inputs
    ('lake_objects', 'Lake objects', 'lake object', 'distinct Hylak_id', ['site_roles']),
    ('waterbodies', 'Waterbodies', 'waterbody', 'distinct site_id', ['site_roles']),
    ('lake_object_dates', 'Lake-object dates', 'lake-object date',
     'distinct (Hylak_id, date) of the used observations', USED_INPUTS),
    ('waterbody_dates', 'Waterbody dates', 'profile',
     'distinct (site_id, date) of the used observations', USED_INPUTS),
    ('observations', 'Obs.', 'observation', 'rows of the used observations', USED_INPUTS),
)


def subset_masks(lakes):
    """Waterbody masks of the subsets; H is the hyperparameter-tuning part of R."""
    r, tuning = lakes.role.eq('R'), lakes.tuning_role.ne('none')
    return {'R': r, 'H': r & tuning, 'R_minus_H': r & ~tuning, 'S': lakes.role.eq('S'),
            'C': lakes.role.eq('C'), 'T': lakes.role.eq('T'), 'all': pd.Series(True, index=lakes.index)}


def add_subsets(context, lakes, masks):
    """Table S1, the T share of lake objects, the folds and the T lake objects per maximum-depth stratum."""
    numbers = context.numbers
    observations = used_profiles(context)
    rows = []
    for key, label, purpose, sample in SUBSETS:
        members = lakes[masks[key]]
        part = observations[observations.site_id.isin(members.site_id)]
        counts = dict(lake_objects=members.Hylak_id.nunique(), waterbodies=len(members),
                      lake_object_dates=len(part[['Hylak_id', 'date']].drop_duplicates()),
                      waterbody_dates=len(part[['site_id', 'date']].drop_duplicates()), observations=len(part))
        size = {'lake_objects': counts['lake_objects'], 'waterbodies': counts['waterbodies']}
        for name, _, stat_unit, rule, inputs in COUNTS:
            numbers.add(f'{key}.{name}', counts[name], decimals=0, unit='count', sample=sample,
                        stat_unit=stat_unit, n=size, rule=rule, inputs=inputs)
        rows.append([label, purpose, *(f'{counts[name]:,}' for name, *_ in COUNTS)])
    write_table(context.out, 'S1', pd.DataFrame(rows, columns=['Subset', 'Purpose', *(c[1] for c in COUNTS)]))

    test, total = lakes[masks['T']], lakes.Hylak_id.nunique()
    numbers.add_percent('T.lake_object_share', test.Hylak_id.nunique(), total, 0, sample='T within all waterbodies',
                        stat_unit='lake object', n={'lake_objects': total}, rule='T lake objects / all lake objects',
                        inputs=['site_roles'])
    out_of_fold = lakes[masks['R_minus_H']]
    numbers.add('R_minus_H.folds', out_of_fold.fold.nunique(), decimals=0, unit='count', sample='R excluding H',
                stat_unit='fold', n={'lake_objects': out_of_fold.Hylak_id.nunique()}, rule='distinct fold',
                inputs=['site_roles'])
    for stratum, count in test.groupby('depth_stratum').Hylak_id.nunique().items():
        key = stratum.replace('>=', 'ge').replace('<', 'lt').replace('-', '_')
        numbers.add(f'T.max_depth_stratum.{key}.lake_objects', count, decimals=0, unit='count', sample='T',
                    stat_unit='lake object', n={'lake_objects': test.Hylak_id.nunique()},
                    rule=f'lake objects in stratum {stratum} m of the largest max_depth of their waterbodies',
                    inputs=['site_roles'])


def add_states(numbers, lakes, masks):
    """Number of states, lake objects and shares per state in all subsets and in R, and states absent from T."""
    inputs = ['site_roles', 'lake_metadata']
    states = lakes.state.nunique()
    numbers.add('all.states', states, decimals=0, unit='count', sample='all waterbodies', stat_unit='state',
                n={'waterbodies': len(lakes)}, rule='distinct state', inputs=inputs)
    for key in ('all', 'R'):
        members = lakes[masks[key]]
        total = members.Hylak_id.nunique()
        fields = dict(sample=key, stat_unit='lake object', n={'lake_objects': total}, inputs=inputs)
        for state, count in members.groupby('state').Hylak_id.nunique().items():
            numbers.add(f'{key}.state.{state}.lake_objects', count, decimals=0, unit='count',
                        rule='distinct Hylak_id of the state', **fields)
            numbers.add_percent(f'{key}.state.{state}.lake_object_share', count, total, 1,
                                rule='lake objects of the state / lake objects of the sample', **fields)
    numbers.add('T.states_absent', sorted(set(lakes.state) - set(lakes.state[masks['T']])), decimals=None,
                unit='state', sample='all waterbodies and T', stat_unit='state', n={'states': states},
                rule='states of the waterbodies without a waterbody in T', inputs=inputs)


def add_lake_objects(numbers, lakes):
    """Lake objects with several waterbodies, and the medians of mean depth and surface area over lake objects."""
    shared = lakes[lakes.groupby('Hylak_id').site_id.transform('size').gt(1)]
    numbers.add('all.lake_objects.shared', shared.Hylak_id.nunique(), decimals=0, unit='count',
                sample='all waterbodies', stat_unit='lake object', n={'waterbodies': len(shared)},
                rule='lake objects with more than one waterbody', inputs=['site_roles'])
    largest = shared[shared.Lake_area.eq(shared.Lake_area.max())]
    numbers.add('all.lake_objects.shared.largest_area.lake_names', sorted(largest.lake_name.astype(str)),
                decimals=None, unit='name', sample='all waterbodies', stat_unit='waterbody',
                n={'waterbodies': len(largest)},
                rule='lake_name of the waterbodies of the largest-area lake object with more than one waterbody',
                inputs=['site_roles', 'site_metadata', 'lake_metadata'])
    objects = lakes.drop_duplicates('Hylak_id')
    for column, unit, decimals in (('Depth_avg', 'm', 1), ('Lake_area', 'km2', 2)):
        numbers.add(f'all.{column}.median', objects[column].median(), decimals=decimals, unit=unit,
                    sample='all lake objects', stat_unit='lake object', n={'lake_objects': len(objects)},
                    rule=f'median of {column} over lake objects', inputs=['site_roles', 'site_metadata'])


def add_depth_grid(numbers, path):
    """Layers, ends and segments of equal spacing of the depth grid."""
    grid = np.load(path, allow_pickle=False)
    fields = dict(sample='depth grid', stat_unit='layer', n={'layers': len(grid)}, inputs=['depth_grid'])
    numbers.add('depth_grid.layers', len(grid), decimals=0, unit='count', rule='grid depths', **fields)
    for name, depth in (('top', grid[0]), ('bottom', grid[-1])):
        numbers.add(f'depth_grid.{name}', depth, decimals=exact_decimals(depth), unit='m',
                    rule=f'{name} grid depth', **fields)
    start = 0
    for k, (step, steps) in enumerate(groupby(np.diff(grid)), 1):
        size = len(list(steps))
        segment = {'spacing': step, 'top': grid[start], 'bottom': grid[start + size]}
        for name, value in segment.items():
            numbers.add(f'depth_grid.segment{k}.{name}', value, decimals=exact_decimals(value), unit='m',
                        rule=f'{name} of segment {k} (consecutive steps of equal spacing)', **fields)
        numbers.add(f'depth_grid.segment{k}.layers', size + (start == 0), decimals=0, unit='count',
                    rule=f'grid depths below the top of segment {k}; segment 1 also holds the top', **fields)
        start += size


def add_raw_records(context, lakes):
    """Raw temperature records of the waterbodies in the analysis years: all, analysis months, December-March."""
    settings = runtime_settings(context)
    first, last = pd.to_datetime(settings['analysis_range'])
    raw = read_csv(context.file('lake_temperature_observations'), usecols=['site_id', 'date'])
    month = raw.date[raw.site_id.isin(lakes.site_id) & raw.date.between(first, last)].dt.month
    fields = dict(sample='raw records of the study waterbodies in the analysis years', stat_unit='record',
                  n={'records': len(month), 'waterbodies': len(lakes)},
                  inputs=['lake_temperature_observations', 'site_roles', 'protocol'])
    context.numbers.add('raw.records', len(month), decimals=0, unit='count', rule='rows', **fields)
    for months in (settings['months'], WINTER_MONTHS):
        count = int(month.isin(months).sum())
        name = f'{calendar.month_abbr[months[0]]}_{calendar.month_abbr[months[-1]]}'.lower()
        context.numbers.add(f'raw.records.{name}', count, decimals=0, unit='count',
                            rule=f'rows in months {list(months)}', **fields)
        context.numbers.add_percent(f'raw.records.{name}.share', count, len(month), 0,
                                    rule=f'rows in months {list(months)} / rows', **fields)


def run(context):
    """Add Table S1 and the population, subset, state, depth-grid and raw-record numbers."""
    lakes = waterbodies(context)
    if lakes.groupby('Hylak_id')[['state', *ATTRIBUTES]].nunique().gt(1).any().any():
        raise ValueError('Waterbodies of one lake object differ in state or HydroLAKES attributes')
    masks = subset_masks(lakes)
    add_subsets(context, lakes, masks)
    add_states(context.numbers, lakes, masks)
    add_lake_objects(context.numbers, lakes)
    add_depth_grid(context.numbers, context.file('depth_grid'))
    add_raw_records(context, lakes)
