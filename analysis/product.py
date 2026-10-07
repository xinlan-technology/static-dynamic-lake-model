"""Sections 2.7 and 3.3, Figures 6, 7 and 8: the temperature product.

Product size and input-range flag; weekly and monthly regional means (Figure 6); the four representative lakes
(Figure 7); July means per waterbody (Figure 8). Weeks are counted from 1 June and averaged over the years.
"""

import calendar
from functools import partial

import numpy as np

from analysis.common import depth_id, exact_decimals, read_csv, window_id
from lake_model.simulation.plotting import HEATMAP_DEPTHS, MIN_HEATMAP_SITES, SPATIAL_DEPTHS, season_week

FLAG = 'outside_training_ranges'
DEEP_WINDOW = (15, 40)      # m, inclusive: heatmap depths whose weekly means are summarized together
PROFILE_LINES = 5           # depths per representative lake, from the surface to the maximum observed depth
JULY = 7
SURFACE_MINUS_AIR = 'surface water minus air temperature; air is the daily mean over all waterbodies'
# Statistic of a weekly series: unit, decimals, rule.
WEEKLY = {
    'start': ('degC', 1, 'mean of week 1'),
    'end': ('degC', 1, 'mean of the last week'),
    'maximum': ('degC', 1, 'largest weekly mean'),
    'maximum_week': ('week', 0, 'week of the largest weekly mean, the first if tied'),
    'range': ('degC', 1, 'largest minus smallest weekly mean'),
    'declines_to_maximum': ('count', 0, 'weeks up to the maximum week with a lower mean than the week before'),
}


def run(context):
    """Add the numbers of this script."""
    grid = np.load(context.file('depth_grid'), allow_pickle=False)
    lakes = read_csv(context.file('representative_profile_selection'))
    lines = {lake.site_id: plotted_depths(grid, lake.max_depth) for lake in lakes.itertuples()}
    columns = sorted({column(depth) for depths in lines.values() for depth in depths})
    product = read_csv(context.file('simulation_results'), usecols=['site_id', 'date', FLAG, *columns],
                       dtype={FLAG: bool})
    daily, spatial = read_csv(context.file('daily_mean')), read_csv(context.file('monthly_spatial'))
    size(context.numbers, product)
    weekly(context.numbers, daily, spatial, grid)
    monthly(context.numbers, daily, grid)
    representative(context.numbers, product, lakes, lines)
    july(context.numbers, spatial, read_csv(context.file('site_metadata')), grid)


def nearest(grid, depth):
    """Grid depth nearest to depth, the shallower if tied."""
    return float(grid[np.argmin(np.abs(grid - depth))])


def plotted_depths(grid, max_depth):
    """Grid depths of the lines of a representative lake, from the surface to max_depth."""
    return list(dict.fromkeys(nearest(grid, depth) for depth in np.linspace(0, max_depth, PROFILE_LINES)))


def column(depth):
    return f'temp_{depth:.2f}m'


def add_weekly(add, prefix, series, rule):
    """Add the WEEKLY statistics of a series indexed by week."""
    peak = series.idxmax()
    values = dict(start=series.iloc[0], end=series.iloc[-1], maximum=series.max(), maximum_week=int(peak),
                  range=series.max() - series.min(), declines_to_maximum=int((series.loc[:peak].diff() < 0).sum()))
    for name, value in values.items():
        unit, decimals, statistic = WEEKLY[name]
        add(f'{prefix}.{name}', value, decimals=decimals, unit=unit, rule=f'{statistic}; {rule}')


def size(numbers, product):
    """Waterbodies, dates and waterbody-dates of the product, and the waterbody-dates with the input-range flag."""
    if product.duplicated(['site_id', 'date']).any():
        raise ValueError('simulation_results.csv repeats a waterbody-date')
    waterbodies, dates, rows = product.site_id.nunique(), product.date.nunique(), len(product)
    if rows != waterbodies * dates:
        raise ValueError('simulation_results.csv lacks some waterbody-dates')
    flagged = int(product[FLAG].sum())
    add = partial(numbers.add, decimals=0, unit='count', sample='product',
                  n={'waterbodies': waterbodies, 'dates': dates}, inputs=['simulation_results'])
    add('product.waterbodies', waterbodies, stat_unit='waterbody', rule='distinct site_id')
    add('product.dates', dates, stat_unit='date', rule='distinct date')
    add('product.waterbody_dates', rows, stat_unit='waterbody-date', rule='rows')
    add('product.flagged.waterbody_dates', flagged, stat_unit='waterbody-date', rule=f'rows with {FLAG} true')
    numbers.add_percent('product.flagged.share', flagged, rows, 1, sample='product', stat_unit='waterbody-date',
                        n={'flagged': flagged, 'rows': rows}, rule=f'100 * rows with {FLAG} true / rows',
                        inputs=['simulation_results'])


def weekly(numbers, daily, spatial, grid):
    """Figure 6: waterbodies per heatmap depth and the weekly means of the depths shown and of the air."""
    add = partial(numbers.add, sample='product', inputs=['monthly_spatial', 'depth_grid'])
    shown = []
    for depth in [nearest(grid, depth) for depth in HEATMAP_DEPTHS]:
        support = spatial.loc[spatial[column(depth)].notna(), 'site_id'].nunique()
        add(f'product.heatmap.depth_{depth_id(depth)}.waterbodies', support, decimals=0, unit='count',
            stat_unit='waterbody', n={'waterbodies': spatial.site_id.nunique()},
            rule='waterbodies with a prediction at the depth')
        if support >= MIN_HEATMAP_SITES:
            shown.append(depth)
    fields = dict(stat_unit='depth', n={'depths': len(HEATMAP_DEPTHS)})
    add('product.heatmap.depths', len(shown), decimals=0, unit='count',
        rule=f'heatmap depths with predictions for at least {MIN_HEATMAP_SITES} waterbodies', **fields)
    add('product.heatmap.deepest', shown[-1], decimals=exact_decimals(shown[-1]), unit='m',
        rule='deepest of these depths', **fields)

    means = daily.groupby(season_week(daily.date))[['AirTemp', *[column(depth) for depth in shown]]].mean()
    add = partial(numbers.add, sample='product', stat_unit='week', n={'weeks': len(means), 'days': len(daily)},
                  inputs=['daily_mean', 'monthly_spatial', 'depth_grid'])
    add('product.weekly.weeks', len(means), decimals=0, unit='count', rule='weeks')
    for depth in shown:
        add_weekly(add, f'product.weekly.depth_{depth_id(depth)}', means[column(depth)],
                   'daily mean over the waterbodies predicted at the depth')
    decreasing = means[[column(depth) for depth in shown]].diff(axis=1).iloc[:, 1:].lt(0).all(axis=1)
    add('product.weekly.decreasing_with_depth.weeks', decreasing.index[decreasing].tolist(), decimals=None,
        unit='week', rule='weeks whose means decrease strictly from each heatmap depth shown to the next deeper one')
    low, high = DEEP_WINDOW
    deep = means[[column(depth) for depth in shown if low <= depth <= high]]
    window = f'heatmap depths shown from {low} to {high} m'
    for name, value, rule in (('minimum', deep.min().min(), f'smallest weekly mean at the {window}'),
                              ('maximum', deep.max().max(), f'largest weekly mean at the {window}'),
                              ('range_maximum', (deep.max() - deep.min()).max(),
                               f'largest range of weekly means of one of the {window}')):
        add(f'product.weekly.{window_id(low, high)}.{name}', value, decimals=1, unit='degC', rule=rule)
    gap = means[column(grid[0])] - means.AirTemp
    add('product.weekly.surface_above_air.weeks', int(gap.gt(0).sum()), decimals=0, unit='count',
        rule=f'weeks with a positive weekly mean of {SURFACE_MINUS_AIR}')
    add('product.weekly.surface_minus_air.minimum', gap.min(), decimals=1, unit='degC',
        rule=f'smallest weekly mean of {SURFACE_MINUS_AIR}')


def monthly(numbers, daily, grid):
    """Section 3.3: monthly regional means of surface minus air temperature, and the depth interval with the
    steepest decrease of the monthly mean profile."""
    columns = [column(depth) for depth in grid]
    add = partial(numbers.add, sample='product', stat_unit='month', inputs=['daily_mean', 'depth_grid'])
    for month, row in daily.groupby(daily.date.dt.month)[['AirTemp', *columns]].mean().iterrows():
        prefix = f'product.monthly.{calendar.month_abbr[month].lower()}'
        n = {'days': int(daily.date.dt.month.eq(month).sum())}
        add(f'{prefix}.surface_minus_air', row[columns[0]] - row.AirTemp, decimals=1, unit='degC', n=n,
            rule=f'monthly mean of {SURFACE_MINUS_AIR}')
        gradient = -np.diff(row[columns].to_numpy(np.float64)) / np.diff(grid)
        k = int(np.nanargmax(gradient))
        for name, value in (('top', grid[k]), ('bottom', grid[k + 1])):
            add(f'{prefix}.steepest_decrease.{name}', float(value), decimals=exact_decimals(value), unit='m', n=n,
                rule=f'{name} of the grid interval with the largest decrease per meter of the monthly mean profile')
        add(f'{prefix}.steepest_decrease.gradient', gradient[k], decimals=2, unit='degC/m', n=n,
            rule='largest decrease per meter between adjacent grid depths of the monthly mean profile')


def representative(numbers, product, lakes, lines):
    """Figure 7: the representative lakes and the weekly and monthly means of their plotted depths."""
    for lake in lakes.itertuples():
        prefix = 'product.representative.' + lake.category.split(' (')[0].lower().replace('-', '_')
        add = partial(numbers.add, sample=f'representative lake of class {lake.category}', stat_unit='waterbody',
                      n={'waterbodies': 1}, inputs=['representative_profile_selection'])
        add(f'{prefix}.site_id', lake.site_id, decimals=None, unit='site_id',
            rule='waterbody nearest the median maximum observed depth of its class, ties by site_id')
        add(f'{prefix}.max_depth', lake.max_depth, decimals=exact_decimals(lake.max_depth), unit='m',
            rule='maximum observed depth')
        add(f'{prefix}.class_median_depth', lake.category_median_depth,
            decimals=exact_decimals(lake.category_median_depth), unit='m',
            n={'waterbodies': lake.n_category_sites}, rule='median maximum observed depth of the class')
        add(f'{prefix}.class_waterbodies', lake.n_category_sites, decimals=0, unit='count',
            n={'waterbodies': lake.n_category_sites}, rule='waterbodies in the class')

        rows = product[product.site_id.eq(lake.site_id)]
        depths = lines[lake.site_id]
        columns = [column(depth) for depth in depths]
        by_week = rows.groupby(season_week(rows.date))[columns].mean()
        by_month = rows.groupby(rows.date.dt.month)[columns].mean()
        add = partial(numbers.add, sample=f'product, waterbody {lake.site_id}', stat_unit='week',
                      n={'dates': len(rows)}, inputs=['simulation_results', 'representative_profile_selection'])
        for k, depth in enumerate(depths, 1):
            add(f'{prefix}.line{k}.depth', depth, decimals=exact_decimals(depth), unit='m',
                rule=f'grid depth nearest depth {k} of {PROFILE_LINES} evenly spaced from 0 to max_depth')
            add_weekly(add, f'{prefix}.line{k}', by_week[column(depth)], 'daily prediction at the depth')
        add(f'{prefix}.end_spread', by_week.iloc[-1].max() - by_week.iloc[-1].min(), decimals=1, unit='degC',
            rule='largest minus smallest mean of the last week over the plotted depths')
        for month, value in (by_month[columns[0]] - by_month[columns[-1]]).items():
            add(f'{prefix}.{calendar.month_abbr[month].lower()}.surface_minus_deepest', value, decimals=1,
                unit='degC', stat_unit='month', rule='monthly mean at the surface minus at the deepest plotted depth')


def july(numbers, spatial, metadata, grid):
    """Figure 8: the month with the largest surface minus deepest difference; waterbodies and spread of the July
    means at the map depths; median maximum observed depth."""
    columns = [column(depth) for depth in grid]
    profiles = spatial.groupby(['site_id', 'month'])[columns].mean()
    difference = (profiles[columns[0]] - profiles.ffill(axis=1).iloc[:, -1]).groupby('month').mean()
    add = partial(numbers.add, sample='product', stat_unit='waterbody', n={'waterbodies': spatial.site_id.nunique()},
                  inputs=['monthly_spatial', 'depth_grid'])
    rule = 'mean over waterbodies of the monthly mean surface minus deepest predicted temperature, averaged over years'
    for month, value in difference.items():
        add(f'product.monthly.{calendar.month_abbr[month].lower()}.surface_minus_deepest', value, decimals=1,
            unit='degC', rule=rule)
    add('product.monthly.surface_minus_deepest.largest_month', int(difference.idxmax()), decimals=0,
        unit='month', rule=f'month of the largest {rule}')

    means = profiles.xs(JULY, level='month')
    latitude = metadata.set_index('site_id').Pour_lat.reindex(means.index)
    for depth in [nearest(grid, depth) for depth in SPATIAL_DEPTHS]:
        values = means[column(depth)].dropna()
        prefix = f'product.july.depth_{depth_id(depth)}'
        add = partial(numbers.add, sample='product, July means over years per waterbody predicted at the depth',
                      stat_unit='waterbody', n={'waterbodies': len(values)},
                      inputs=['monthly_spatial', 'site_metadata', 'depth_grid'])
        add(f'{prefix}.waterbodies', len(values), decimals=0, unit='count', rule='waterbodies with a July mean')
        add(f'{prefix}.median', values.median(), decimals=1, unit='degC', rule='median of the July means')
        add(f'{prefix}.sd', values.std(), decimals=1, unit='degC', rule='standard deviation (ddof 1) of the July means')
        add(f'{prefix}.latitude_r', np.corrcoef(values, latitude[values.index])[0, 1], decimals=2,
            unit='dimensionless', rule='Pearson correlation of the July means with Pour_lat')
    numbers.add('product.max_depth.median', metadata.max_depth.median(), decimals=1, unit='m', sample='product',
                stat_unit='waterbody', n={'waterbodies': len(metadata)}, rule='median maximum observed depth',
                inputs=['site_metadata'])
