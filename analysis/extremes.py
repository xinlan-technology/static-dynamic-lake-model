"""Section 3.1.1: errors of the selected ensemble on T.

Errors by lake object and by observation, errors larger than 5 °C and GLM on the same observations; the ten
profiles with the highest RMSE (table_highest_rmse_profiles.csv), the largest single error, the observed 0 m
temperatures of 1-10 June, and errors by depth in the lower surface-area and upper latitude tertiles.
"""

import numpy as np
import pandas as pd

from analysis.common import (USED_INPUTS, number_text, read_csv, tertile_groups, used_profiles,
                             waterbodies, window_id, write_table)
from lake_model.evaluation.metrics import error_summary

PREDICTION = 'pred_ensemble'
LARGE_ERROR = 5.0           # degC, absolute error
MID_DEPTHS = (3.0, 10.0)    # m, lower bound included
DEEP = 5.0                  # m, shallowest depth counted as deep
TOP = 10                    # highest-RMSE lake objects and profiles
GRADIENT = 5.0              # degC/m, smallest steepest observed gradient of a shallow sharp thermocline
GRADIENT_DEPTH = 5.0        # m, deepest mid-depth of that gradient
EARLY_JUNE = (6, 10)        # month and last day of the 0 m window
TERTILES = {'area': 'Lake_area', 'volume': 'Vol_total', 'latitude': 'Pour_lat'}

PRED = ['test_predictions']
ATTR = ['test_predictions', 'site_roles', 'site_metadata']
GLM = ['test_predictions', 'glm_matched_predictions']


def test_rows(context):
    """Finite T rows with error, GLM temperature, state and the tertile of area, volume and latitude among all
    waterbodies."""
    sites = waterbodies(context)
    for name, column in TERTILES.items():
        sites[name] = tertile_groups(sites[column], sites[column])[0]
    rows = read_csv(context.file('test_predictions'))
    glm = read_csv(context.file('glm_matched_predictions'), usecols=['site_id', 'date', 'depth_idx', 'glm_temp'])
    rows = (rows.merge(glm, on=['site_id', 'date', 'depth_idx'], how='left', validate='one_to_one')
            .merge(sites[['site_id', 'Hylak_id', 'state', *TERTILES]], on=['site_id', 'Hylak_id'], how='left',
                   validate='many_to_one'))
    groups = rows[list(TERTILES)]
    if groups.isna().any(axis=None) or (groups.groupby(rows.Hylak_id).nunique() > 1).any(axis=None):
        raise ValueError('Every T lake object needs one tertile of each attribute')
    rows = rows[np.isfinite(rows.true_temp) & np.isfinite(rows[PREDICTION])].reset_index(drop=True)
    rows['error'] = rows[PREDICTION] - rows.true_temp
    return rows


def summaries(rows, keys, column=PREDICTION):
    """error_summary of each group of rows."""
    return pd.DataFrame.from_dict({key: error_summary(group, column) for key, group in rows.groupby(keys)},
                                  orient='index')


def gradients(profile):
    """Depths of a profile with rows sorted by depth, and the temperature decrease per meter between adjacent depths."""
    depth = profile.depth_value.to_numpy()
    return depth, -np.diff(profile.true_temp.to_numpy()) / np.diff(depth)


def highest_rmse_profiles(rows):
    """The TOP profiles (waterbody and date) with the highest RMSE, their GLM bias and steepest observed gradient."""
    profiles = summaries(rows, ['site_id', 'date']).rename_axis(['site_id', 'date']).reset_index()
    top = profiles.sort_values(['rmse', 'site_id', 'date'], ascending=[False, True, True]).head(TOP)
    records = []
    for site, date, rmse, bias, n in top[['site_id', 'date', 'rmse', 'bias', 'n_observations']].itertuples(index=False):
        profile = rows[(rows.site_id == site) & (rows.date == date)].sort_values('depth_value')
        depth, gradient = gradients(profile)
        i = int(np.argmax(gradient)) if len(gradient) else None
        records.append(dict(
            site_id=site, date=date, Hylak_id=profile.Hylak_id.iloc[0], n_observations=n, rmse=rmse, bias=bias,
            glm_bias=error_summary(profile, 'glm_temp')['bias'],
            gradient=np.nan if i is None else gradient[i],
            mid_depth=np.nan if i is None else (depth[i] + depth[i + 1]) / 2,
            min_observed=profile.true_temp.min(), lower_area=profile.area.iloc[0] == 'lower'))
    top = pd.DataFrame(records)
    top.insert(0, 'rank', range(1, len(top) + 1))
    top['thermocline'] = (top.gradient >= GRADIENT) & (top.mid_depth <= GRADIENT_DEPTH)
    return top


def profile_table(top):
    """table_highest_rmse_profiles: the profiles as printed strings."""
    def cell(value):
        return number_text(value, 2)

    yes_no = {True: 'yes', False: 'no'}
    return pd.DataFrame({
        'Rank': top['rank'].astype(str),
        'Waterbody': top.site_id,
        'Lake object': top.Hylak_id.astype(str),
        'Date': top.date.dt.strftime('%Y-%m-%d'),
        'Observations': top.n_observations.astype(str),
        'RMSE (°C)': top.rmse.map(cell),
        'Bias (°C)': top.bias.map(cell),
        'GLM bias (°C)': top.glm_bias.map(cell),
        'Steepest observed gradient (°C/m)': top.gradient.map(cell),
        'Mid-depth of the steepest gradient (m)': top.mid_depth.map(cell),
        'Minimum observed temperature (°C)': top.min_observed.map(cell),
        'Lower surface-area tertile': top.lower_area.map(yes_no),
        'Shallow sharp thermocline': top.thermocline.map(yes_no),
    })


def run(context):
    """Add the tables and numbers of this script."""
    rows = test_rows(context)

    def add(id, value, decimals, unit, sample, stat_unit, n, rule, inputs, text=None):
        context.numbers.add(id, value, decimals=decimals, unit=unit, sample=sample, stat_unit=stat_unit, n=n,
                            rule=rule, inputs=inputs, text=text)

    def count(id, value, sample, stat_unit, rule, inputs):
        add(id, int(value), 0, 'count', sample, stat_unit, {}, rule, inputs)

    def share(id, k, total, decimals, sample, stat_unit, rule, inputs):
        context.numbers.add_percent(id, k, total, decimals, sample=sample, stat_unit=stat_unit,
                                    n={'count': int(k), 'total': int(total)}, rule=rule, inputs=inputs)

    def name(id, value, unit, sample, stat_unit, rule, inputs):
        add(id, str(value), None, unit, sample, stat_unit, {}, rule, inputs)

    def metric(id, part, column, sample, stat_unit, rule, inputs, sign=False):
        summary = error_summary(part, PREDICTION)
        add(id, summary[column], 2, 'degC', sample, stat_unit,
            {'observations': summary['n_observations'], 'lake_objects': summary['n_lakes']}, rule, inputs,
            text=number_text(summary[column], 2, sign=sign))

    # Lake objects
    lakes = summaries(rows, 'Hylak_id')
    mse = lakes.rmse ** 2
    n_t = {'observations': len(rows), 'lake_objects': len(lakes)}
    count('T.error_distribution.observations', len(rows), 'T', 'observation', 'rows', PRED)
    count('T.error_distribution.lake_objects', len(lakes), 'T', 'lake object', 'distinct Hylak_id', PRED)
    add('T.error_distribution.median_lake_object_rmse', lakes.rmse.median(), 2, 'degC', 'T', 'lake object', n_t,
        'median over lake objects of the lake-object RMSE', PRED)
    count('T.error_distribution.lake_objects_below_lake_weighted_rmse',
          (lakes.rmse < error_summary(rows, PREDICTION)['lake_weighted_rmse']).sum(), 'T', 'lake object',
          'lake objects with RMSE < lake-weighted RMSE', PRED)
    add(f'T.error_distribution.top{TOP}_lake_object_mse_share', 100 * mse.nlargest(TOP).sum() / mse.sum(), 0,
        'percent', 'T', 'lake object', n_t,
        f'100 * sum of the {TOP} largest lake-object MSE / sum of all lake-object MSE', PRED)

    # Errors larger than LARGE_ERROR
    large = rows[rows.error.abs() > LARGE_ERROR]
    mid = large.depth_value.ge(MID_DEPTHS[0]) & large.depth_value.lt(MID_DEPTHS[1])
    small = large.area == 'lower'
    large_rule = f'|prediction - observation| > {LARGE_ERROR:g} degC'
    mid_id, mid_rule = window_id(*MID_DEPTHS), '{:g} <= depth < {:g} m'.format(*MID_DEPTHS)
    count('T.large_errors.count', len(large), 'T', 'observation', large_rule, PRED)
    share('T.large_errors.share', len(large), len(rows), 1, 'T', 'observation', f'100 * rows with {large_rule} / rows',
          PRED)
    sample = f'T, {large_rule}'
    for key, mask, rule, inputs in (
            ('overestimates', large.error > 0, 'prediction > observation', PRED),
            (mid_id, mid, mid_rule, PRED),
            ('lower_area', small, 'lower surface-area tertile', ATTR),
            (f'lower_area_{mid_id}', small & mid, f'lower surface-area tertile and {mid_rule}', ATTR)):
        count(f'T.large_errors.{key}', mask.sum(), sample, 'observation', rule, inputs)
        share(f'T.large_errors.{key}_share', mask.sum(), len(large), 0, sample, 'observation',
              f'100 * rows with {rule} / rows', inputs)

    # GLM on the same observations
    glm = rows[np.isfinite(rows.glm_temp)]
    better = summaries(glm, 'Hylak_id').rmse < summaries(glm, 'Hylak_id', 'glm_temp').rmse
    over = glm[glm.error > LARGE_ERROR]
    over_glm = over.glm_temp - over.true_temp
    sample = 'T, finite GLM'
    count('T.ensemble_vs_glm.observations', len(glm), sample, 'observation',
          'rows with finite observation, prediction and GLM', GLM)
    count('T.ensemble_vs_glm.lake_objects', len(better), sample, 'lake object', 'distinct Hylak_id', GLM)
    count('T.ensemble_vs_glm.ensemble_lower_rmse_lake_objects', better.sum(), sample, 'lake object',
          'lake objects with ensemble RMSE < GLM RMSE', GLM)
    over_rule = f'prediction - observation > {LARGE_ERROR:g} degC'
    count('T.ensemble_vs_glm.large_overestimates', len(over), sample, 'observation', over_rule, GLM)
    sample = f'T, finite GLM, {over_rule}'
    for key, mask, rule in (('glm_over', over_glm > 0, 'GLM > observation'),
                            ('glm_larger', over_glm > over.error, 'GLM - observation > prediction - observation')):
        count(f'T.ensemble_vs_glm.large_overestimates_{key}', mask.sum(), sample, 'observation', rule, GLM)
        share(f'T.ensemble_vs_glm.large_overestimates_{key}_share', mask.sum(), len(over), 0, sample, 'observation',
              f'100 * rows with {rule} / rows', GLM)

    # Profiles with the highest RMSE
    top = highest_rmse_profiles(rows)
    write_table(context.out, 'highest_rmse_profiles', profile_table(top))
    sharp = top[top.thermocline]
    sample = f'T, {TOP} highest-RMSE profiles'
    rule = f'steepest observed gradient >= {GRADIENT:g} degC/m with mid-depth <= {GRADIENT_DEPTH:g} m'
    count('T.highest_rmse_profiles.thermocline_profiles', len(sharp), sample, 'profile', rule, PRED)
    count('T.highest_rmse_profiles.thermocline_lake_objects', sharp.Hylak_id.nunique(), sample, 'lake object', rule,
          PRED)
    count('T.highest_rmse_profiles.thermocline_lower_area_profiles', sharp.lower_area.sum(), sample, 'profile',
          rule + ', lower surface-area tertile', ATTR)
    count('T.highest_rmse_profiles.thermocline_lower_area_lake_objects', sharp.Hylak_id[sharp.lower_area].nunique(),
          sample, 'lake object', rule + ', lower surface-area tertile', ATTR)
    add('T.highest_rmse_profiles.thermocline_hylak_ids', sorted(int(i) for i in sharp.Hylak_id.unique()), None,
        'Hylak_id', sample, 'lake object', {}, rule, PRED)

    # Highest-RMSE profile with a shallow sharp thermocline: values at the shallowest depth of the adjacent gradients
    # >= GRADIENT around its steepest gradient, and at its largest overestimate
    if len(sharp):
        example = sharp.iloc[0]
        profile = rows[(rows.site_id == example['site_id']) & (rows.date == example['date'])].sort_values('depth_value')
        gradient = gradients(profile)[1]
        i = int(np.argmax(gradient))
        while i > 0 and gradient[i - 1] >= GRADIENT:
            i -= 1
        sample = 'T, highest-RMSE profile with a shallow sharp thermocline'
        rule = f'first profile of the {TOP} highest-RMSE profiles with {rule}'
        name('T.example_profile.site_id', example['site_id'], 'site_id', sample, 'waterbody', rule, PRED)
        name('T.example_profile.date', example['date'].strftime('%Y-%m-%d'), 'date', sample, 'profile', rule, PRED)
        add('T.example_profile.rank', int(example['rank']), 0, 'rank', sample, 'profile', {},
            'RMSE rank among the T profiles', PRED)
        steep = f'top of the gradients >= {GRADIENT:g} degC/m around the steepest one'
        for key, row, places, where in (
                ('upper', profile.iloc[i], (1, 1, 1), steep),
                ('lower', profile.loc[profile.error.idxmax()], (2, 1, 1), 'largest overestimate')):
            add(f'T.example_profile.{key}_depth', row['depth_value'], 1, 'm', sample, 'observation', {}, where, PRED)
            for column, label, decimals in zip(('true_temp', PREDICTION, 'glm_temp'), ('observed', 'ensemble', 'glm'),
                                               places):
                add(f'T.example_profile.{key}_{label}', row[column], decimals, 'degC', sample, 'observation', {},
                    f'{column} at the {where}', GLM if label == 'glm' else PRED)

    # Largest single error and its profile
    worst = rows.loc[rows.error.abs().idxmax()]
    profile = glm[(glm.site_id == worst['site_id']) & (glm.date == worst['date'])]
    sample = 'T, largest absolute error'
    add('T.largest_error.value', abs(worst['error']), 1, 'degC', sample, 'observation',
        {'observations': len(rows)}, 'largest |prediction - observation|', PRED)
    add('T.largest_error.depth', worst['depth_value'], 1, 'm', sample, 'observation', {}, 'depth of that row', PRED)
    name('T.largest_error.site_id', worst['site_id'], 'site_id', sample, 'waterbody', 'waterbody of that row', PRED)
    name('T.largest_error.date', worst['date'].strftime('%Y-%m-%d'), 'date', sample, 'profile', 'date of that row',
         PRED)
    name('T.largest_error.state', worst['state'], 'state', sample, 'waterbody', 'state of that waterbody',
         [*PRED, 'site_roles', 'lake_metadata'])
    for label, column in (('ensemble', PREDICTION), ('glm', 'glm_temp')):
        add(f'T.largest_error.profile_bias_{label}', error_summary(profile, column)['bias'], 1, 'degC',
            'T, finite GLM, profile of the largest error', 'observation', {'observations': len(profile)},
            f'mean of {column} - observation over the profile', GLM)

    # Observed 0 m temperatures on days 1 to 10 of June in the used profiles
    used = used_profiles(context)
    surface = used[(used.depth == 0) & (used.date.dt.month == EARLY_JUNE[0]) & (used.date.dt.day <= EARLY_JUNE[1])]
    coldest = surface.loc[surface.temp.idxmin()]
    sample = 'used profiles, 0 m, 1-10 June'
    n_surface = {'observations': len(surface), 'waterbodies': surface.site_id.nunique()}
    count('used.early_june_surface.count', len(surface), sample, 'observation', 'rows', USED_INPUTS)
    add('used.early_june_surface.min', coldest['temp'], 2, 'degC', sample, 'observation', n_surface, 'minimum',
        USED_INPUTS)
    add('used.early_june_surface.median', surface.temp.median(), 1, 'degC', sample, 'observation', n_surface, 'median',
        USED_INPUTS)
    name('used.early_june_surface.min_site_id', coldest['site_id'], 'site_id', sample, 'waterbody',
         'waterbody of the minimum', USED_INPUTS)
    name('used.early_june_surface.min_date', coldest['date'].strftime('%Y-%m-%d'), 'date', sample, 'profile',
         'date of the minimum', USED_INPUTS)

    # Lower surface-area and volume tertiles; errors by depth
    lower = rows.groupby('Hylak_id')[list(TERTILES)].first() == 'lower'
    for key, mask, rule in (('area', lower.area, 'lower surface-area tertile'),
                            ('volume', lower.volume, 'lower volume tertile'),
                            ('area_and_volume', lower.area & lower.volume, 'both lower tertiles')):
        count(f'T.lower_tertiles.{key}_lake_objects', mask.sum(), 'T', 'lake object', 'lake objects in the ' + rule,
              ATTR)
    mid = rows[rows.depth_value.ge(MID_DEPTHS[0]) & rows.depth_value.lt(MID_DEPTHS[1])]
    for key, part in (('lower_area', mid[mid.area == 'lower']), ('other_area', mid[mid.area != 'lower'])):
        metric(f'T.{mid_id}.bias_{key}', part, 'bias', f'T, {mid_rule}', 'observation',
               'mean over observations of predicted minus observed', ATTR, sign=True)
    north = rows.latitude == 'upper'
    deep = rows.depth_value >= DEEP
    for key, group in (('upper_latitude', north), ('other_latitude', ~north)):
        for depths, part in ((f'below_{DEEP:g}m', group & ~deep), (f'from_{DEEP:g}m', group & deep)):
            metric(f'T.{key}.lake_rmse_{depths}', rows[part], 'lake_weighted_rmse', 'T', 'lake object',
                   'sqrt(mean over lake objects of the lake MSE)', ATTR)
        share(f'T.{key}.share_from_{DEEP:g}m', (group & deep).sum(), group.sum(), 0, 'T', 'observation',
              f'100 * rows at depth >= {DEEP:g} m / rows', ATTR)
