"""Section 3.1.1: errors of the selected ensemble on T by lake object and the errors larger than 5 degC, and the
ensemble against GLM on the T observations with a GLM temperature."""

import numpy as np
import pandas as pd

from analysis.common import read_csv, tertile_groups, waterbodies, window_id
from lake_model.evaluation.metrics import error_summary

PREDICTION = 'pred_ensemble'
LARGE_ERROR = 5.0           # degC, absolute error
MID_DEPTHS = (3.0, 10.0)    # m, lower bound included
TOP = 10                    # highest-RMSE lake objects

PRED = ['test_predictions']
ATTR = ['test_predictions', 'site_roles', 'site_metadata']
GLM = ['test_predictions', 'glm_matched_predictions']


def test_rows(context):
    """Finite T rows with the error, the GLM temperature and the surface-area tertile among all waterbodies."""
    sites = waterbodies(context)
    sites['area'] = tertile_groups(sites.Lake_area, sites.Lake_area)[0]
    rows = read_csv(context.file('test_predictions'))
    glm = read_csv(context.file('glm_matched_predictions'), usecols=['site_id', 'date', 'depth_idx', 'glm_temp'])
    rows = (rows.merge(glm, on=['site_id', 'date', 'depth_idx'], how='left', validate='one_to_one')
            .merge(sites[['site_id', 'Hylak_id', 'area']], on=['site_id', 'Hylak_id'], how='left',
                   validate='many_to_one'))
    if rows.area.isna().any() or rows.groupby('Hylak_id').area.nunique().gt(1).any():
        raise ValueError('Every T lake object needs one surface-area tertile')
    rows = rows[np.isfinite(rows.true_temp) & np.isfinite(rows[PREDICTION])].reset_index(drop=True)
    rows['error'] = rows[PREDICTION] - rows.true_temp
    return rows


def lake_summaries(rows):
    """error_summary of the ensemble for each lake object of rows."""
    return pd.DataFrame.from_dict({key: error_summary(group, PREDICTION) for key, group in rows.groupby('Hylak_id')},
                                  orient='index')


def run(context):
    """Add the numbers of this script."""
    rows = test_rows(context)

    def add(id, value, decimals, unit, sample, stat_unit, n, rule, inputs):
        context.numbers.add(id, value, decimals=decimals, unit=unit, sample=sample, stat_unit=stat_unit, n=n,
                            rule=rule, inputs=inputs)

    def count(id, value, sample, stat_unit, rule, inputs):
        add(id, int(value), 0, 'count', sample, stat_unit, {}, rule, inputs)

    def share(id, k, total, decimals, sample, stat_unit, rule, inputs):
        context.numbers.add_percent(id, k, total, decimals, sample=sample, stat_unit=stat_unit,
                                    n={'count': int(k), 'total': int(total)}, rule=rule, inputs=inputs)

    # Lake objects
    lakes = lake_summaries(rows)
    mse = lakes.rmse ** 2
    n_t = {'observations': len(rows), 'lake_objects': len(lakes)}
    count('T.error_distribution.observations', len(rows), 'T', 'observation', 'rows', PRED)
    count('T.error_distribution.lake_objects', len(lakes), 'T', 'lake object', 'distinct Hylak_id', PRED)
    add('T.error_distribution.median_lake_object_rmse', lakes.rmse.median(), 2, 'degC', 'T', 'lake object', n_t,
        'median over lake objects of the lake-object RMSE', PRED)
    add(f'T.error_distribution.top{TOP}_lake_object_mse_share', 100 * mse.nlargest(TOP).sum() / mse.sum(), 0,
        'percent', 'T', 'lake object', n_t,
        f'100 * sum of the {TOP} largest lake-object MSE / sum of all lake-object MSE', PRED)

    # Errors larger than LARGE_ERROR
    large = rows[rows.error.abs() > LARGE_ERROR]
    mid = large.depth_value.ge(MID_DEPTHS[0]) & large.depth_value.lt(MID_DEPTHS[1])
    large_rule = f'|prediction - observation| > {LARGE_ERROR:g} degC'
    mid_id, mid_rule = window_id(*MID_DEPTHS), '{:g} <= depth < {:g} m'.format(*MID_DEPTHS)
    count('T.large_errors.count', len(large), 'T', 'observation', large_rule, PRED)
    share('T.large_errors.share', len(large), len(rows), 1, 'T', 'observation', f'100 * rows with {large_rule} / rows',
          PRED)
    sample = f'T, {large_rule}'
    for key, mask, rule, inputs in (
            ('overestimates', large.error > 0, 'prediction > observation', PRED),
            (mid_id, mid, mid_rule, PRED),
            ('lower_area', large.area == 'lower', 'lower surface-area tertile', ATTR)):
        share(f'T.large_errors.{key}_share', mask.sum(), len(large), 0, sample, 'observation',
              f'100 * rows with {rule} / rows', inputs)

    # GLM on the same observations
    glm = rows[np.isfinite(rows.glm_temp)]
    over = glm[glm.error > LARGE_ERROR]
    over_glm = over.glm_temp - over.true_temp
    sample = 'T, finite GLM'
    count('T.ensemble_vs_glm.observations', len(glm), sample, 'observation',
          'rows with finite observation, prediction and GLM', GLM)
    count('T.ensemble_vs_glm.lake_objects', glm.Hylak_id.nunique(), sample, 'lake object', 'distinct Hylak_id', GLM)
    over_rule = f'prediction - observation > {LARGE_ERROR:g} degC'
    count('T.ensemble_vs_glm.large_overestimates', len(over), sample, 'observation', over_rule, GLM)
    share('T.ensemble_vs_glm.large_overestimates_glm_over_share', (over_glm > 0).sum(), len(over), 0,
          f'T, finite GLM, {over_rule}', 'observation', '100 * rows with GLM > observation / rows', GLM)
