"""Table S4 and Table S5 (panels a-d), and their numbers in Sections 3.1.2, 3.2 and 4.

Table S4: lake-weighted and pooled RMSE of the four encoders at each GLM sampling rate on S and T.
Table S5: (a) the selected ensemble on T without (0%) and with GLM pretraining, overall and by depth band;
(b) GLM, the encoders and the ensemble on the T rows with a finite GLM temperature; (c) the same rows split
by observed temperature, 3-5 degC against the rest; (d) used observations between 3 and 5 degC by month
and depth band.
"""

import calendar

import numpy as np
import pandas as pd

from analysis.common import (DEPTH_BANDS, LABELS, SAMPLING_RATES, USED_INPUTS, add_errors, depth_bands, read_csv,
                             runtime_settings, selected_candidate, used_profiles, write_table)
from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import error_summary

ALL_DEPTHS = ('all_depths', 'All depths')
NEAR_FOUR = (3.0, 5.0)  # observed temperature band (degC), both ends included
KEYS = ['site_id', 'date', 'depth_idx']
HEADERS = {'lake_rmse': 'Lake-weighted RMSE', 'pooled_rmse': 'Pooled RMSE', 'bias': 'Mean bias'}
COUNTS = ('lake_objects', 'observations')


def run(context):
    """Write table_S4.csv and table_S5.csv and add their numbers."""
    primary = f"{round(100 * runtime_settings(context)['glm_sampling_rate']):03d}"
    write_table(context.out, 'S4', sampling_rates(context, primary))
    panels = [pretraining(context, primary), glm_comparison(context), near_four(context)]
    write_table(context.out, 'S5', pd.concat(panels, ignore_index=True).fillna(''))


def same_rows(frames, columns):
    """True if all frames hold the same values in columns, row by row."""
    first, *others = (frame[columns].reset_index(drop=True) for frame in frames)
    return all(first.equals(other) for other in others)


def sampling_rates(context, primary):
    """Table S4; the encoder reductions on T at the primary rate; the rates at which every encoder is lower
    than at 0% on both S and T."""
    numbers, table, lake_rmse, sizes = context.numbers, [], {}, {}
    for role in 'ST':
        inputs = [f'predictions_{role}_{rate}' for rate in SAMPLING_RATES]
        frames = {rate: read_csv(context.file(key)) for rate, key in zip(SAMPLING_RATES, inputs)}
        if not same_rows(frames.values(), [*KEYS, 'Hylak_id', 'true_temp']):
            raise ValueError(f'The {role} predictions of the GLM sampling rates differ in rows')
        texts, counts = {}, set()
        for rate, frame in frames.items():
            for encoder in ENCODER_TYPES:
                summary = error_summary(frame, f'pred_{encoder}')
                counts.add((summary['n_lakes'], summary['n_observations']))
                lake_rmse[role, encoder, rate] = summary['lake_weighted_rmse']
                texts[encoder, rate] = add_errors(
                    numbers, f'{role}.glm_rate_{rate}.{encoder}', summary, ('lake_rmse', 'pooled_rmse'), 3,
                    f'{role}, GLM sampling rate {int(rate)}%', [f'predictions_{role}_{rate}'])
        if len(counts) != 1:
            raise ValueError(f'The {role} encoder predictions differ in finite rows')
        add_errors(numbers, f'{role}.glm_rate', summary, COUNTS, 0, role, inputs)
        sizes[role] = {'lake_objects': summary['n_lakes'], 'observations': summary['n_observations']}
        for metric, group in (('lake_rmse', 'lake-weighted RMSE'), ('pooled_rmse', 'pooled RMSE')):
            for encoder in ENCODER_TYPES:
                table.append([f'{role}, {group}', LABELS[encoder],
                              *(texts[encoder, rate][metric] for rate in SAMPLING_RATES)])

    inputs = [f'predictions_{role}_{rate}' for role in 'ST' for rate in SAMPLING_RATES]
    lower = [int(rate) for rate in SAMPLING_RATES[1:]
             if all(lake_rmse[role, encoder, rate] < lake_rmse[role, encoder, '000']
                    for role in 'ST' for encoder in ENCODER_TYPES)]
    numbers.add('glm_rate.all_encoders_lower_on_S_and_T', lower, decimals=None, unit='percent',
                sample='S and T', stat_unit='lake object', n={'encoders': len(ENCODER_TYPES)},
                rule='GLM sampling rates at which every encoder has a lower lake-weighted RMSE than at 0% '
                     'on both S and T', inputs=inputs)
    reductions = [lake_rmse['T', encoder, '000'] - lake_rmse['T', encoder, primary] for encoder in ENCODER_TYPES]
    for stat, value in (('min', min(reductions)), ('max', max(reductions))):
        numbers.add(f'T.glm_rate_{primary}.encoder_lake_rmse_reduction.{stat}', value, decimals=2, unit='degC',
                    sample='T', stat_unit='lake object',
                    n={**sizes['T'], 'encoders': len(ENCODER_TYPES)},
                    rule=f'{stat} over the encoders of the lake-weighted RMSE at 0% minus that at {int(primary)}%',
                    inputs=['predictions_T_000', f'predictions_T_{primary}', 'protocol'])
    return pd.DataFrame(table, columns=['Set and metric', 'Encoder', *(f'{int(rate)}%' for rate in SAMPLING_RATES)])


def pretraining(context, primary):
    """Table S5(a): pred_ensemble on T at 0% (sampling predictions) and at the primary rate (test predictions)."""
    numbers = context.numbers
    arms = {'000': 'predictions_T_000', primary: 'test_predictions'}
    frames = {rate: read_csv(context.file(key)) for rate, key in arms.items()}
    if not same_rows(frames.values(), [*KEYS, 'Hylak_id', 'depth_value', 'true_temp']):
        raise ValueError('The T predictions without and with GLM pretraining differ in rows')
    summaries = {}
    for rate, frame in frames.items():
        bands = depth_bands(frame.depth_value)
        parts = {ALL_DEPTHS: frame, **{band: frame[bands == band[0]] for band in DEPTH_BANDS.items()}}
        summaries.update({(rate, band): error_summary(part, 'pred_ensemble') for band, part in parts.items()})

    inputs = list(arms.values())
    table = []
    for band in (ALL_DEPTHS, *DEPTH_BANDS.items()):
        key, label = band
        if len({(summaries[rate, band]['n_lakes'], summaries[rate, band]['n_observations']) for rate in arms}) != 1:
            raise ValueError('The ensemble predictions without and with GLM pretraining differ in finite rows')
        summary = summaries[primary, band]
        add_errors(numbers, f'T.glm_rate.ensemble.{key}', summary, COUNTS, 0, f'T, {label}', inputs)
        row = {'panel': 'a', 'Row': label, 'Lake objects': f"{summary['n_lakes']:,}",
               'Obs.': f"{summary['n_observations']:,}"}
        texts = {rate: add_errors(numbers, f'T.glm_rate_{rate}.ensemble.{key}', summaries[rate, band], HEADERS, 3,
                                  f'T, GLM sampling rate {int(rate)}%, {label}', [arms[rate]]) for rate in arms}
        row.update({f'{HEADERS[metric]} / {int(rate)}%': texts[rate][metric] for metric in HEADERS for rate in arms})
        table.append(row)

    without, with_glm = (summaries[rate, ALL_DEPTHS] for rate in arms)
    numbers.add('T.glm_rate.ensemble.all_depths.bias_difference', with_glm['bias'] - without['bias'], decimals=3,
                unit='degC', sample='T', stat_unit='observation',
                n={'lake_objects': with_glm['n_lakes'], 'observations': with_glm['n_observations']},
                rule=f'mean bias at {int(primary)}% minus mean bias at 0%', inputs=inputs)
    numbers.add('T.glm_rate.ensemble.bands_without_lake_rmse_reduction',
                [band[1] for band in DEPTH_BANDS.items() if summaries[primary, band]['lake_weighted_rmse']
                 >= summaries['000', band]['lake_weighted_rmse']], decimals=None, unit='depth band', sample='T',
                stat_unit='lake object', n={'depth_bands': len(DEPTH_BANDS)}, inputs=inputs,
                rule=f'depth bands whose lake-weighted RMSE at {int(primary)}% is not below that at 0%')
    return pd.DataFrame(table)


def glm_comparison(context):
    """Table S5(b, c): GLM, the encoders and pred_ensemble on the T rows where the observation, GLM and every
    prediction are finite; (c) splits the rows by observed temperature."""
    numbers, inputs = context.numbers, ['glm_matched_predictions']
    predictors = {'glm': ('GLM', 'glm_temp'), **{name: (LABELS[name], f'pred_{name}') for name in ENCODER_TYPES},
                  'ensemble': (f'{LABELS[selected_candidate(context)]} ensemble', 'pred_ensemble')}
    rows = read_csv(context.file('glm_matched_predictions'))
    rows = rows[np.isfinite(rows[['true_temp', *(column for _, column in predictors.values())]]).all(axis=1)]

    sample = 'T, finite GLM'
    add_errors(numbers, 'T.glm_comparison', error_summary(rows, 'glm_temp'), COUNTS, 0, sample, inputs)
    table = []
    for name, (label, column) in predictors.items():
        texts = add_errors(numbers, f'T.glm_comparison.{name}', error_summary(rows, column), HEADERS, 3, sample,
                           inputs)
        table.append({'panel': 'b', 'Row': label, **{HEADERS[metric]: texts[metric] for metric in HEADERS}})

    lower, upper = NEAR_FOUR
    near = rows.true_temp.between(lower, upper)
    groups = {'near_four': (f'{lower:g}–{upper:g} °C', f'{sample}, {lower:g} <= observed <= {upper:g} degC',
                            rows[near]),
              'other': ('Other', f'{sample}, observed outside {lower:g}-{upper:g} degC', rows[~near])}
    for group, (_, group_sample, part) in groups.items():
        add_errors(numbers, f'T.glm_comparison.{group}', error_summary(part, 'glm_temp'), COUNTS, 0, group_sample,
                   inputs)
    for name in ('glm', 'ensemble'):
        label, column = predictors[name]
        texts = {group: add_errors(numbers, f'T.glm_comparison.{group}.{name}', error_summary(part, column),
                                   HEADERS, 3, group_sample, inputs)
                 for group, (_, group_sample, part) in groups.items()}
        table.append({'panel': 'c', 'Row': label, **{f'{HEADERS[metric]} / {header}': texts[group][metric]
                                                     for metric in HEADERS for group, (header, *_) in groups.items()}})
    return pd.DataFrame(table)


def near_four(context):
    """Table S5(d): used observations with an observed temperature in NEAR_FOUR, by month and depth band of
    the observed depth, and their percentage of all used observations of the cell."""
    numbers = context.numbers
    observations = used_profiles(context)
    lower, upper = NEAR_FOUR
    data = pd.DataFrame({'month': observations.date.dt.month, 'band': depth_bands(observations.depth),
                         'near': observations.temp.between(lower, upper)})
    if data.band.isna().any():
        raise ValueError('Observed depths must be non-negative')
    table = []
    for month, part in [*data.groupby('month'), (None, data)]:
        name = calendar.month_name[month] if month else 'All months'
        row = {'panel': 'd', 'Row': name}
        cells = [*(((band, DEPTH_BANDS[band]), cell) for band, cell in part.groupby('band', observed=False)),
                 (ALL_DEPTHS, part)]
        for (key, label), cell in cells:
            count, total = int(cell.near.sum()), len(cell)
            prefix = f"used.near_four.{name.lower().replace(' ', '_')}.{key}"
            sample = f'used observations, {name}, {label}'
            fields = dict(sample=sample, stat_unit='observation', inputs=USED_INPUTS,
                          n={'near_four': count, 'observations': total})
            numbers.add(f'{prefix}.count', count, decimals=0, unit='count', **fields,
                        rule=f'rows with {lower:g} <= observed temperature <= {upper:g} degC')
            percent = numbers.add_percent(f'{prefix}.percent', count, total, 1, **fields,
                                          rule='100 * count / rows of the cell')
            row.update({f'{label} / n': f'{count:,}', f'{label} / %': percent})
        table.append(row)
    return pd.DataFrame(table)
