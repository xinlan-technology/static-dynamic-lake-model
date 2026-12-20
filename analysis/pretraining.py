"""Tables S4 and S5 and their numbers in Sections 3.1.2, 3.2 and 4: GLM pretraining and the comparison with GLM.

table_S4.csv: Table S4, lake-weighted and pooled RMSE of the four encoders on S and T at each GLM sampling rate.
table_S5.csv, panel a: Table S5(a), the ensemble on T without (0%) and with GLM pretraining, overall and by depth band.
table_S5.csv, panel b: Table S5(b), GLM, the encoders and the ensemble on the T rows with a finite GLM temperature.
table_S5.csv, panel c: Table S5(c), GLM and the ensemble on the rows of (b), observed 3-5 degC against the others.
table_S5.csv, panel d: Table S5(d), used observations between 3 and 5 degC by month and depth band, and their share.
table_pretraining_effect.csv: Table S5(e), the ensemble on S and T at 0% and each other rate minus 0%, and on T the
primary rate minus 0% by depth band, with intervals.
Section 3.1.2 also quotes the share of the T observations held by the ceil(n/3) lake objects with the most
observations, and the pooled RMSE change on these and on the other lake objects.
"""

import calendar
import math

import numpy as np
import pandas as pd

from analysis.common import (DEPTH_BANDS, LABELS, SAMPLING_RATES, USED_INPUTS, add_errors, add_intervals,
                             depth_bands, read_csv, runtime_settings, same_rows, selected_candidate, used_profiles,
                             write_table)
from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import bootstrap_metrics_by_lake, error_summary

ALL_DEPTHS = ('all_depths', 'All depths')
NEAR_FOUR = (3.0, 5.0)  # observed temperature band (degC), both ends included
KEYS = ['site_id', 'date', 'depth_idx']
HEADERS = {'lake_rmse': 'Lake-weighted RMSE', 'pooled_rmse': 'Pooled RMSE', 'bias': 'Mean bias'}
COUNTS = ('lake_objects', 'observations')


def run(context):
    """Write table_S4.csv (Table S4), table_S5.csv (Table S5(a)-(d)) and table_pretraining_effect.csv
    (Table S5(e)) and add their numbers."""
    primary = f"{round(100 * runtime_settings(context)['glm_sampling_rate']):03d}"
    write_table(context.out, 'S4', sampling_rates(context, primary))
    panels = [pretraining(context, primary), glm_comparison(context), near_four(context)]
    write_table(context.out, 'S5', pd.concat(panels, ignore_index=True).fillna(''))
    write_table(context.out, 'pretraining_effect', pretraining_effect(context, primary))


def sampling_rates(context, primary):
    """Table S4; the encoder reductions on T at the primary rate; the rates at which every encoder has a lower
    lake-weighted RMSE than at 0% on both S and T."""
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
    """Table S5(a): pred_ensemble on T at 0% (sampling predictions) and at the primary rate (test predictions),
    overall and by depth band; the numbers of most_observed."""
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
    most_observed(numbers, frames, primary, inputs)
    return pd.DataFrame(table)


def most_observed(numbers, frames, primary, inputs):
    """The ceil(n/3) of the n T lake objects with the most observations and their share of the observations; the
    pooled RMSE of pred_ensemble at the primary rate minus that at 0% on them and on the other lake objects.

    frames: the T predictions at 0% and at the primary rate, with the same rows.
    """
    lakes = frames['000'].Hylak_id
    counts = lakes.value_counts()
    k = math.ceil(len(counts) / 3)
    if counts.iloc[k - 1] == counts.iloc[k]:
        raise ValueError('The lake objects with the most observations are ambiguous: tied observation counts')
    most = lakes.isin(counts.index[:k]).to_numpy()
    count, total = int(most.sum()), len(most)
    numbers.add_percent('T.most_observed.observation_share', count, total, 0, sample='T', stat_unit='observation',
                        n={'lake_objects': len(counts), 'most_observed': count, 'observations': total},
                        rule='100 * observations of the ceil(n / 3) of the n lake objects with the most observations '
                             '/ observations', inputs=inputs)
    groups = {'most_observed': (f'T, the {k} lake objects with the most observations', most),
              'less_observed': (f'T, the other {len(counts) - k} lake objects', ~most)}
    for group, (sample, rows) in groups.items():
        summaries = {rate: error_summary(frame[rows], 'pred_ensemble') for rate, frame in frames.items()}
        add_errors(numbers, f'T.{group}', summaries[primary], ('lake_objects',), 0, sample, inputs)
        numbers.add(f'T.{group}.pooled_rmse_difference', summaries[primary]['rmse'] - summaries['000']['rmse'],
                    decimals=3, unit='degC', sample=sample, stat_unit='observation',
                    n={'lake_objects': summaries[primary]['n_lakes'],
                       'observations': summaries[primary]['n_observations']},
                    rule=f'pooled RMSE at {int(primary)}% minus pooled RMSE at 0%', inputs=inputs)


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


def pretraining_effect(context, primary):
    """Table S5(e): pred_ensemble on S and T at all depths at 0% and the paired difference of each other GLM
    sampling rate from 0%, and on T the primary rate minus 0% by depth band, with lake-object bootstrap intervals;
    also the mean bias on S at the primary rate. On T the primary rate is read from the test predictions, as in
    Table S5(a)."""
    numbers, table = context.numbers, []
    for role in 'ST':
        sources = {rate: f'predictions_{role}_{rate}' for rate in SAMPLING_RATES}
        if role == 'T':
            sources[primary] = 'test_predictions'
        frames = {rate: read_csv(context.file(key)) for rate, key in sources.items()}
        if not same_rows(frames.values(), [*KEYS, 'Hylak_id', 'depth_value', 'true_temp']):
            raise ValueError(f'The {role} predictions of the GLM sampling rates differ in rows')
        data = frames['000'][['Hylak_id', 'true_temp']].copy()
        for rate, frame in frames.items():
            data[f'pred_{rate}'] = frame.pred_ensemble.to_numpy()
        parts = [(ALL_DEPTHS, SAMPLING_RATES, data)]
        if role == 'T':
            bands = depth_bands(frames['000'].depth_value)
            parts += [(band, ('000', primary), data[bands == band[0]]) for band in DEPTH_BANDS.items()]
        for band, rates, part in parts:
            key, label = band
            intervals, pairs = bootstrap_metrics_by_lake(
                part[['Hylak_id', 'true_temp', *(f'pred_{rate}' for rate in rates)]],
                comparison_pairs=[(rate, '000') for rate in rates[1:]], with_bias=True)
            first = intervals.iloc[0]
            n = {'lake_objects': int(first.n_lakes), 'observations': int(first.n_observations),
                 'bootstrap_replicates': int(first.n_bootstrap)}
            add_errors(numbers, f'{role}.ensemble.glm_rate.{key}', first, COUNTS, 0, f'{role}, {label}',
                       [sources[rate] for rate in rates])
            cells = {}
            if band == ALL_DEPTHS:
                cells['0%'] = add_intervals(numbers, f'{role}.ensemble.glm_rate_000.{key}',
                                            intervals[intervals.model.eq('000')], 'pred_ensemble',
                                            f'{role}, GLM sampling rate 0%, {label}', n, [sources['000']])
            for rate in rates[1:]:
                cells[f'{int(rate)}% - 0%'] = add_intervals(
                    numbers, f'{role}.ensemble.glm_rate_{rate}_minus_000.{key}', pairs[pairs.model.eq(rate)],
                    f'pred_ensemble at the GLM sampling rate {int(rate)}% minus that of pred_ensemble at 0%',
                    f'{role}, {label}', n, [sources[rate], sources['000']])
            table += [{'Set': role, 'Depth band': label, 'Comparison': comparison,
                       'Lake objects': f"{n['lake_objects']:,}", 'Obs.': f"{n['observations']:,}",
                       **{HEADERS[stat]: texts[stat] for stat in HEADERS}} for comparison, texts in cells.items()]
            if role == 'S':
                # Section 3.1.2 quotes the mean bias on S at the primary rate; on T it is in Table S5(a).
                bias = intervals[intervals.model.eq(primary) & intervals.metric.eq('bias')].estimate.item()
                numbers.add(f'S.ensemble.glm_rate_{primary}.{key}.bias', bias, decimals=3, unit='degC',
                            sample=f'S, GLM sampling rate {int(primary)}%, {label}', stat_unit='observation', n=n,
                            rule='mean over observations of predicted minus observed of pred_ensemble',
                            inputs=[sources[primary]])
    return pd.DataFrame(table)
