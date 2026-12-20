"""table_search_space.csv: Table S11, the hyperparameter search of the four encoders (Section 2.4.3).

(a) the trials, the lake objects of the tuning subset and the epoch limits, which the four searches share;
(b) the search space of each hyperparameter and the value selected for each encoder.
"""

import json
import math

import pandas as pd

from analysis.common import LABELS, exact_decimals, write_table
from lake_model.config import ENCODER_TYPES

SHARED = ('tuning_objects', 'search_space', 'target_trials', 'epoch_limits')  # settings the four searches share
DIGITS = 3  # significant digits of a selected value from a log-scale range
DECIMALS = 2  # decimals of a selected value from a linear range without a step


def study_settings(path):
    """Settings that the search of one encoder stored in its Optuna journal (study.log)."""
    for line in path.read_text().splitlines():
        settings = json.loads(line).get('user_attr', {}).get('settings')
        if settings is not None:
            return settings
    raise ValueError(f'{path} holds no settings of the search')


def space_text(choices):
    """Printed search space: the listed choices, or the range with its step or scale."""
    if isinstance(choices, list):
        return ', '.join(f'{choice:g}' for choice in choices)
    text = f"{choices['low']:g} to {choices['high']:g}"
    if 'step' in choices:
        return f"{text} in steps of {choices['step']:g}"
    return f'{text}, log scale' if choices.get('log') else text


def value_decimals(value, choices):
    """Decimals of a selected value: exact for a listed choice, those of the step for a stepped range, DIGITS
    significant digits for a log-scale range, else DECIMALS."""
    if isinstance(choices, list):
        return exact_decimals(value)
    if 'step' in choices:
        return exact_decimals(choices['step'])
    if choices.get('log'):
        return max(0, DIGITS - 1 - math.floor(math.log10(abs(value))))
    return DECIMALS


def run(context):
    """Write table_search_space.csv (Table S11) and add its numbers."""
    add = context.numbers.add
    studies = [f'study_{encoder}' for encoder in ENCODER_TYPES]
    settings = [study_settings(context.file(key)) for key in studies]
    shared = settings[0]
    if any(other[key] != shared[key] for other in settings for key in SHARED):
        raise ValueError(f'The searches of the encoders differ in one of {SHARED}')
    best = {encoder: json.loads(context.file(f'best_params_{encoder}').read_text()) for encoder in ENCODER_TYPES}
    fields = dict(sample='hyperparameter search', n={'encoders': len(ENCODER_TYPES)}, inputs=studies)

    pretraining, finetuning = shared['epoch_limits']
    rows = (  # row label, id part, value, statistical unit, rule
        ('Trials of each encoder', 'trials', shared['target_trials'], 'trial',
         'target_trials of the settings: completed trials with a finite objective of each search'),
        *((f'Lake objects of the tuning subset, {label}', f'tuning_objects.{part}',
           len(shared['tuning_objects'][part]), 'lake object', f'lake objects in tuning_objects.{part} of the settings')
          for part, label in (('train', 'training'), ('val', 'validation'))),
        ('Epoch limit, pretraining', 'epoch_limit.pretraining', pretraining, 'epoch',
         'epoch_limits of the settings: largest number of pretraining epochs of a trial'),
        ('Epoch limit, fine-tuning', 'epoch_limit.finetuning', finetuning, 'epoch',
         'epoch_limits of the settings: largest number of fine-tuning epochs of a trial'),
    )
    table = [{'panel': 'a', 'Row': label,
              'Value': add(f'search.{key}', value, decimals=0, unit='count', stat_unit=stat_unit, rule=rule, **fields)}
             for label, key, value, stat_unit, rule in rows]

    for name, choices in shared['search_space'].items():
        row = {'panel': 'b', 'Row': name,
               'Search space': add(f'search.space.{name}', space_text(choices), decimals=None, unit='dimensionless',
                                   stat_unit='hyperparameter', rule=f'search_space.{name} of the settings', **fields)}
        for encoder in ENCODER_TYPES:
            value = best[encoder]['best_params'][name]
            row[LABELS[encoder]] = add(
                f'search.{encoder}.{name}', value, decimals=value_decimals(value, choices), unit='dimensionless',
                sample='hyperparameter search', stat_unit='hyperparameter', n={'trials': best[encoder]['n_trials']},
                rule=f'best_params.{name}: value in the completed trial with the lowest objective, the first if tied',
                inputs=[f'best_params_{encoder}'])
        table.append(row)
    columns = ['panel', 'Row', 'Value', 'Search space', *(LABELS[encoder] for encoder in ENCODER_TYPES)]
    write_table(context.out, 'search_space', pd.DataFrame(table, columns=columns).fillna(''))
