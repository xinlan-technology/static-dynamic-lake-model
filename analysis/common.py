"""Helpers shared by the analysis scripts.

Each script defines run(context). context.run, context.base, context.observations and context.out are the
run folder, the raw data folder, the observation file and the output folder; context.hydrolakes is the
HydroLAKES file.
context.file(key) returns an input named in PATHS. Numbers go to context.numbers.add(...), tables to
write_table(context.out, name, frame).
"""

import json
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from lake_model.config import ENCODER_TYPES
from lake_model.evaluation.metrics import BOOTSTRAP_CONFIDENCE_LEVEL
from lake_model.experiment.candidates import ENSEMBLE_CANDIDATES
from lake_model.sensitivity import EMBEDDING_FITS, FOLDER, GROUPINGS

SAMPLING_RATES = ('000', '001', '005', '010', '025', '050')

# Inputs by key (the file stem unless noted): run files relative to the run folder, then the other files.
RUN_FILES = {Path(path).stem: path for path in (
    'protocol.json',
    'selection/site_roles.csv',
    'selection/selection_scores.csv',
    'selection/fold_weights.csv',
    'selection/weight_support.csv',
    'selection/selection_predictions.csv',
    *(f'selection/weights_{name}.csv' for name in ENSEMBLE_CANDIDATES),
    *(f'sampling/predictions_{role}_{rate}.csv' for role in 'ST' for rate in SAMPLING_RATES),
    'performance_tables/test_predictions.csv',
    'performance_tables/validation_predictions.csv',
    'performance_tables/glm_matched_predictions.csv',
    'performance_tables/prediction_intervals.csv',
    'performance_tables/prediction_interval_calibration.csv',
    'performance_tables/interval_case_selection.csv',
    'shap_analysis/ensemble_grouped_shap.csv',
    'shap_analysis/correlation_met.csv',
    'shap_analysis/correlation_static.csv',
    'shap_analysis/correlation_features.csv',
    'simulation/site_metadata.csv',
    'simulation/depth_grid.npy',
    'simulation/daily_mean.csv',
    'simulation/monthly_spatial.csv',
    'simulation/simulation_results.csv',
    'figures/04_temperature_products/representative_profile_selection.csv',
    *(f'{FOLDER}/predictions_{role}_{name}.csv' for role in 'ST' for name in EMBEDDING_FITS),
    *(f'{FOLDER}/shap/ensemble_grouped_shap_{name}.csv' for name in GROUPINGS),
    f'{FOLDER}/shap/groupings.json',
)}
# The search files of the four encoders share their names, so their keys name the encoder.
SEARCH_FILES = {f'{name}_{encoder}': f'search/{encoder}/{name}{suffix}'
                for encoder in ENCODER_TYPES for name, suffix in (('best_params', '.json'), ('study', '.log'))}
BASE_FILES = {'lake_metadata': 'lake_metadata.csv',
              'lake_temperature_observations': 'lake_temperature_observations.csv'}
# The files of --observations and --hydrolakes; the key hydrolakes is not a file stem.
GIVEN_FILES = {'observations_filtered': 'observations_filtered.csv', 'hydrolakes': 'lakes_matched_hydrolakes.csv'}
PATHS = {**RUN_FILES, **SEARCH_FILES, **BASE_FILES, **GIVEN_FILES}
USED_INPUTS = ('observations_filtered', 'site_roles', 'protocol')  # inputs of used_profiles
ON_GRID = 1e-6  # m: largest distance of an observation depth from the grid depth it stands for

# Printed names of the encoders and ensemble candidates.
LABELS = {'lstm': 'LSTM', 'transformer': 'Transformer', 'cnn_lstm': 'CNN-LSTM',
          'attention_lstm': 'Attention-LSTM', 'uniform': 'Uniform', 'global': 'Global',
          'depth_band': 'Depth-band', 'depthwise': 'Depth-wise', 'shrunk_depthwise': 'Shrunk depth-wise',
          'inverse_mse': 'Inverse-MSE'}
ATTRIBUTES = ('Depth_avg', 'Lake_area', 'Vol_total', 'Pour_lat', 'Pour_long', 'Elevation', 'Res_time')
TERTILE_LABELS = ('lower', 'middle', 'upper')
UNDEFINED = 'NA'  # text of an undefined number
# Depth bands: id part and printed label; each band includes its lower edge.
DEPTH_BANDS = {'depth_0_5': '0–<5 m', 'depth_5_10': '5–<10 m', 'depth_10_20': '10–<20 m', 'depth_20_plus': '≥20 m'}
# error_summary key, unit, statistical unit and rule of each error statistic.
ERRORS = {
    'lake_objects': ('n_lakes', 'count', 'lake object', 'distinct Hylak_id'),
    'observations': ('n_observations', 'count', 'observation', 'rows'),
    'lake_rmse': ('lake_weighted_rmse', 'degC', 'lake object', 'sqrt(mean over lake objects of the lake MSE)'),
    'pooled_rmse': ('rmse', 'degC', 'observation', 'sqrt(mean over observations of the squared error)'),
    'bias': ('bias', 'degC', 'observation', 'mean over observations of predicted minus observed'),
}
# Metric names of bootstrap_metrics_by_lake by error statistic.
BOOTSTRAP_METRICS = {'lake_rmse': 'lake_weighted_rmse', 'pooled_rmse': 'observation_weighted_rmse', 'bias': 'bias'}


def read_csv(path, **kwargs):
    """Read a CSV with exact floats, site_id as text and date as datetime64[ns]."""
    frame = pd.read_csv(path, float_precision='round_trip',
                        dtype={'site_id': str, **kwargs.pop('dtype', {})}, **kwargs)
    if 'date' in frame:
        frame['date'] = pd.to_datetime(frame['date'], format='ISO8601').astype('datetime64[ns]')
    return frame


def runtime_settings(context):
    """runtime_settings of protocol.json."""
    return json.loads(context.file('protocol').read_text())['runtime_settings']


def used_profiles(context):
    """Observation rows of the run's waterbodies in its analysis period and months, with finite
    temperature and depth, joined to site_roles.csv. They must lie on the depth grid and give the profiles and
    observations of protocol.json."""
    protocol = json.loads(context.file('protocol').read_text())
    settings = protocol['runtime_settings']
    start, end = pd.to_datetime(settings['analysis_range'])
    rows = read_csv(context.file('observations_filtered'))
    roles = read_csv(context.file('site_roles'))
    keep = (rows.site_id.isin(roles.site_id) & rows.date.between(start, end)
            & rows.date.dt.month.isin(settings['months'])
            & np.isfinite(rows.temp) & np.isfinite(rows.depth))
    rows = rows[keep].merge(roles, on='site_id', validate='many_to_one')
    grid = np.asarray(protocol['depth_grid'], dtype=np.float64)
    off_grid = int((np.abs(rows.depth.to_numpy(np.float64)[:, None] - grid).min(axis=1) > ON_GRID).sum())
    profiles = len(rows[['site_id', 'date']].drop_duplicates())
    if off_grid or (profiles, len(rows)) != (protocol['n_profiles'], protocol['n_observations']):
        raise ValueError(f'The observation file gives {profiles} profiles and {len(rows)} observations, {off_grid} '
                         f'of them off the depth grid; protocol.json has {protocol["n_profiles"]} profiles and '
                         f'{protocol["n_observations"]} observations. Use the observation file of the run; if it '
                         'is, some observations are not in the samples of the run (for example, dates without the '
                         '30-day weather window).')
    return rows


def waterbodies(context):
    """One row per waterbody: site_roles.csv, the attributes of site_metadata.csv and the state."""
    roles = read_csv(context.file('site_roles'))
    attributes = read_csv(context.file('site_metadata'), usecols=['site_id', 'Hylak_id', *ATTRIBUTES])
    names = read_csv(context.file('lake_metadata'), usecols=['site_id', 'state'])
    table = roles.merge(attributes, on=['site_id', 'Hylak_id'], validate='one_to_one')
    if not len(table) == len(roles) == len(attributes):
        raise ValueError('site_roles.csv and site_metadata.csv differ in waterbodies or lake objects')
    table = table.merge(names, on='site_id', how='left', validate='one_to_one')
    if table.state.isna().any():
        raise ValueError('lake_metadata.csv has no state for some waterbodies')
    return table


def selected_candidate(context):
    """Name of the candidate marked selected in selection_scores.csv."""
    scores = read_csv(context.file('selection_scores'))
    if scores.selected.sum() != 1:
        raise ValueError('selection_scores.csv must mark exactly one selected candidate')
    return scores.candidate[scores.selected].item()


def tertile_groups(values, reference_values):
    """Thirds by the 1/3 and 2/3 quantiles t1, t2 of the reference values: <= t1, (t1, t2], > t2.

    Returns each value's label from TERTILE_LABELS (NaN where a value is not finite), t1 and t2.
    """
    reference_values = np.asarray(reference_values, dtype=np.float64)
    reference_values = reference_values[np.isfinite(reference_values)]
    if len(reference_values) < 3:
        raise ValueError("At least three finite reference lakes are required")
    lower, upper = np.quantile(reference_values, (1 / 3, 2 / 3))
    if not lower < upper:
        raise ValueError("Metadata thirds require two distinct thresholds")

    numeric_values = pd.to_numeric(values, errors='coerce')
    groups = pd.Series(np.nan, index=values.index, dtype='object')
    finite = np.isfinite(numeric_values)
    groups.loc[finite] = np.select(
        (
            numeric_values.loc[finite] <= lower,
            numeric_values.loc[finite] <= upper,
        ),
        TERTILE_LABELS[:2],
        default=TERTILE_LABELS[2],
    )
    return groups, float(lower), float(upper)


def same_rows(frames, columns):
    """True if all frames hold the same values in columns, row by row."""
    first, *others = (frame[columns].reset_index(drop=True) for frame in frames)
    return all(first.equals(other) for other in others)


def slug(name):
    """Id part of a group name."""
    return re.sub(r'\W+', '_', name).strip('_')


def depth_bands(depth):
    """Id part of the depth band of each depth in meters: [0, 5), [5, 10), [10, 20), >= 20."""
    return pd.cut(depth, (0, 5, 10, 20, np.inf), right=False, labels=list(DEPTH_BANDS))


def depth_id(depth):
    """Id part of a depth in meters: 2.5 -> 2p5m."""
    return f'{depth:g}m'.replace('.', 'p')


def window_id(low, high):
    """Id part of a depth window in meters: (0, 2.5) -> depth_0_2p5m."""
    return f'depth_{low:g}_{high:g}m'.replace('.', 'p')


def exact_decimals(value):
    """Decimals needed to print a float exactly."""
    return max(0, -Decimal(repr(float(value))).normalize().as_tuple().exponent)


def number_text(value, decimals, sign=False):
    """Text of a number rounded half-up: a float from its shortest repr, a Decimal as it is; zero has no minus
    sign, and sign=True prefixes '+' to positive values. A float that is not finite gives UNDEFINED."""
    if not isinstance(value, Decimal):
        if not np.isfinite(value):
            return UNDEFINED
        value = Decimal(repr(float(value)))
    rounded = value.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
    text = format(rounded if rounded else abs(rounded), 'f')
    return '+' + text if sign and rounded > 0 else text


class Numbers:
    """The numbers written to paper_numbers.json; export sets script before each script runs."""

    def __init__(self):
        self.entries = {}
        self.script = None

    def add(self, id, value, *, decimals, unit, sample, stat_unit, n, rule, inputs, text=None):
        """Record one number and return its text; by default a string is its own text, a number is printed
        with the given decimals and a list has none. A float that is not finite gets the value null."""
        if id in self.entries:
            raise ValueError(f'Duplicate number id: {id}')
        value = value.item() if isinstance(value, np.generic) else value
        if text is None and not isinstance(value, list):
            text = value if isinstance(value, str) else number_text(value, decimals)
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        self.entries[id] = dict(
            id=id, value=value, decimals=decimals, text=text, unit=unit, sample=sample, stat_unit=stat_unit,
            n={k: int(v) for k, v in n.items()}, rule=rule, inputs=[PATHS[key] for key in inputs],
            script=self.script)
        return text

    def add_percent(self, id, count, total, decimals, **fields):
        """Record 100 * count / total, printed from the integers; return its text. Total 0 gives an undefined number."""
        if not total:
            return self.add(id, np.nan, decimals=decimals, unit='percent', **fields)
        text = number_text(Decimal(int(count)) * 100 / Decimal(int(total)), decimals)
        return self.add(id, 100 * count / total, decimals=decimals, text=text, unit='percent', **fields)

    def to_json(self, path):
        """Write the entries sorted by id."""
        entries = [self.entries[key] for key in sorted(self.entries)]
        Path(path).write_text(json.dumps(entries, indent=1, allow_nan=False) + '\n', encoding='utf-8')


def add_errors(numbers, prefix, summary, stats, decimals, sample, inputs):
    """Add the ERRORS statistics stats of one error_summary result as prefix.<stat>, counts as integers and
    temperatures with decimals; return their texts by statistic."""
    n = {'lake_objects': summary['n_lakes'], 'observations': summary['n_observations']}
    texts = {}
    for stat in stats:
        key, unit, stat_unit, rule = ERRORS[stat]
        texts[stat] = numbers.add(f'{prefix}.{stat}', summary[key], decimals=0 if unit == 'count' else decimals,
                                  unit=unit, sample=sample, stat_unit=stat_unit, n=n, rule=rule, inputs=inputs)
    return texts


def add_intervals(numbers, prefix, frame, subject, sample, n, inputs, stats=tuple(BOOTSTRAP_METRICS)):
    """Add the estimate and the interval bounds of the ERRORS statistics stats as prefix.<stat>,
    prefix.<stat>_ci_lower and prefix.<stat>_ci_upper; return the cells 'estimate [lower, upper]' by statistic.

    frame: the rows of one model, or of one paired difference, of bootstrap_metrics_by_lake; subject: what the
    statistics are computed of, as the rules name it.
    """
    quantiles = {'ci_lower': (1 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2, 'ci_upper': (1 + BOOTSTRAP_CONFIDENCE_LEVEL) / 2}
    cells = {}
    for stat in stats:
        _, unit, stat_unit, formula = ERRORS[stat]
        row = frame[frame.metric.eq(BOOTSTRAP_METRICS[stat])].squeeze()
        rule = f'{formula} of {subject}'
        texts = []
        for bound, suffix in (('estimate', ''), ('ci_lower', '_ci_lower'), ('ci_upper', '_ci_upper')):
            text = rule if bound == 'estimate' else (
                f'{quantiles[bound]:g} quantile over the lake-object bootstrap replicates of: {rule}')
            texts.append(numbers.add(f'{prefix}.{stat}{suffix}', row[bound], decimals=3, unit=unit, sample=sample,
                                     stat_unit=stat_unit, n=n, rule=text, inputs=inputs))
        cells[stat] = '{} [{}, {}]'.format(*texts)
    return cells


@dataclass
class Context:
    """What run(context) receives."""
    run: Path
    base: Path
    observations: Path
    out: Path
    numbers: Numbers = field(default_factory=Numbers)
    hydrolakes: Path = None

    def file(self, key):
        """Path of an input named in PATHS; a missing file is an error."""
        if key in GIVEN_FILES:
            path = Path(self.observations if key == 'observations_filtered' else self.hydrolakes)
        else:
            folder = self.base if key in BASE_FILES else self.run
            path = Path(folder) / PATHS[key]
        if not path.is_file():
            raise FileNotFoundError(f'Missing input file: {path}')
        return path


def write_table(out, name, frame):
    """Write out/table_<name>.csv; every header and cell is a printed string."""
    if not all(isinstance(cell, str) for cell in [*frame.columns, *frame.to_numpy().ravel()]):
        raise TypeError(f'table_{name}: headers and cells must be strings')
    frame.to_csv(Path(out) / f'table_{name}.csv', index=False, mode='x', lineterminator='\n')
