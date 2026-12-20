"""Grouped SHAP values of the final models under three groupings (module 7; outputs in sensitivity/shap/).

    python -m lake_model.sensitivity.groupings

physics: the 8 groups of PHYSICS_GROUPS, computed again and checked against the values of the run folder.
merged: PHYSICS_GROUPS merged wherever an input of one group has |r| >= MERGE_THRESHOLD with an input of another.
source: one group per input type (meteorological forcing, lake attributes, satellite embedding).
Models, samples, settings and seeds are those of lake_model.interpretability.analysis, and each permutation draws
the same background sample under every grouping.
"""

from collections import OrderedDict

import numpy as np
import pandas as pd
import torch

from lake_model.checkpoints import load_selected_ensemble
from lake_model.config import Config, ENCODER_TYPES
from lake_model.data.datasets import load_observation_splits
from lake_model.data.preprocessing import MET_FEATURES
from lake_model.experiment.workflow import step
from lake_model.interpretability.analysis import GroupedSHAPAnalyzer, build_flat_group_indices
from lake_model.interpretability.features import EMBED_FEATURES, PHYSICS_GROUPS, STATIC_FEATURES
from lake_model.interpretability.plotting import SHAPVisualizer
from lake_model.io_utils import print_banner, write_csv_atomic, write_json_atomic
from lake_model.sensitivity import FOLDER, GROUPINGS, MERGE_THRESHOLD

# One group per input type
SOURCE_GROUPS = OrderedDict([
    ('Meteorological Forcing', {'met_var': list(range(len(MET_FEATURES)))}),
    ('Lake Attributes',        {'static_idx': list(range(len(STATIC_FEATURES)))}),
    ('Satellite Embedding',    {'embed_idx': list(range(len(EMBED_FEATURES)))}),
])
# Index key of a group -> the input names it indexes
INPUT_NAMES = {'static_idx': STATIC_FEATURES, 'met_var': MET_FEATURES, 'embed_idx': EMBED_FEATURES}
FLAT_INPUTS = 287  # 13 static | 30 days x 7 met | 64 embedding
TOLERANCE = 1e-3  # degC, largest accepted difference between values that should be equal


def members(feature_groups):
    """Return the input names of each group: static, then meteorological, then embedding."""
    return {name: [names[i] for key, names in INPUT_NAMES.items() for i in spec.get(key, [])]
            for name, spec in feature_groups.items()}


def merge_groups(correlation):
    """Merge the groups of PHYSICS_GROUPS linked, directly or in a chain, by input pairs with |r| >= MERGE_THRESHOLD.

    correlation: correlation_features.csv of the run folder. Returns the merged groups in the order of PHYSICS_GROUPS,
    each named by its parts joined with ' + ', and the linking input pairs.
    """
    inputs = members(PHYSICS_GROUPS)
    names = list(inputs)
    parts = [[name] for name in names]
    links = []
    for position, first in enumerate(names):
        for second in names[position + 1:]:
            block = correlation.loc[inputs[first], inputs[second]]
            linked = np.argwhere(block.abs().to_numpy() >= MERGE_THRESHOLD)
            links += [dict(first=block.index[row], second=block.columns[column], r=float(block.iat[row, column]),
                           groups=[first, second]) for row, column in linked]
            if len(linked):
                kept, moved = (next(part for part in parts if name in part) for name in (first, second))
                if kept is not moved:
                    kept.extend(moved)
                    parts = [part for part in parts if part is not moved]
    merged = OrderedDict()
    for part in sorted((sorted(part, key=names.index) for part in parts), key=lambda part: names.index(part[0])):
        spec = merged.setdefault(' + '.join(part), {})
        for name in part:
            for key, indices in PHYSICS_GROUPS[name].items():
                spec.setdefault(key, []).extend(indices)
    return merged, links


def load_values(folder):
    """Return a folder's SHAP values [encoders, samples, groups, 11 depths] and the sample arrays of its last npz
    file; SHAPVisualizer.load_data checks that the files of a folder hold the same samples."""
    values = []
    for encoder in ENCODER_TYPES:
        with np.load(folder / f'shap_grouped_samples_{encoder}.npz', allow_pickle=False) as saved:
            values.append(saved['values'])
            samples = [saved[key] for key in ('test_indices', 'test_mask', 'site_ids')]
    return np.stack(values), samples


def check_values(root, run, names):
    """Stop if a grouping's samples differ from the run folder or values that must agree differ by more than TOLERANCE.

    Compared per encoder: physics with the run folder, and every other grouping's sum over the groups with physics.
    The largest differences are written to shap/checks.csv.
    """
    reference, reference_samples = load_values(run / 'shap_analysis')
    values = {}
    for name in names:
        values[name], samples = load_values(root / 'shap' / name)
        if not all(np.array_equal(new, old) for new, old in zip(samples, reference_samples)):
            raise ValueError(f'The samples of the {name} grouping differ from those of {run / "shap_analysis"}')
    differences = {'physics_minus_run': values['physics'] - reference}
    for name in names:
        if name != 'physics':
            differences[f'{name}_sum_minus_physics_sum'] = values[name].sum(axis=2) - values['physics'].sum(axis=2)
    checks = pd.DataFrame([
        dict(check=check, encoder=encoder, max_abs_difference=float(np.abs(difference[position]).max()))
        for check, difference in differences.items() for position, encoder in enumerate(ENCODER_TYPES)])
    write_csv_atomic(checks, root / 'shap/checks.csv')
    print(checks.to_string(index=False), flush=True)
    if (checks.max_abs_difference > TOLERANCE).any():
        raise ValueError(f'SHAP values that should be equal differ by more than {TOLERANCE:g} degC; '
                         f'see {root / "shap/checks.csv"}')


def main(config, root):
    """Write groupings.json, the grouped SHAP values of each grouping and the checks; root: the sensitivity folder."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}\n')
    run = config.fixed.output_path
    merged, links = merge_groups(pd.read_csv(run / 'shap_analysis/correlation_features.csv', index_col=0))
    defined = {'physics': PHYSICS_GROUPS, 'merged': merged, 'source': SOURCE_GROUPS}
    groupings = OrderedDict((name, defined[name]) for name in GROUPINGS)
    for name, feature_groups in groupings.items():
        flat = sorted(index for indices in build_flat_group_indices(feature_groups).values() for index in indices)
        if flat != list(range(FLAT_INPUTS)):
            raise ValueError(f'The {name} grouping does not hold every input exactly once')
    write_json_atomic(
        dict(merge_threshold=MERGE_THRESHOLD, links=links,
             groupings={name: members(feature_groups) for name, feature_groups in groupings.items()}),
        root / 'shap/groupings.json', indent=2)

    _, splits = load_observation_splits(config)
    _, ensemble = load_selected_ensemble(config)
    for name, feature_groups in groupings.items():
        print_banner(f'Grouped SHAP Analysis: {name}, {len(feature_groups)} groups')
        folder = root / 'shap' / name
        GroupedSHAPAnalyzer(config, device, splits, feature_groups).run_analysis(folder)
        visualizer = SHAPVisualizer(folder, ensemble['learned_weights'], folder, list(feature_groups))
        visualizer.load_data()
        write_csv_atomic(visualizer.compute_ensemble_grouped_shap(),
                         root / f'shap/ensemble_grouped_shap_{name}.csv', index=True)
    check_values(root, run, list(groupings))


if __name__ == '__main__':
    config = Config()
    with step(config):
        main(config, config.fixed.output_path / FOLDER)
