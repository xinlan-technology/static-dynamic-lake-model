"""Assign the lake roles and store them with the run settings before any model is fitted.

Roles: R model development, S ensemble selection, C interval calibration, T final evaluation.
"""

import json

import numpy as np
import pandas as pd

from lake_model.io_utils import write_csv_atomic, write_json_atomic


SETTINGS = {
    'n_folds': 5,
    'selection_fraction': 0.10, 'calibration_fraction': 0.10, 'test_fraction': 0.10,
    'tuning_fraction_of_R': 0.20, 'tuning_validation_fraction': 0.25,
    'early_stop_fraction': 0.10,
    'sampling_rates': [0.0, 0.01, 0.05, 0.10, 0.25, 0.50],
    'depth_band_edges_m': [0, 5, 10, 20],
    'minimum_weight_objects': 10, 'minimum_weight_rows': 30,
    'shrinkage_pseudo_objects': 20,
}


def protocol_path(config):
    return config.fixed.output_path / 'protocol.json'


def load_protocol(config):
    """Read the stored protocol; its settings must be those of the code and the configuration."""
    path = protocol_path(config)
    protocol = json.loads(path.read_text())
    if protocol['settings'] != SETTINGS or protocol['runtime_settings'] != runtime_settings(config):
        raise ValueError(f'Settings differ from those stored in {path}; '
                         'use the settings of that run or a new run folder')
    validate_roles(pd.DataFrame(protocol['lakes']))
    return protocol


def runtime_settings(config):
    """Return the configuration values stored in protocol.json, which load_protocol compares with the current ones.

    Other values, such as states, lookback_days and num_workers, are not compared.
    """
    return dict(seed=config.training.seed, glm_sampling_rate=config.training.glm_sampling_rate,
                search_trials=config.training.search_trials,
                pretrain_epochs=config.training.pretrain_epochs,
                finetune_epochs=config.training.finetune_epochs,
                months=list(config.fixed.analysis_months),
                data_range=list(config.fixed.data_range), analysis_range=list(config.fixed.analysis_range))


def observation_counts(samples):
    """Return the number of waterbody-date profiles and of observed temperatures in the observation samples."""
    return {'n_profiles': len(samples), 'n_observations': sum(int(s['temp_mask'].sum()) for s in samples)}


def validate_roles(lakes):
    """Check that the role table follows the design of make_roles; raise ValueError otherwise."""
    if not lakes.site_id.is_unique or lakes[['site_id', 'Hylak_id', 'role']].isna().any().any():
        raise ValueError('Lake identities must be complete and unique')
    if set(lakes.role) != {'R', 'S', 'C', 'T'}:
        raise ValueError('All four roles R, S, C, T must be present')
    if (lakes.groupby('Hylak_id')[['role', 'fold', 'tuning_role']].nunique() != 1).any().any():
        raise ValueError('A HydroLAKES object crosses roles, tuning roles or folds')
    r = lakes[lakes.role == 'R']
    tuning = r.tuning_role.ne('none')
    if set(r.loc[~tuning, 'fold']) != set(range(1, 6)) or (r.loc[tuning, 'fold'] != 0).any():
        raise ValueError('R needs five OOF folds and a disjoint tuning subset')
    if set(r.loc[tuning, 'tuning_role']) != {'train', 'val'}:
        raise ValueError('Hyperparameter tuning needs separate train/validation objects')
    if (lakes.loc[lakes.role != 'R', 'tuning_role'] != 'none').any():
        raise ValueError('S/C/T must never tune hyperparameters')


def stratified_order(objects, seed):
    """Return the object ids shuffled within each depth stratum, the strata interleaved in proportion to their size."""
    rng = np.random.default_rng(seed)
    ranked = []
    for _, group in objects.groupby('depth_stratum', sort=True):
        ids = rng.permutation(sorted(group.index.astype(int)))
        ranked.extend(((i + 0.5) / len(ids), int(site)) for i, site in enumerate(ids))
    return [site for _, site in sorted(ranked)]


def make_roles(lakes, seed):
    """Assign role, tuning role and fold to every lake object (Hylak_id), stratified by the largest max_depth of
    its waterbodies in lake_metadata.csv (<10, 10-<20, >=20 m)."""
    lakes = lakes.copy()
    objects = lakes.groupby('Hylak_id').agg(reported_max_depth=('max_depth', 'max'))
    objects['depth_stratum'] = pd.cut(objects.reported_max_depth, [-np.inf, 10, 20, np.inf],
                                      labels=['<10', '10-<20', '>=20'], right=False).astype(str)
    if len(objects) < 50:
        raise ValueError('At least 50 mapped lake objects are required for this design')
    order = stratified_order(objects, seed)
    n_each = [round(len(objects) * SETTINGS[f'{role}_fraction'])
              for role in ('selection', 'calibration', 'test')]
    positions = np.linspace(0, len(order)-1, sum(n_each), dtype=int)
    chosen = [order[i] for i in positions]
    rng = np.random.default_rng(seed+1)
    rng.shuffle(chosen)
    n_s, n_c, _ = n_each
    roles = {obj: ('S' if obj in chosen[:n_s] else 'C' if obj in chosen[n_s:n_s+n_c]
                   else 'T' if obj in chosen[n_s+n_c:] else 'R') for obj in objects.index}
    r_objects = objects.loc[[obj for obj in objects.index if roles[obj] == 'R']]
    r_order = stratified_order(r_objects, seed+2)
    n_tune = max(8, round(len(r_order)*SETTINGS['tuning_fraction_of_R']))
    tuning = [r_order[i] for i in np.linspace(0, len(r_order)-1, n_tune, dtype=int)]
    rng.shuffle(tuning)
    n_val = max(2, round(n_tune*SETTINGS['tuning_validation_fraction']))
    tuning_roles = {obj: ('val' if obj in tuning[:n_val] else 'train') for obj in tuning}
    folds, offset = {}, 0
    for _, group in r_objects.loc[~r_objects.index.isin(tuning)].groupby('depth_stratum', sort=True):
        for i, obj in enumerate(rng.permutation(sorted(group.index))):
            folds[int(obj)] = (offset+i) % SETTINGS['n_folds']+1
        offset += len(group)
    lakes['role'] = lakes.Hylak_id.map(roles)
    lakes['depth_stratum'] = lakes.Hylak_id.map(objects.depth_stratum)
    lakes['tuning_role'] = lakes.Hylak_id.map(tuning_roles).fillna('none')
    lakes['fold'] = lakes.Hylak_id.map(folds).fillna(0).astype(int)
    validate_roles(lakes)
    return lakes.sort_values('site_id').reset_index(drop=True)


def prepare(config, data, samples):
    """Assign the roles and store the protocol; a protocol already in the folder must equal the recomputed one."""
    if config.training.glm_sampling_rate != 0.10:
        raise ValueError('The GLM sampling rate of the configuration must be 0.10')
    output = config.fixed.output_path
    current = sorted({str(s['site_id']) for s in samples})
    if set(current) != set(map(str, data['common_lakes'])):
        raise ValueError('Every common lake must have usable observation samples')
    lakes = pd.DataFrame({'site_id': current})
    hydro = pd.read_csv(config.fixed.hydrolakes_path, dtype={'site_id': str})
    metadata = pd.read_csv(config.fixed.base_path / 'lake_metadata.csv', dtype={'site_id': str})
    lakes = lakes.merge(hydro[['site_id', 'Hylak_id']], on='site_id', validate='one_to_one')
    lakes = lakes.merge(metadata[['site_id', 'max_depth']], on='site_id', validate='one_to_one')
    if len(lakes) != len(current) or lakes[['Hylak_id', 'max_depth']].isna().any().any():
        raise ValueError('Missing HydroLAKES mapping or lake maximum depth')
    lakes['Hylak_id'] = lakes.Hylak_id.astype(int)
    lakes = make_roles(lakes, config.training.seed)
    protocol = {
        'settings': SETTINGS,
        'runtime_settings': runtime_settings(config),
        'depth_grid': np.asarray(data['depth_grid']).tolist(),
        **observation_counts(samples),
        'lakes': lakes.to_dict('records'),
    }
    path = protocol_path(config)
    if path.exists():
        if load_protocol(config) != protocol:
            raise ValueError(f'Roles, depth grid or sample counts differ from those stored in {path}; '
                             'use the inputs of that run or a new run folder')
    else:
        if any(output.glob('model_*.pth')):
            raise ValueError('The output folder holds models but no protocol file')
        write_json_atomic(protocol, path, indent=2)
    write_csv_atomic(lakes, output / 'selection/site_roles.csv')
    counts = lakes.groupby('role').agg(n_ids=('site_id', 'size'), n_objects=('Hylak_id', 'nunique'))
    print(counts.to_string())
    print(f"{protocol['n_profiles']} waterbody-date profiles, {protocol['n_observations']} observations")
