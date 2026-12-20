"""Load the observation and GLM samples and split them by lake object for each fit."""

import numpy as np
import pandas as pd

from lake_model.data.datasets import DatasetBuilder
from lake_model.data.loading import MultiStateDataLoader
from lake_model.data.preprocessing import NLDASProcessor
from lake_model.experiment.protocol import load_protocol, observation_counts, stratified_order


def load_raw(config):
    """Return the loaded inputs, the sample builder and the observation samples."""
    data = MultiStateDataLoader(config).load_all_data()
    processor = NLDASProcessor(config, data['metadata'])
    processor.build_site_mapping()
    builder = DatasetBuilder(config, data, processor)
    return data, builder, builder.create_observation_samples()


class ExperimentData:
    """Raw samples and lake roles of a run, and the object splits of each fit."""

    def __init__(self, config, with_glm=False):
        """Load the protocol and the observation samples, which must match it.

        with_glm: also load the GLM samples of R at the 10% sampling rate.
        """
        self.config = config
        self.protocol = load_protocol(config)
        self.lakes = pd.DataFrame(self.protocol['lakes']).set_index('site_id')
        self.data, self.builder, self.samples = load_raw(config)
        if {str(s['site_id']) for s in self.samples} != set(self.lakes.index):
            raise ValueError('The lakes of the observation samples differ from those of the protocol')
        if not np.array_equal(self.data['depth_grid'], self.protocol['depth_grid']):
            raise ValueError('The depth grid differs from that of the protocol')
        counts = observation_counts(self.samples)
        stored = {name: self.protocol[name] for name in counts}
        if counts != stored:
            raise ValueError(f'The observation samples give {counts}, the protocol stores {stored}')
        self.load_glm(0.10 if with_glm else 0.0)

    def load_glm(self, rate):
        """Load the GLM samples of the R waterbodies at one sampling rate (none at 0), replacing those loaded before."""
        self.glm, self.glm_rate = [], 0.0
        if rate:
            self.glm = self.builder.create_glm_samples(
                sampling_rate=rate, sampling_seed=self.config.training.seed,
                allowed_lakes=set(self.lakes.index[self.lakes.role == 'R']))
            if not self.glm:
                raise ValueError('No GLM samples are available for R')
            self.glm_rate = rate

    def tuning_splits(self):
        """Return the observation samples, GLM samples and object ids of the tuning subset of R, by tuning role."""
        objects = {role: set(self.lakes.loc[self.lakes.tuning_role == role, 'Hylak_id'])
                   for role in ('train', 'val')}
        obs = {role: self.subset(self.samples, ids) for role, ids in objects.items()}
        glm = {role: self.subset(self.glm, ids) for role, ids in objects.items()}
        if any(not rows for rows in [*obs.values(), *glm.values()]):
            raise ValueError('Tuning needs nonempty observation and GLM subsets')
        return obs, glm, {role: sorted(ids) for role, ids in objects.items()}

    def subset(self, samples, objects):
        """Return the samples of the waterbodies of the given lake objects, in their original order."""
        sites = set(self.lakes.index[self.lakes.Hylak_id.isin(objects)])
        return [s for s in samples if str(s['site_id']) in sites]

    def role(self, role):
        """Return the observation samples of one role: R, S, C or T."""
        return self.subset(self.samples, set(self.lakes.loc[self.lakes.role == role, 'Hylak_id']))

    def partition(self, fold=0):
        """Return the observation splits, GLM splits and lake objects of one fit; fold 0 is the final fit.

        Splits: 'train' for gradient updates, 'val' for early stopping, 'test' the held-out fold (empty for fold 0).
        The GLM splits have no 'test' and are None when no GLM samples are loaded.
        """
        r = self.lakes[self.lakes.role == 'R']
        held = set(r.loc[r.fold == fold, 'Hylak_id']) if fold else set()
        available = r[~r.Hylak_id.isin(held)].groupby('Hylak_id').first()
        order = stratified_order(available, self.config.training.seed + 1000 + fold)
        n_stop = max(2, round(len(order) * self.protocol['settings']['early_stop_fraction']))
        positions = np.linspace(0, len(order) - 1, n_stop, dtype=int)
        stop = {order[i] for i in positions}
        train = set(order) - stop
        if len(train) < 2 or (train | stop) & held or not (train | stop) <= set(r.Hylak_id):
            raise ValueError('Invalid object split within R')
        splits = {'train': self.subset(self.samples, train),
                  'val': self.subset(self.samples, stop),
                  'test': self.subset(self.samples, held)}
        glm = {'train': self.subset(self.glm, train), 'val': self.subset(self.glm, stop)} if self.glm else None
        if glm is not None and (not glm['train'] or not glm['val']):
            raise ValueError('GLM training and early-stop subsets must both be nonempty')
        groups = {'gradient_objects': sorted(train), 'early_stop_objects': sorted(stop),
                  'heldout_objects': sorted(held)}
        return splits, glm, groups

    def downstream_splits(self):
        """Return the observation samples: 'train' R fit, 'early_stop' R stop, 'selection' S, 'val' C and 'test' T."""
        splits, _, _ = self.partition()
        return {'train': splits['train'], 'val': self.role('C'), 'test': self.role('T'),
                'early_stop': splits['val'], 'selection': self.role('S')}
