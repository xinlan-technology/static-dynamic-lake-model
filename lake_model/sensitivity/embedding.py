"""Final fit repeated with and without the embedding (module 7; outputs in sensitivity/ of the run folder).

    python -m lake_model.sensitivity.embedding with_embedding
    python -m lake_model.sensitivity.embedding without_embedding
    python -m lake_model.sensitivity.embedding predict

with_embedding is the reference fit of the embedding ablation; without_embedding sets the normalized embedding to zero
in pretraining, fine-tuning, early stopping and prediction. predict writes the S and T predictions of both fits,
combined with the weights of the selected ensemble; like evaluate, it runs in a process that has not trained.
"""

import sys

import pandas as pd
import torch

from lake_model.checkpoints import load_selected_ensemble
from lake_model.config import Config
from lake_model.experiment.candidates import apply_candidates
from lake_model.experiment.data import ExperimentData
from lake_model.experiment.training import KEYS, predict_final, run_fits
from lake_model.experiment.workflow import step
from lake_model.io_utils import print_banner, write_csv_atomic
from lake_model.sensitivity import EMBEDDING_FITS, FOLDER

ROWS = [*KEYS, 'Hylak_id', 'depth_value', 'true_temp']


def compare(path, reference):
    """Stop if two prediction files differ in rows; print the largest absolute difference of each prediction column."""
    new, old = (pd.read_csv(file, dtype={'site_id': str}, float_precision='round_trip') for file in (path, reference))
    if not new[ROWS].equals(old[ROWS]):
        raise ValueError(f'{path} and {reference} differ in rows')
    predictions = [column for column in old if column.startswith('pred_')]
    print(f'\n{path.name}: largest absolute difference from {reference.name} (degC)')
    print((new[predictions] - old[predictions]).abs().max().to_string(), flush=True)


def main(config, root):
    """Run the command named by the first argument; root: the sensitivity folder."""
    stage = sys.argv[1]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if stage in EMBEDDING_FITS:
        context = ExperimentData(config, with_glm=True)
        print_banner(f'Final fits: {stage}')
        run_fits(context, [0], device=device, use_embedding=EMBEDDING_FITS[stage], root=root / stage)
        return
    _, selected = load_selected_ensemble(config)
    context = ExperimentData(config)
    for name, use_embedding in EMBEDDING_FITS.items():
        for role in ('S', 'T'):
            rows = predict_final(context, role, device, use_embedding=use_embedding, root=root / name)
            rows = apply_candidates(rows, {'ensemble': selected['learned_weights']})
            path = root / f'predictions_{role}_{name}.csv'
            write_csv_atomic(rows, path)
            # Check that the rows match the predictions of the final models
            compare(path, config.fixed.output_path / f'sampling/predictions_{role}_010.csv')


if __name__ == '__main__':
    config = Config()
    with step(config):
        main(config, config.fixed.output_path / FOLDER)
