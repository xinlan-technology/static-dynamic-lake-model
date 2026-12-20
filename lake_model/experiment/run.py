"""Run one workflow command: prepare, search, oof, final, select, sampling or evaluate."""

import sys

import torch

from lake_model.checkpoints import load_selected_ensemble
from lake_model.config import Config
from lake_model.experiment.data import ExperimentData, load_raw
from lake_model.experiment.protocol import prepare
from lake_model.experiment.selection import select
from lake_model.experiment.training import run_fits
from lake_model.experiment.workflow import step


def main():
    stage = sys.argv[1]
    config = Config()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if stage == 'prepare':
        data, _, samples = load_raw(config)
        prepare(config, data, samples)
        return
    context = None if stage == 'evaluate' else ExperimentData(config, with_glm=stage in ['search', 'oof', 'final'])
    if stage == 'search':
        from lake_model.training.hyperparameter_search import run_search
        run_search(context, device)
    elif stage == 'sampling':
        from lake_model.experiment.sampling import train_rates
        train_rates(context, device)
    elif stage in ['oof', 'final']:
        run_fits(context, range(1, 6) if stage == 'oof' else [0], device=device)
    elif stage == 'select':
        select(context, device)
    else:
        from lake_model.evaluation.run import evaluate_models
        _, selected = load_selected_ensemble(config)
        evaluate_models(config, device)
        # Built after evaluate_models, which loads the inputs itself, so that one copy at a time is in memory
        context = ExperimentData(config)
        from lake_model.experiment.sampling import predict_rates
        predict_rates(context, selected, device)


if __name__ == '__main__':
    with step(Config()):
        main()
