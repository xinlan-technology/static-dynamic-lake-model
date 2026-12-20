"""Optuna hyperparameter search of each encoder on the tuning subset of R."""

import gc
import math

import optuna
import torch

from lake_model.data.datasets import create_dataloaders
from lake_model.config import ENCODER_TYPES
from lake_model.experiment.training import predict
from lake_model.io_utils import write_json_atomic, write_csv_atomic
from lake_model.models.lake_temperature import LakeTemperatureModel
from lake_model.training.trainer import Trainer, set_global_seed

HYPEROPT_PRETRAIN_EPOCHS = 50
HYPEROPT_FINETUNE_EPOCHS = 100
# Lists are categorical choices, dicts suggest_float arguments; reordering keys or choices changes the trials
SEARCH_SPACE = {
    'lstm_hidden_dim': [32, 64, 128],
    'fusion_dim': [128, 256],
    'decoder_hidden_dim': [64, 128],
    'dropout': {'low': 0.3, 'high': 0.5, 'step': 0.1},
    'batch_size': [64, 128, 256],
    'learning_rate': {'low': 1e-4, 'high': 1e-3, 'log': True},
    'weight_decay': {'low': 1e-4, 'high': 1e-2, 'log': True},
    'grad_clip_norm': {'low': 0.5, 'high': 1.5},
}


def model_config(config, params):
    """Return the model settings: data dimensions from the config plus the searched widths and dropout."""
    fixed = config.fixed
    return dict(n_depths=fixed.max_n_depths, met_input_dim=fixed.met_features,
                static_dim=fixed.static_features, embedding_dim=fixed.embedding_dim,
                **{k: params[k] for k in ('lstm_hidden_dim', 'fusion_dim', 'decoder_hidden_dim', 'dropout')})


class HyperparameterOptimizer:
    """Search of one encoder; its Optuna journal in the run folder lets an interrupted search resume."""

    def __init__(self, context, encoder_type, device):
        self.context, self.encoder_type, self.device = context, encoder_type, device
        self.config = context.config
        self.obs, self.glm, groups = context.tuning_splits()
        self.root = self.config.fixed.output_path / 'search' / encoder_type
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = dict(encoder=encoder_type, tuning_objects=groups, search_space=SEARCH_SPACE,
                             target_trials=self.config.training.search_trials,
                             epoch_limits=[HYPEROPT_PRETRAIN_EPOCHS, HYPEROPT_FINETUNE_EPOCHS],
                             optuna_version=optuna.__version__)

    def objective(self, trial):
        """Train one setting and return the lake-weighted MSE on the tuning-validation lake objects."""
        params = {name: trial.suggest_categorical(name, choices) if isinstance(choices, list)
                  else trial.suggest_float(name, **choices) for name, choices in SEARCH_SPACE.items()}
        seed = self.config.training.seed + trial.number
        trial.set_user_attr('training_seed', seed)
        set_global_seed(seed)
        obs = create_dataloaders(self.config, self.obs, params['batch_size'], seed=seed+1, num_workers=0)
        glm = create_dataloaders(self.config, self.glm, params['batch_size'], seed=seed, stats=obs['stats'])
        trainer = Trainer(LakeTemperatureModel(model_config(self.config, params), self.encoder_type), self.device,
                          *(float(params[key]) for key in ('learning_rate', 'weight_decay', 'grad_clip_norm')))
        trainer.pretrain(glm['train'], glm['val'], epochs=HYPEROPT_PRETRAIN_EPOCHS)
        set_global_seed(seed+1)
        trainer.finetune(obs['train'], obs['val'], epochs=HYPEROPT_FINETUNE_EPOCHS)
        rows = predict(trainer.model, {'normalization_stats': obs['stats']}, self.obs['val'],
                       self.encoder_type, self.context.protocol['depth_grid'], self.context.lakes, self.device)
        # Mean over the lake objects (Hylak_id) of each object's MSE
        squared = (rows[f'pred_{self.encoder_type}']-rows.true_temp)**2
        value = float(squared.groupby(rows.Hylak_id).mean().mean())
        del trainer, obs, glm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite hyperparameter objective')
        return value

    def optimize(self):
        """Run or resume the search to search_trials finite trials; write trials.csv and best_params.json."""
        journal = optuna.storages.journal
        path = str(self.root / 'study.log')
        storage = optuna.storages.JournalStorage(journal.JournalFileBackend(
            path, lock_obj=journal.JournalFileOpenLock(path)))
        study = optuna.create_study(study_name=self.encoder_type, direction='minimize',
                                   storage=storage, load_if_exists=True,
                                   sampler=optuna.samplers.TPESampler(seed=self.config.training.seed))
        stored = study.user_attrs.get('settings')
        if stored is None and not study.trials:
            study.set_user_attr('settings', self.settings)
        elif stored != self.settings:
            changed = [name for name, value in self.settings.items() if (stored or {}).get(name) != value]
            raise ValueError(f'{path} was started with other values of {changed}; use a new run folder')
        # Trials left running by an interrupted session count as failed
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.RUNNING:
                study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        # Replaces the sampler above before any trial is drawn. The seed is the configured seed plus the
        # number of stored trials: a resumed search does not repeat the draws of its first trials, but its
        # remaining trials can differ from those of an uninterrupted search.
        study.sampler = optuna.samplers.TPESampler(seed=self.config.training.seed+len(study.trials))

        def completed():
            """Return the completed trials with a finite value."""
            return [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
                    and t.value is not None and math.isfinite(t.value)]

        target = self.config.training.search_trials
        if len(completed()) > target:
            raise ValueError('More completed trials than the configured number of search trials')
        while len(completed()) < target:
            before = len(completed())
            study.optimize(self.objective, n_trials=target-before, gc_after_trial=True,
                           catch=(FloatingPointError,))
            if len(completed()) == before:
                raise RuntimeError('No finite trials completed; inspect the data and optimizer')
        best = min(completed(), key=lambda t: (t.value, t.number))
        result = dict(encoder_type=self.encoder_type, best_params=best.params,
                      model_config=model_config(self.config, best.params), best_value=best.value,
                      best_trial=best.number, n_trials=len(completed()))
        write_csv_atomic(study.trials_dataframe(), self.root / 'trials.csv')
        write_json_atomic(result, self.root / 'best_params.json', indent=2, sort_keys=True)
        print(f'{self.encoder_type}: {target} completed trials; tuning MSE={best.value:.4f}', flush=True)


def run_search(context, device):
    """Search the hyperparameters of every encoder, one after another."""
    for encoder in ENCODER_TYPES:
        HyperparameterOptimizer(context, encoder, device).optimize()
