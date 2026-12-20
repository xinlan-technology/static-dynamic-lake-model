"""Run the fits with the hyperparameters of the search and predict with the fitted models."""

import json
import gc
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from lake_model.checkpoints import load_base_checkpoint
from lake_model.data.datasets import LakeTemperatureDataset
from lake_model.config import ENCODER_TYPES
from lake_model.io_utils import write_csv_atomic
from lake_model.training.fixed_models import ModelSpec, train_fixed_model
from lake_model.training.trainer import move_batch


KEYS = ['site_id', 'date', 'depth_idx']


def search_specs(config):
    """Read the search result of every encoder; each search must hold the configured number of trials."""
    specs = {}
    for enc in ENCODER_TYPES:
        path = config.fixed.output_path / 'search' / enc / 'best_params.json'
        result = json.loads(path.read_text())
        if result['n_trials'] != config.training.search_trials or result['encoder_type'] != enc:
            raise ValueError(f'{path} does not hold {config.training.search_trials} completed trials of {enc}')
        specs[enc] = ModelSpec(enc, result['model_config'], result['best_params'])
    return specs


def predict(model, checkpoint, samples, encoder, depth_grid, lakes, device):
    """Return one row per observed temperature; the checkpoint gives the normalization statistics and embedding use."""
    model.eval()
    loader = DataLoader(LakeTemperatureDataset(samples, checkpoint['normalization_stats'],
                                               checkpoint.get('use_embedding', True)),
                        batch_size=128, shuffle=False, num_workers=0)
    records = []
    with torch.inference_mode():
        for batch in loader:
            predictions = model(move_batch(batch, device)).cpu().numpy()
            sample_index, depth_index = np.where(batch['temp_mask'].numpy())
            targets = batch['target_temps'].numpy()
            for i, d in zip(sample_index, depth_index):
                site = str(batch['site_id'][i])
                records.append((site, str(batch['date'][i]), int(lakes.loc[site, 'Hylak_id']), int(d),
                                float(depth_grid[d]), float(targets[i, d]), float(predictions[i, d])))
    rows = pd.DataFrame(records, columns=['site_id', 'date', 'Hylak_id', 'depth_idx',
                                         'depth_value', 'true_temp', f'pred_{encoder}'])
    if rows.empty or rows.duplicated(KEYS).any() or not np.isfinite(rows[f'pred_{encoder}']).all():
        raise ValueError('Prediction rows must be finite, unique and nonempty')
    return rows


def join_predictions(tables):
    """Join the pred_ columns of the encoder tables, whose rows must be identical."""
    result = tables[0]
    shared = KEYS + ['Hylak_id', 'depth_value', 'true_temp']
    for table in tables[1:]:
        if not result[shared].equals(table[shared]):
            raise ValueError('Encoder prediction rows are not aligned')
        result = pd.concat([result, table[[c for c in table if c.startswith('pred_')]]], axis=1)
    return result


def run_fits(context, folds, device, sampling_rate=0.10, use_embedding=True, root=None):
    """Train the fits of the given folds whose model files are missing; existing model files are checked and reused.

    An existing file must hold the encoder, seed, GLM rate, embedding use and hyperparameters of its fit.
    use_embedding: False fits without the embedding; root: the folder of the fits in place of the run folder.
    """
    config = context.config
    specs = search_specs(config)
    rate = float(sampling_rate)
    if context.glm_rate != rate:
        raise ValueError(f'The GLM samples were loaded at the sampling rate {context.glm_rate:.0%}, not at {rate:.0%}')
    for fold in folds:
        obs, glm, groups = context.partition(fold)
        seed = config.training.seed + 100 * fold
        folder = fit_folder(config, fold, rate, root)
        members = [dict(fit_role=role, Hylak_id=obj) for role, objects in groups.items() for obj in objects]
        write_csv_atomic(pd.DataFrame(members), folder / 'fit_objects.csv')
        for enc in ENCODER_TYPES:
            started = time.monotonic()
            path = folder / f'model_{enc}.pth'
            if path.exists():
                model, checkpoint = load_base_checkpoint(path, enc, device, seed, rate, use_embedding)
                if ((checkpoint['best_params'], checkpoint['model_config'])
                        != (specs[enc].best_params, specs[enc].model_config)):
                    raise ValueError(f'{path} does not hold the hyperparameters of search/{enc}/best_params.json; '
                                     f'delete the model_{enc}.pth files of this run or use a new run folder')
                print(f'Reusing validated checkpoint: {path}', flush=True)
            else:
                print(f'Training fold={fold}, encoder={enc}, GLM={rate:.0%}', flush=True)
                train_fixed_model(config, specs[enc], obs, glm, device, path,
                                  folder / 'histories' / enc, seed, rate, use_embedding)
                model, checkpoint = load_base_checkpoint(path, enc, device, seed, rate, use_embedding)
            elapsed = (time.monotonic() - started) / 3600
            print(f'Completed fold={fold}, encoder={enc}, GLM={rate:.0%}: {elapsed:.2f} hours', flush=True)
            del model, checkpoint
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def collect_oof(context, device):
    """Predict the held-out rows of every fold with the four models fitted without them."""
    per_fold = []
    config = context.config
    for fold in range(1, 6):
        obs = context.partition(fold)[0]
        tables = []
        for enc in ENCODER_TYPES:
            path = config.fixed.output_path / f'selection/fold_{fold}/model_{enc}.pth'
            model, checkpoint = load_base_checkpoint(path, enc, device, config.training.seed + fold*100, 0.10)
            tables.append(predict(model, checkpoint, obs['test'], enc,
                                  context.protocol['depth_grid'], context.lakes, device))
            del model
        rows = join_predictions(tables)
        rows['fold'] = fold
        per_fold.append(rows)
    oof = pd.concat(per_fold, ignore_index=True)
    if oof.duplicated(KEYS).any() or set(oof.site_id) != set(
            context.lakes.index[(context.lakes.role == 'R') & (context.lakes.fold > 0)]):
        raise ValueError('OOF predictions do not cover the fold lakes of R exactly once')
    if (oof.groupby('Hylak_id').fold.nunique() != 1).any():
        raise ValueError('An object crosses OOF folds')
    return oof


def predict_final(context, role, device, sampling_rate=0.10, use_embedding=True, root=None):
    """Predict the rows of one role with the four final R models of a sampling rate.

    use_embedding and root: as in run_fits.
    """
    config = context.config
    rate = float(sampling_rate)
    folder = fit_folder(config, 0, rate, root)
    tables = []
    for enc in ENCODER_TYPES:
        path = folder / f'model_{enc}.pth'
        model, checkpoint = load_base_checkpoint(path, enc, device, config.training.seed, rate, use_embedding)
        tables.append(predict(model, checkpoint, context.role(role), enc,
                              context.protocol['depth_grid'], context.lakes, device))
        del model
    return join_predictions(tables)


def fit_folder(config, fold, rate, root=None):
    """Return the model folder of a fit: selection/fold_<k>, root itself (final fit at 10%) or sampling/rate_<nnn>.

    root: the run folder unless given.
    """
    root = root or config.fixed.output_path
    if fold:
        return root / f'selection/fold_{fold}'
    if rate == 0.10:
        return root
    return root / 'sampling' / f'rate_{round(rate*100):03d}'
