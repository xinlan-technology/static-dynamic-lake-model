"""Predict C and T with the final models and the selected ensemble, and match the GLM temperatures to T."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lake_model.checkpoints import load_base_models, load_selected_ensemble
from lake_model.data.datasets import create_dataloaders, load_observation_splits
from lake_model.evaluation.glm_diagnostics import align_glm_predictions
from lake_model.ensembles.data_prep import require_training_normalization
from lake_model.config import ENCODER_TYPES
from lake_model.io_utils import print_banner
from lake_model.experiment.protocol import load_protocol
from lake_model.training.trainer import move_batch


def lakes_per_depth(mask, site_ids):
    """Count, at each depth, the distinct ids with an observation; mask [samples, depths], one id per sample.

    count_samples_by_depth passes Hylak_id, so the counts are lake objects.
    """
    mask = np.asarray(mask, dtype=bool)
    _, lake_codes = np.unique(np.asarray(site_ids, dtype=str), return_inverse=True)
    observed = np.zeros((lake_codes.max(initial=-1) + 1, mask.shape[1]))
    np.add.at(observed, lake_codes, mask)
    return (observed > 0).sum(axis=0)


@dataclass(frozen=True)
class InferenceArtifacts:
    """Predictions on C and T and the values that PerformanceEvaluator needs."""

    depth_grid: np.ndarray
    sample_counts: dict
    test_lake_counts: np.ndarray
    learned_weights: np.ndarray
    selected_candidate: str
    predictions_df: pd.DataFrame
    validation_predictions_df: pd.DataFrame
    glm_matched_predictions: pd.DataFrame
    metadata: pd.DataFrame


class PerformanceInference:
    """Predict C and T with the four final models and the selected ensemble."""

    def __init__(self, config, device):
        self.config = config
        self.device = device

    def load_data(self):
        """Load the observation samples and build the C and T loaders, with statistics recomputed from R fit."""
        print_banner('Loading Data')
        self.data, self.obs_splits = load_observation_splits(self.config)
        self.depth_grid = np.asarray(self.data['depth_grid'])
        self.metadata = self.data['metadata']
        self.objects = pd.DataFrame(load_protocol(self.config)['lakes']).set_index('site_id').Hylak_id
        obs_loaders = create_dataloaders(
            self.config,
            self.obs_splits,
            batch_size=64,
            num_workers=0,
        )
        self.observation_stats = obs_loaders['stats']

        self.validation_loader = obs_loaders['val']
        self.test_loader = obs_loaders['test']
        print(f"Validation set size: {len(self.obs_splits['val'])} samples")
        print(f"Test set size: {len(self.obs_splits['test'])} samples")
        print(
            f"Depth grid: {len(self.depth_grid)} layers, range "
            f"{self.depth_grid[0]:.2f}m - {self.depth_grid[-1]:.2f}m"
        )

    def load_models(self):
        """Load the final models and the selected ensemble; the models must use the recomputed statistics."""
        print_banner('Loading Models')

        self.base_models, checkpoints = load_base_models(self.config, self.device)
        require_training_normalization(self.observation_stats, checkpoints)
        for encoder_type in ENCODER_TYPES:
            print(f"  {encoder_type.upper()}: loaded")

        self.ensemble_model, selected = load_selected_ensemble(
            self.config,
            self.device,
        )
        self.learned_weights = selected['learned_weights']
        self.selected_candidate = selected['selected_candidate']
        self.depth_grid = np.asarray(selected['depth_grid'])
        print('  Selected ensemble: loaded')

    def count_samples_by_depth(self):
        """Count valid observations at each depth for every split, and T lake objects per depth."""
        print_banner('Counting Samples by Depth')

        self.sample_counts = {}
        for split, samples in self.obs_splits.items():
            mask = np.stack([np.asarray(sample['temp_mask'], dtype=bool) for sample in samples])
            self.sample_counts[split] = mask.sum(axis=0, dtype=float)
            if split == 'test':
                self.test_lake_counts = lakes_per_depth(
                    mask, [self.objects[str(sample['site_id'])] for sample in samples],
                )
        for split_name in ('train', 'val', 'test'):
            print(
                f"  {split_name.title()} samples: "
                f"{int(self.sample_counts[split_name].sum()):,}"
            )

    def _predict_loader(self, dataloader, description):
        """Return one row per observed temperature with the predictions of the four encoders and the ensemble."""
        all_results = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc=description):
                batch_device = move_batch(batch, self.device)

                targets = batch['target_temps']
                masks = batch['temp_mask'].numpy()
                batch_size = targets.shape[0]

                base_predictions = {
                    encoder_type: self.base_models[encoder_type](
                        batch_device
                    ).cpu()
                    for encoder_type in ENCODER_TYPES
                }
                stacked = torch.stack(list(base_predictions.values()), dim=1)
                ensemble_input = stacked.reshape(batch_size, -1).to(
                    self.device
                )
                model_predictions = {
                    **base_predictions,
                    'ensemble': self.ensemble_model(ensemble_input).cpu(),
                }

                for sample_idx in range(batch_size):
                    valid_indices = np.where(masks[sample_idx])[0]
                    for depth_idx in valid_indices:
                        result = {
                            'site_id': batch['site_id'][sample_idx],
                            'date': batch['date'][sample_idx],
                            'depth_idx': depth_idx,
                            'depth_value': self.depth_grid[depth_idx],
                            'true_temp': targets[
                                sample_idx,
                                depth_idx,
                            ].item(),
                        }
                        result.update({
                            f'pred_{model_name}': predictions[
                                sample_idx,
                                depth_idx,
                            ].item()
                            for model_name, predictions
                            in model_predictions.items()
                        })
                        all_results.append(result)

        predictions = pd.DataFrame(all_results)
        if predictions.empty:
            raise RuntimeError(f"{description} produced no predictions")
        predictions['Hylak_id'] = predictions.site_id.map(self.objects)
        return predictions

    def compute_predictions(self):
        """Predict C and T, and match the GLM temperatures to the T rows."""
        print_banner('Computing Predictions')
        self.validation_predictions_df = self._predict_loader(
            self.validation_loader,
            'Validation batches',
        )
        self.predictions_df = self._predict_loader(
            self.test_loader,
            'Test batches',
        )
        self.glm_matched_predictions = align_glm_predictions(
            self.predictions_df, self.data['glm_data'],
        )
        print(f"Generated {len(self.validation_predictions_df)} validation predictions")
        print(f"Generated {len(self.predictions_df)} test predictions")

    def get_artifacts(self):
        """Return the predictions and the values that PerformanceEvaluator needs."""
        return InferenceArtifacts(
            depth_grid=self.depth_grid,
            sample_counts=self.sample_counts,
            test_lake_counts=self.test_lake_counts,
            learned_weights=self.learned_weights,
            selected_candidate=self.selected_candidate,
            predictions_df=self.predictions_df,
            validation_predictions_df=self.validation_predictions_df,
            glm_matched_predictions=self.glm_matched_predictions,
            metadata=self.metadata,
        )

    def run(self):
        """Load the inputs and models, predict C and T, and return the InferenceArtifacts."""
        self.load_data()
        self.load_models()
        self.count_samples_by_depth()
        self.compute_predictions()
        return self.get_artifacts()
