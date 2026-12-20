"""Load and validate base-model and ensemble checkpoints."""

import numpy as np
import torch

from lake_model.config import ENCODER_TYPES
from lake_model.ensembles.model import FixedWeightPredictor
from lake_model.experiment.protocol import load_protocol
from lake_model.models.lake_temperature import LakeTemperatureModel


NORMALIZATION_FIELDS = ('met_mean', 'met_std', 'static_mean', 'static_std', 'embedding_mean', 'embedding_std')


def load_base_checkpoint(checkpoint_path, encoder_type, device, seed, glm_rate, use_embedding=True):
    """Load one base model in eval mode and return it with its checkpoint.

    The file must hold the expected encoder, training seed, GLM rate and use_embedding (a file without
    use_embedding was trained with the embedding), valid normalization statistics and finite weights.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    identity = (checkpoint['encoder_type'], checkpoint['training_seed'], checkpoint['glm_sampling_rate'],
                checkpoint.get('use_embedding', True))
    if identity != (encoder_type, seed, glm_rate, use_embedding):
        raise ValueError(f'{checkpoint_path} holds encoder, seed, GLM rate and embedding use {identity}, '
                         f'expected {(encoder_type, seed, glm_rate, use_embedding)}')
    model_config, stats = checkpoint['model_config'], checkpoint['normalization_stats']
    sizes = {'met': model_config['met_input_dim'], 'static': model_config['static_dim'],
             'embedding': model_config['embedding_dim']}
    for field in NORMALIZATION_FIELDS:
        values = np.asarray(stats[field])
        if (values.shape != (sizes[field.rsplit('_', 1)[0]],) or not np.isfinite(values).all()
                or (field.endswith('std') and (values <= 0).any())):
            raise ValueError(f'Invalid normalization statistic {field} in {checkpoint_path}')
    model = LakeTemperatureModel(
        model_config,
        encoder_type=encoder_type,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    if not all(torch.isfinite(value).all() for value in checkpoint['model_state_dict'].values()):
        raise ValueError(f'Non-finite weights in {checkpoint_path}')
    model.to(device)
    model.eval()
    return model, checkpoint


def compare_normalization_stats(left, right):
    """Return whether two sets of statistics agree and their largest absolute difference."""
    matches, largest = True, 0.0
    for field in NORMALIZATION_FIELDS:
        left_values = np.asarray(left[field], dtype=np.float64)
        right_values = np.asarray(right[field], dtype=np.float64)
        if left_values.shape != right_values.shape:
            return False, np.inf
        # Relative and absolute tolerance 1e-6, above float32 rounding: log1p can differ slightly between hosts
        matches = matches and np.allclose(left_values, right_values, rtol=1e-6, atol=1e-6)
        largest = max(largest, float(np.abs(left_values - right_values).max(initial=0.0)))
    return matches, largest


def load_base_models(config, device):
    """Load the final base models (model_<encoder>.pth of the run folder) in encoder order; their normalization
    statistics must agree."""
    models = {}
    checkpoints = {}
    reference_stats = None
    for encoder_type in ENCODER_TYPES:
        model, checkpoint = load_base_checkpoint(
            config.fixed.output_path / f'model_{encoder_type}.pth',
            encoder_type,
            device,
            config.training.seed,
            config.training.glm_sampling_rate,
        )
        stats = checkpoint['normalization_stats']
        if reference_stats is None:
            reference_stats = stats
        else:
            matches, largest = compare_normalization_stats(reference_stats, stats)
            if not matches:
                raise ValueError(
                    f'model_{encoder_type}.pth and model_{ENCODER_TYPES[0]}.pth use different normalization statistics '
                    f'(largest absolute difference {largest:.3g})'
                )
        models[encoder_type] = model
        checkpoints[encoder_type] = checkpoint
    return models, checkpoints


def load_selected_ensemble(config, device='cpu'):
    """Load and check the selected ensemble; return its predictor and checkpoint."""
    path = config.fixed.output_path / 'ensemble_results/ensemble_model.pth'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    depths = load_protocol(config)['depth_grid']
    if tuple(checkpoint['encoder_types']) != ENCODER_TYPES:
        raise ValueError(f'{path} lists the encoders {tuple(checkpoint["encoder_types"])}, expected {ENCODER_TYPES}')
    if not np.array_equal(checkpoint['depth_grid'], depths):
        raise ValueError(f'The depth grid of {path} differs from that of the protocol')
    if np.shape(checkpoint['learned_weights']) != (len(depths), len(ENCODER_TYPES)):
        raise ValueError(f'The weights of {path} do not have one row per depth and one column per encoder')
    model = FixedWeightPredictor(checkpoint['learned_weights']).to(device).eval()
    return model, checkpoint
