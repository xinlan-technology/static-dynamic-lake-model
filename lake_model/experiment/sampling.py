"""Fit the final models at the five other GLM sampling rates and write the S and T predictions at all six rates.

The 10% models are those of the final fit.
"""

from lake_model.config import ENCODER_TYPES
from lake_model.experiment.candidates import apply_candidates
from lake_model.experiment.protocol import SETTINGS
from lake_model.experiment.training import predict_final, run_fits
from lake_model.io_utils import write_csv_atomic


def train_rates(context, device):
    """Fit the final models at the five other rates; the 10% models of the final fit must exist and are reused."""
    root = context.config.fixed.output_path
    missing = [enc for enc in ENCODER_TYPES if not (root / f'model_{enc}.pth').is_file()]
    if missing:
        raise FileNotFoundError(f'Final R models missing in {root}: {missing}; run the final stage before sampling')
    for rate in SETTINGS['sampling_rates']:
        context.load_glm(rate)
        run_fits(context, [0], device=device, sampling_rate=rate)


def predict_rates(context, selected, device):
    """Write the S and T predictions of the encoders and the selected ensemble at every sampling rate."""
    root = context.config.fixed.output_path
    for role in ('S', 'T'):
        for rate in SETTINGS['sampling_rates']:
            rows = predict_final(context, role, device, sampling_rate=rate)
            rows = apply_candidates(rows, {'ensemble': selected['learned_weights']})
            write_csv_atomic(rows, root / f'sampling/predictions_{role}_{round(rate*100):03d}.csv')
