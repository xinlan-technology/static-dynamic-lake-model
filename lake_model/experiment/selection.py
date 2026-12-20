"""Select the ensemble: fit the candidates on the out-of-fold predictions of R and choose one on S."""

import numpy as np
import pandas as pd

from lake_model.config import ENCODER_TYPES
from lake_model.experiment.candidates import ENSEMBLE_CANDIDATES, fit_candidates, select_candidate
from lake_model.experiment.training import collect_oof, predict_final
from lake_model.io_utils import save_torch_atomic, write_csv_atomic


def leave_fold_out_weights(oof, depth_grid):
    """Refit the data-dependent ensemble weights with each OOF fold left out."""
    records = []
    for fold in sorted(oof.fold.unique()):
        weights, _ = fit_candidates(oof[oof.fold != fold], depth_grid)
        for name, value in weights.items():
            if name in ENCODER_TYPES or name == 'uniform':
                continue
            for depth, row in enumerate(value):
                records.append(dict(held_out_fold=int(fold), candidate=name, depth_idx=depth,
                                    depth_m=float(depth_grid[depth]),
                                    **dict(zip(ENCODER_TYPES, row.astype(float)))))
    return pd.DataFrame(records)


def select(context, device):
    """Fit the candidates on the OOF predictions, select one on S, and write the ensemble and the selection tables."""
    root = context.config.fixed.output_path
    oof = collect_oof(context, device)
    depth_grid = context.protocol['depth_grid']
    weights, support = fit_candidates(oof, depth_grid)
    selection = predict_final(context, 'S', device)
    selected, scores, predictions = select_candidate(selection, weights)
    fold_weights = leave_fold_out_weights(oof, depth_grid)
    train_samples = context.partition()[0]['train']
    input_ranges = {}
    for key in ('met_features', 'static_features', 'embedding'):
        values = np.vstack([s[key] for s in train_samples])
        input_ranges[key] = {'min': values.min(axis=0).tolist(), 'max': values.max(axis=0).tolist()}
    checkpoint = dict(
        selected_candidate=selected, encoder_types=ENCODER_TYPES,
        candidate_weights=weights, learned_weights=weights[selected],
        depth_grid=depth_grid,
        selection_scores=scores.to_dict('records'),
        input_ranges=input_ranges, input_range_scope='final_R_observation_gradient_samples',
    )
    for name, table in [('oof_predictions', oof), ('weight_support', support),
                        ('selection_scores', scores), ('selection_predictions', predictions),
                        ('fold_weights', fold_weights)]:
        write_csv_atomic(table, root / f'selection/{name}.csv')
    for name in ENSEMBLE_CANDIDATES:
        table = pd.DataFrame(weights[name], columns=ENCODER_TYPES)
        table.insert(0, 'depth_m', depth_grid)
        write_csv_atomic(table, root / f'selection/weights_{name}.csv')
    save_torch_atomic(checkpoint, root / 'ensemble_results/ensemble_model.pth')
    print(scores.to_string(index=False))
    print('Selected predictor:', selected)
