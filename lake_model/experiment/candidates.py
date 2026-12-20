"""Fit the ensemble weights on the out-of-fold predictions of R and select one candidate on S."""

from itertools import combinations

import numpy as np
import pandas as pd

from lake_model.config import ENCODER_TYPES
from lake_model.experiment.protocol import SETTINGS


ENSEMBLE_CANDIDATES = ('uniform', 'global', 'depth_band', 'depthwise',
                       'shrunk_depthwise', 'inverse_mse')
CANDIDATES = (*ENCODER_TYPES, *ENSEMBLE_CANDIDATES)
PREDICTIONS = [f'pred_{enc}' for enc in ENCODER_TYPES]


def row_weights(rows):
    """Return row weights that give every lake object the same total weight; they sum to 1."""
    counts = rows.groupby('Hylak_id').Hylak_id.transform('size').to_numpy()
    weights = 1.0 / counts
    return weights / weights.sum()


def convex_weights(rows):
    """Return the encoder weights (>= 0, sum 1) with the lowest lake-weighted squared error on the rows.

    Each face of the simplex is solved as an equality-constrained least-squares problem; the best feasible one is kept.
    """
    x, y = rows[PREDICTIONS].to_numpy(float), rows.true_temp.to_numpy(float)
    if len(rows) == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Weight fitting requires finite, nonempty OOF rows')
    q = row_weights(rows)
    gram, target = x.T @ (q[:, None] * x), x.T @ (q * y)
    best, loss = np.ones(4) / 4, np.inf
    for count in range(1, 5):
        for active in combinations(range(4), count):
            ids = list(active)
            kkt = np.block([[gram[np.ix_(ids, ids)], np.ones((count, 1))],
                            [np.ones((1, count)), np.zeros((1, 1))]])
            solution = np.linalg.lstsq(kkt, np.r_[target[ids], 1.0], rcond=None)[0][:count]
            if solution.min() < -1e-8 or abs(solution.sum() - 1) > 1e-6:
                continue
            weights = np.zeros(4)
            weights[ids] = np.maximum(solution, 0)
            weights /= weights.sum()
            error = np.sum(q * (x @ weights - y) ** 2)
            if error < loss:
                best, loss = weights, error
    if not np.isfinite(loss):
        raise ValueError('No feasible convex weights')
    return best


def fit_candidates(oof, depth_grid):
    """Return {candidate: weights [depths, 4]} and the depth support; where support is low, all-depth weights apply."""
    n_depths = len(depth_grid)
    global_weights = convex_weights(oof)
    weights = {enc: np.tile(np.eye(4)[i], (n_depths, 1)) for i, enc in enumerate(ENCODER_TYPES)}
    weights.update({name: np.tile(global_weights, (n_depths, 1))
                    for name in ENSEMBLE_CANDIDATES if name != 'uniform'})
    weights['uniform'] = np.full((n_depths, 4), 0.25)
    bands = np.digitize(depth_grid, SETTINGS['depth_band_edges_m'][1:])
    supported = lambda rows: (len(rows) >= SETTINGS['minimum_weight_rows'] and
                              rows.Hylak_id.nunique() >= SETTINGS['minimum_weight_objects'])
    for band in np.unique(bands):
        depths = np.flatnonzero(bands == band)
        rows = oof[oof.depth_idx.isin(depths)]
        if supported(rows):
            weights['depth_band'][depths] = convex_weights(rows)
    all_errors = (oof[PREDICTIONS].to_numpy() - oof.true_temp.to_numpy()[:, None]) ** 2
    # All-depth inverse-MSE weights, used at layers with too little support; 1e-8 only guards against a zero MSE
    global_inverse = 1 / (row_weights(oof) @ all_errors + 1e-8)
    global_inverse /= global_inverse.sum()
    support = []
    for depth in range(n_depths):
        rows = oof[oof.depth_idx == depth]
        eligible = supported(rows)
        n_objects = rows.Hylak_id.nunique()
        alpha = n_objects / (n_objects + SETTINGS['shrinkage_pseudo_objects']) if eligible else 0.0
        inverse = global_inverse
        if eligible:
            weights['depthwise'][depth] = convex_weights(rows)
            errors = (rows[PREDICTIONS].to_numpy() - rows.true_temp.to_numpy()[:, None]) ** 2
            inverse = 1 / (row_weights(rows) @ errors + 1e-8)
            inverse /= inverse.sum()
        weights['inverse_mse'][depth] = inverse
        weights['shrunk_depthwise'][depth] = alpha * weights['depthwise'][depth] + (1-alpha) * global_weights
        support.append(dict(depth_idx=depth, depth_m=depth_grid[depth], n_objects=n_objects,
                            n_observations=len(rows), fitted=eligible, shrinkage_fraction=alpha))
    for value in weights.values():
        if not np.isfinite(value).all() or (value < 0).any() or not np.allclose(value.sum(axis=1), 1):
            raise ValueError('Invalid candidate weights')
    return weights, pd.DataFrame(support)


def apply_candidates(rows, weights):
    """Return a copy of rows with pred_<name>: the weighted sum of the encoder predictions at each row's depth."""
    result = rows.copy()
    x = rows[PREDICTIONS].to_numpy()
    depths = rows.depth_idx.to_numpy(int)
    for name, value in weights.items():
        result[f'pred_{name}'] = (x * value[depths]).sum(axis=1)
    return result


def select_candidate(rows, weights):
    """Score every candidate on rows (S); return the selected ensemble, the score table and the scored rows."""
    scored = apply_candidates(rows, weights)
    records = []
    for order, name in enumerate(CANDIDATES):
        error = (scored[f'pred_{name}'] - scored.true_temp) ** 2
        score = float(np.sqrt(error.groupby(scored.Hylak_id).mean().mean()))
        records.append(dict(candidate=name, object_weighted_rmse=score,
                            pooled_rmse=float(np.sqrt(error.mean())),
                            selection_eligible=name in ENSEMBLE_CANDIDATES, candidate_order=order))
    table = pd.DataFrame(records)
    selected = minimum_ensemble(table.to_dict('records'))
    table['selected'] = table.candidate == selected
    return selected, table, scored


def minimum_ensemble(scores):
    """Return the ensemble candidate with the lowest lake-weighted RMSE; ties go to the first in CANDIDATES."""
    eligible = [row for row in scores if row['selection_eligible']]
    return min(eligible, key=lambda row: (row['object_weighted_rmse'], row['candidate_order']))['candidate']
