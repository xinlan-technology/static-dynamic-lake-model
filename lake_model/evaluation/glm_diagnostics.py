"""GLM temperatures matched to the observed T rows."""

import numpy as np
import pandas as pd

from lake_model.data.glm import DEPTH_TOLERANCE, open_glm_temperature, read_profile_requests


def align_glm_predictions(predictions, glm_data):
    """Add glm_temp: the GLM temperature at each row's waterbody, date and depth (within DEPTH_TOLERANCE).

    Rows without a valid GLM temperature keep NaN; glm_match_status gives the reason.
    """
    result = predictions.copy()
    dates = pd.to_datetime(result['date'])
    result['glm_temp'] = np.nan
    result['glm_match_status'] = 'missing_lake'
    lake_rows = {str(site): group.index for site, group in result.groupby('site_id', sort=False)}
    seen = set()
    for info in glm_data.values():
        sites = {str(site): index for index, site in enumerate(info['site_ids'])}
        relevant = set(lake_rows).intersection(sites)
        if seen.intersection(relevant):
            raise ValueError('A test lake occurs in multiple GLM state files')
        seen.update(relevant)
        if not relevant:
            continue
        requests, matches = {}, {}
        for site in sorted(relevant):
            rows = lake_rows[site]
            time_indices = pd.DatetimeIndex(info['times']).get_indexer(dates.loc[rows])
            physical = result.loc[rows, 'depth_value'].to_numpy(float)
            distances = np.abs(physical[:, None] - np.asarray(info['depths'])[None, :])
            depth_indices = distances.argmin(axis=1)
            depth_matches = distances[np.arange(len(rows)), depth_indices] <= DEPTH_TOLERANCE
            result.loc[rows, 'glm_match_status'] = 'missing_date'
            result.loc[rows[time_indices >= 0], 'glm_match_status'] = 'missing_depth'
            valid = (time_indices >= 0) & depth_matches
            if valid.any():
                unique_times, inverse = np.unique(time_indices[valid], return_inverse=True)
                requests[sites[site]] = unique_times
                matches[sites[site]] = rows[valid], depth_indices[valid], inverse
        with open_glm_temperature(info) as temperature:
            profiles = read_profile_requests(temperature, info, requests)
        for site_index, (rows, depths, columns) in matches.items():
            values = profiles[site_index][depths, columns]
            result.loc[rows, 'glm_temp'] = values
            result.loc[rows, 'glm_match_status'] = np.where(
                np.isfinite(values), 'matched', 'invalid_glm_temperature',
            )
    return result
