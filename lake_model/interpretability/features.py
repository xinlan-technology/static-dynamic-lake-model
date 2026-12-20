"""Feature names, SHAP depths, the eight physics-based feature groups and the masked mean |SHAP|."""

from collections import OrderedDict

import numpy as np

from lake_model.data.loading import HYDROLAKES_FEATURES
from lake_model.data.preprocessing import MET_FEATURES

# 84 input features: 13 static, 7 meteorological (30 days each), 64 embedding
STATIC_FEATURES = HYDROLAKES_FEATURES
EMBED_FEATURES = [f'Embed-{i + 1:02d}' for i in range(64)]
ALL_FEATURES = STATIC_FEATURES + MET_FEATURES + EMBED_FEATURES

# SHAP depths and their indices in the 47-layer grid (0-10 m at 0.5 m, 10-20 m at 1 m, 20-40 m at 2 m, 40-70 m at 5 m)
DEPTH_LABELS = ['0.0m', '0.5m', '1.0m', '2.0m', '3.0m', '5.0m', '7.0m', '10.0m', '15.0m', '20.0m', '30.0m']
DEPTH_INDICES = [0, 1, 2, 4, 6, 10, 14, 20, 25, 30, 35]

# 8 groups: indices into STATIC_FEATURES, MET_FEATURES or the 64 embedding dimensions
PHYSICS_GROUPS = OrderedDict([
    ('Lake Morphometry',     {'static_idx': [1, 2, 4, 5]}),    # Lake_area, Shore_len, Vol_total, Depth_avg
    ('Shore Development',    {'static_idx': [0, 3]}),           # Lake_type, Shore_dev
    ('Watershed & Flow',     {'static_idx': [6, 10, 7]}),       # Dis_avg, Wshd_area, Res_time
    ('Location & Terrain',   {'static_idx': [8, 9, 11, 12]}),   # Elevation, Slope_100, Pour_long, Pour_lat
    ('Thermal Forcing',      {'met_var': [0, 1, 2]}),           # ShortWave, LongWave, AirTemp
    ('Wind Mixing',          {'met_var': [4]}),                 # WindSpeed
    ('Atmospheric Moisture', {'met_var': [3, 5, 6]}),           # RelHum, Rain, Snow
    ('Satellite Embedding',  {'embed_idx': list(range(64))}),
])
GROUP_NAMES = list(PHYSICS_GROUPS)


def masked_mean_abs(values, mask):
    """Return the mean |values| [samples, groups, 11 depths] over the samples observed at each depth: [groups, 11].

    mask: [samples, 47], True where observed. A depth without observations gives 0.
    """
    valid = mask[:, DEPTH_INDICES]
    return (
        np.abs(values * valid[:, None, :]).sum(axis=0)
        / np.maximum(valid.sum(axis=0), 1)
    )
