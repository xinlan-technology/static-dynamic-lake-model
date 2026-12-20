"""Read selected GLM profiles without materializing every state's temperatures."""

from contextlib import contextmanager

import numpy as np


DEPTH_TOLERANCE = 1e-8


def validate_depth_grids(states):
    """Return the longest depth grid (the first in state order if several are longest).

    Every state's grid must be finite, non-negative and strictly increasing, and equal the leading part of the
    longest grid within 1e-8.
    """
    grids = {state: np.asarray(info['depths']) for state, info in states.items()}
    reference = max(grids.values(), key=len)
    for state, grid in grids.items():
        if (grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
                or (grid < 0).any() or (np.diff(grid) <= 0).any()
                or not np.allclose(grid, reference[:len(grid)],
                                   rtol=0, atol=DEPTH_TOLERANCE)):
            raise ValueError(
                f'{state}: GLM depth coordinates do not match the shared increasing grid'
            )
    return reference.copy()


@contextmanager
def open_glm_temperature(state_data):
    """Yield one state's temperature array as [depth, site, time] while its file is open."""
    import xarray as xr
    with xr.open_dataset(state_data['path']) as dataset:
        yield dataset['temp'].transpose('depth', state_data['site_dimension'], 'time')


def read_profile_requests(temperature, state_data, requests):
    """Return {site index: temperatures [n_depths, n_dates]} for the requested dates.

    requests: {site index: positions in state_data['times']}. Values outside [-10, 50] degC are NaN.
    """
    site_dim = state_data['site_dimension']
    n_depths = state_data['n_depths']
    # Days per read block: at most one file chunk (32 if unknown) and 32 MiB over all sites, but at least 1
    chunk_days = temperature.encoding.get('preferred_chunks', {}).get('time', 32)
    bytes_per_day = n_depths * temperature.sizes[site_dim] * temperature.dtype.itemsize
    block_days = max(1, min(int(chunk_days), (32 * 1024 ** 2) // bytes_per_day))
    output = {site: np.empty((n_depths, len(indices)), dtype=temperature.dtype)
              for site, indices in requests.items()}
    blocks = {}
    for site, indices in requests.items():
        raw_indices = np.asarray(state_data['time_indices'])[indices]
        for column, raw_index in enumerate(raw_indices):
            start = int(raw_index) // block_days * block_days
            blocks.setdefault(start, []).append((site, column, int(raw_index) - start))
    for start, entries in sorted(blocks.items()):
        sites, columns, offsets = np.asarray(entries).T
        first, last = int(sites.min()), int(sites.max())
        # One sliced read per block, then indexing in memory; fancy indexing of sites and dates in the
        # file would decompress the same HDF5 chunks repeatedly
        block = temperature.isel({
            'depth': slice(0, n_depths), site_dim: slice(first, last + 1),
            'time': slice(start, start + block_days),
        }).values
        values = block[:, sites - first, offsets]
        # Values outside [-10, 50] degC are treated as missing
        values = np.where((values >= -10) & (values <= 50), values, np.nan)
        for site in np.unique(sites):
            selected = sites == site
            output[int(site)][:, columns[selected]] = values[:, selected]
    return output
