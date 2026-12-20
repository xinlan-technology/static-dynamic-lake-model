"""Deterministic nested sampling utilities."""

import hashlib
import math

import numpy as np


def _namespace_seed(seed, namespace):
    """Derive a stable local seed without using Python's randomized hash."""
    identity = "\x1f".join([str(int(seed)), *(str(value) for value in namespace)])
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def deterministic_prefix_indices(n_items, rate, seed, *namespace):
    """Return, sorted, the first max(1, floor(n_items * rate)) entries of a permutation of range(n_items).

    The permutation is seeded by seed and namespace and does not depend on rate, so a smaller rate gives
    a subset of a larger one.
    """
    if n_items == 0:
        return np.empty(0, dtype=np.int64)

    n_selected = max(1, int(math.floor(n_items * rate)))
    local_seed = _namespace_seed(seed, namespace)
    permutation = np.random.default_rng(local_seed).permutation(n_items)
    return np.sort(permutation[:n_selected].astype(np.int64, copy=False))
