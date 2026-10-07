"""Atomic file writers and console section headers."""

import json
from pathlib import Path
import uuid

import numpy as np


def replace_atomic(write, path):
    """Call write(temporary_path) on a unique sibling, then replace path.

    An interrupted save never leaves a truncated target; a killed process may
    leave the hidden temporary file.
    """
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary_path = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        write(temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json_atomic(value, path, **dump_options):
    """Write json.dumps(value, **dump_options) and a trailing newline."""
    text = json.dumps(value, **dump_options) + '\n'
    replace_atomic(lambda temporary: temporary.write_text(text, encoding='utf-8'), path)


def write_csv_atomic(table, path, index=False):
    """Write a DataFrame with DataFrame.to_csv."""
    replace_atomic(lambda temporary: table.to_csv(temporary, index=index), path)


def _write_binary(save, path):
    """Save through an open handle, so no extension is appended to the temporary name."""
    def write(temporary):
        with temporary.open('wb') as file:
            save(file)
    replace_atomic(write, path)


def write_npy_atomic(array, path):
    """Write one array with np.save."""
    _write_binary(lambda file: np.save(file, array), path)


def write_npz_atomic(path, **arrays):
    """Write named arrays with np.savez_compressed."""
    _write_binary(lambda file: np.savez_compressed(file, **arrays), path)


def save_torch_atomic(value, path):
    """Write a torch.save archive; its internal name does not depend on the temporary name."""
    import torch
    _write_binary(lambda file: torch.save(value, file), path)


def print_banner(title):
    """Print a console section header."""
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
