"""Run the six modules of the workflow in order, stopping at the first failure.

workflow_status.json in the run folder lists the finished commands; every command updates it through step().
"""

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
import time

from lake_model.config import Config
from lake_model.io_utils import write_json_atomic


STAGES = (
    ('Object roles and hyperparameter searches: 4 x 50 trials', (
        ('lake_model.experiment.run', 'prepare'), ('lake_model.experiment.run', 'search'))),
    ('Five-fold OOF and final R models: 24 fits', (
        ('lake_model.experiment.run', 'oof'), ('lake_model.experiment.run', 'final'))),
    ('Selection on S and the six-rate experiment: 20 additional fits', (
        ('lake_model.experiment.run', 'select'), ('lake_model.experiment.run', 'sampling'))),
    ('C calibration, T evaluation and sampling-rate predictions', (('lake_model.experiment.run', 'evaluate'),)),
    ('SHAP and interpretation figures', (
        ('lake_model.interpretability.analysis',), ('lake_model.interpretability.plotting',))),
    ('Temperature products, intervals and maps', (
        ('lake_model.simulation.pipeline',), ('lake_model.simulation.plotting',),
        ('lake_model.visualization.study_area',))),
)
STEPS = [' '.join(command) for _, commands in STAGES for command in commands]
STATUS = 'workflow_status.json'


def completed_steps(root):
    """Return the finished commands of a run folder: the first entries of STEPS, none for an empty folder."""
    root = Path(root)
    path = root / STATUS
    if path.exists():
        done = json.loads(path.read_text())['completed']
    elif root.is_dir() and any(not item.name.startswith('.') for item in root.iterdir()):
        raise FileExistsError(f'{root} holds files but no {STATUS}: it is not a folder of this workflow, '
                              'or its status file is missing')
    else:
        done = []
    if done != STEPS[:len(done)]:
        raise ValueError(f'{path} does not list the first workflow commands in order')
    return done


@contextmanager
def step(root):
    """Run one command: earlier ones must be finished, later ones become unfinished, and it is listed when it ends."""
    name = ' '.join([sys.modules['__main__'].__spec__.name, *sys.argv[1:]])
    if name not in STEPS:
        raise ValueError(f'"{name}" is not a workflow command')
    position, path, done = STEPS.index(name), Path(root) / STATUS, len(completed_steps(root))
    if done < position:
        raise RuntimeError(f'Finish "{STEPS[done]}" before "{name}"')
    write_json_atomic({'completed': STEPS[:position]}, path)
    yield
    write_json_atomic({'completed': STEPS[:position + 1]}, path)


def run_command(command, logs):
    """Run one command as a child process, copying its output to the console and a log file."""
    label = '-'.join(command).replace('.', '_')
    log = logs / f'{time.time_ns()}-{label}.log'
    started = time.monotonic()
    print(f'Running: {" ".join(command)}\nLog: {log}', flush=True)
    with log.open('w', encoding='utf-8') as handle:
        process = subprocess.Popen(
            [sys.executable, '-u', '-m', *command], cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
            errors='replace', bufsize=1,
        )
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                handle.write(line)
                handle.flush()
            returncode = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            process.stdout.close()
    if returncode:
        raise RuntimeError(f'Command failed (exit {returncode}); workflow stopped. Read {log}')
    print(f'Completed in {(time.monotonic() - started) / 3600:.2f} hours.', flush=True)


def environment():
    """Return the versions of Python, the packages, CUDA and cuDNN, and the GPU and CPU models of this session."""
    # torch is queried in a child process, so this process holds no GPU memory while the commands run
    probe = ('import json, torch; print(json.dumps(dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available()'
             ' else None, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())))')
    devices = subprocess.run([sys.executable, '-c', probe], stdout=subprocess.PIPE, text=True, check=True).stdout
    cpuinfo = Path('/proc/cpuinfo')
    cpu = re.search(r'model name\s*:\s*(.+)', cpuinfo.read_text()) if cpuinfo.is_file() else None
    return dict(
        python=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in
                  ('torch', 'numpy', 'pandas', 'optuna', 'xarray', 'netCDF4', 'geopandas', 'matplotlib', 'tqdm')},
        **json.loads(devices.splitlines()[-1]), cpu=cpu.group(1) if cpu else platform.processor())


def run_workflow(config, start_at):
    """Run the modules from start_at on, each command in its own process."""
    root = config.fixed.output_path
    write_json_atomic({'completed': completed_steps(root)}, root / STATUS)
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    write_json_atomic(environment(), logs / f'environment-{time.time_ns()}.json', indent=2)
    started = time.monotonic()
    for number, (title, commands) in enumerate(STAGES, start=1):
        if number < start_at:
            continue
        print(f'\nModule {number}/6: {title}', flush=True)
        for command in commands:
            run_command(command, logs)
    print(f'\nModules {start_at}-6 completed in {(time.monotonic() - started) / 3600:.2f} hours.'
          f'\nResults: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-at', type=int, choices=range(1, 7), default=1,
                        help='Restart at a module after its prerequisites have completed (default: 1)')
    args = parser.parse_args()
    run_workflow(Config(), args.start_at)


if __name__ == '__main__':
    main()
