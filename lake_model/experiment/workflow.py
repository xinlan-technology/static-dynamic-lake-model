"""Run the seven modules of the workflow in order, stopping at the first failure.

The run folder is LAKE_OUTPUT_PATH (default: output_path in lake_model/config.py). Its workflow_status.json lists
the commands of the workflow and the finished ones; each command updates it when it starts and when it finishes
without an error. run_record.json (modules 1 to 6) and sensitivity/run_record.json (module 7) keep the GPU, the
versions and the SHA-256 of the code and of the observation, HydroLAKES, metadata and embedding files of the first
start; the record of module 7 also keeps the SHA-256 of the results of modules 1 to 6 that it reads (RESULTS). Every
command stops if its start differs from the record.
"""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
import time

from lake_model.config import Config, ENCODER_TYPES
from lake_model.io_utils import write_json_atomic
from lake_model.sensitivity import FOLDER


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
    ('Sensitivity analyses (SHAP groupings, fits with and without the embedding): 8 fits', (
        ('lake_model.sensitivity.groupings',), ('lake_model.sensitivity.embedding', 'with_embedding'),
        ('lake_model.sensitivity.embedding', 'without_embedding'), ('lake_model.sensitivity.embedding', 'predict'))),
)
STEPS = [' '.join(command) for _, commands in STAGES for command in commands]
STATUS = 'workflow_status.json'
RECORD = 'run_record.json'
MODULE_7 = len(STEPS) - len(STAGES[-1][1])  # position of the first command of module 7 in STEPS
# Results of modules 1 to 6 read by module 7
RESULTS = ('protocol.json', 'ensemble_results/ensemble_model.pth', 'shap_analysis/correlation_features.csv',
           'sampling/predictions_S_010.csv', 'sampling/predictions_T_010.csv',
           *(path for encoder in ENCODER_TYPES for path in (
               f'search/{encoder}/best_params.json', f'model_{encoder}.pth',
               f'shap_analysis/shap_grouped_samples_{encoder}.npz')))


def completed_steps(root):
    """Return the finished commands of a run folder: the first entries of STEPS, none for an empty folder."""
    root = Path(root)
    path = root / STATUS
    if path.exists():
        status = json.loads(path.read_text())
        if status.get('steps') != STEPS:
            raise ValueError(f'{path} was written by another version of the workflow; use a new run folder')
        done = status['completed']
    elif root.is_dir() and any(not item.name.startswith('.') for item in root.iterdir()):
        raise FileExistsError(f'{root} holds files but no {STATUS}: it is not a folder of this workflow, '
                              'or its status file is missing')
    else:
        done = []
    if done != STEPS[:len(done)]:
        raise ValueError(f'{path} does not list the first workflow commands in order')
    return done


def write_status(root, done):
    """Write workflow_status.json: the commands of the workflow and the finished ones."""
    write_json_atomic({'steps': STEPS, 'completed': done}, Path(root) / STATUS)


@contextmanager
def step(config):
    """Run one command: earlier ones must be finished and its start must match the run record (check_start); later
    ones become unfinished, and it is listed if it succeeds."""
    root = config.fixed.output_path
    spec = sys.modules['__main__'].__spec__
    if spec is None:
        raise RuntimeError('Run the workflow commands as modules: python -m <module>')
    name = ' '.join([spec.name, *sys.argv[1:]])
    if name not in STEPS:
        raise ValueError(f'"{name}" is not a workflow command')
    position, done = STEPS.index(name), len(completed_steps(root))
    if done < position:
        raise RuntimeError(f'Finish "{STEPS[done]}" before "{name}"')
    first = check_start(config, position, environment())
    write_status(root, STEPS[:position])
    if first:
        write_json_atomic(first[1], first[0], indent=2)
    yield
    write_status(root, STEPS[:position + 1])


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
        raise RuntimeError(f'Command failed (exit {returncode}). Read {log}')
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


def file_hash(path):
    """SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    """SHA-256 of the code of lake_model/."""
    package, code = Path(__file__).resolve().parents[1], hashlib.sha256()
    for path in sorted(package.rglob('*.py')):
        name = path.relative_to(package).as_posix()
        if not any(part.startswith('.') for part in name.split('/')):
            code.update(name.encode() + b'\0' + path.read_bytes() + b'\0')
    return code.hexdigest()


def run_record(config, versions):
    """The GPU, CUDA, cuDNN and package versions of environment(), and the SHA-256 of the code of lake_model/ and of
    the observation, HydroLAKES, metadata and embedding files; the GLM and weather files are not hashed."""
    fixed = config.fixed
    inputs = {'observations': fixed.observations_path, 'hydrolakes': fixed.hydrolakes_path,
              'lake_metadata': fixed.base_path / 'lake_metadata.csv'}
    inputs.update({f'embeddings_{year}': fixed.embedding_path / f'lake_embeddings_{year}.csv'
                   for year in range(2017, 2022)})
    return dict(gpu=versions['gpu'], cuda=versions['cuda'], cudnn=versions['cudnn'], packages=versions['packages'],
                code=code_hash(), inputs={key: file_hash(path) for key, path in inputs.items()})


def check_start(config, position, versions):
    """Stop if a start of the command at position in STEPS differs from the first start of its modules (1 to 6, or 7),
    or if their record is missing although they have run. Return the path and the record to write at a first start,
    otherwise None."""
    root = config.fixed.output_path
    record = run_record(config, versions)
    if position < MODULE_7:
        path, kept = root / RECORD, (STATUS, 'logs')
        same, fix = 'GPU, versions, code and inputs', 'use a new run folder'
    else:
        main = root / RECORD
        if not main.is_file():
            raise RuntimeError(f'Module 7 needs {main}, the record of modules 1 to 6')
        changed = [key for key in ('code', 'inputs') if json.loads(main.read_text())[key] != record[key]]
        if changed:
            raise RuntimeError(f'Module 7 needs the code and inputs of modules 1 to 6 ({main}); this start differs '
                               f'in: {", ".join(changed)}.')
        record['results'] = {name: file_hash(root / name) for name in RESULTS}
        path, kept = root / FOLDER / RECORD, ()
        same = 'GPU, versions, code, inputs and results of modules 1 to 6'
        fix = f'delete {path.parent} and run module 7 again'
    if path.is_file():
        stored = json.loads(path.read_text())
        changed = [key for key in {**record, **stored} if stored.get(key) != record.get(key)]
        if changed:
            raise RuntimeError(f'This start differs from the first start ({path}) in: {", ".join(changed)}. Resume '
                               f'with the same {same}, or {fix}.')
        return None
    folder = path.parent
    if position not in (0, MODULE_7) or folder.is_dir() and any(
            not item.name.startswith('.') and item.name not in kept for item in folder.iterdir()):
        raise RuntimeError(f'{path} is missing, but the commands it covers have run: {fix}.')
    return path, record


def run_workflow(config, start_at, end_at=len(STAGES)):
    """Run the modules from start_at to end_at, each command in its own process; the earlier modules must be
    finished."""
    root = config.fixed.output_path
    done = completed_steps(root)
    first = sum(len(commands) for _, commands in STAGES[:start_at - 1])
    if len(done) < first:
        raise RuntimeError(f'{root} lists {len(done)} of the {first} commands of the modules before module {start_at} '
                           'as finished; start at the first module that is not finished')
    if start_at < len(STAGES) <= end_at and (root / FOLDER / RECORD).exists():
        raise RuntimeError(f'Module 7 has started with the present results of modules 1 to 6: delete {root / FOLDER} '
                           f'to run modules {start_at} to 7')
    versions = environment()
    check_start(config, first, versions)  # stop before any change if this start differs from the first one
    write_status(root, done)
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    write_json_atomic(versions, logs / f'environment-{time.time_ns()}.json', indent=2)
    started = time.monotonic()
    for number, (title, commands) in enumerate(STAGES, start=1):
        if not start_at <= number <= end_at:
            continue
        print(f'\nModule {number}/{len(STAGES)}: {title}', flush=True)
        for command in commands:
            run_command(command, logs)
    print(f'\nModules {start_at}-{end_at} completed in {(time.monotonic() - started) / 3600:.2f} hours.'
          f'\nRun folder: {root}', flush=True)


def main():
    parser = argparse.ArgumentParser(prog='python -m lake_model.experiment.workflow', description=__doc__)
    parser.add_argument('--start-at', type=int, choices=range(1, len(STAGES) + 1), default=1,
                        help='first module to run; all earlier modules must be finished (default: 1)')
    parser.add_argument('--end-at', type=int, choices=range(1, len(STAGES) + 1), default=len(STAGES),
                        help=f'last module to run (default: {len(STAGES)})')
    args = parser.parse_args()
    if args.start_at > args.end_at:
        parser.error('--start-at must not be greater than --end-at')
    run_workflow(Config(), args.start_at, args.end_at)


if __name__ == '__main__':
    main()
