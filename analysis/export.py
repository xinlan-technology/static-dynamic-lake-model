"""Compute every table and number of the paper from the row-level outputs of one run.

    python -m analysis.export RUN --out OUT [--base DIR] [--observations FILE] [--hydrolakes FILE]

Writes OUT/table_*.csv and OUT/paper_numbers.json, and nothing outside OUT.
"""

import argparse
import json
from pathlib import Path

from analysis import (ensemble, extremes, intervals, population, pretraining, product, robustness, search,
                      sensitivity, shap_correlation)
from analysis.common import UNDEFINED, Context
from lake_model.config import Config
from lake_model.experiment.workflow import RECORD, RESULTS, STATUS, STEPS, code_hash, completed_steps, file_hash
from lake_model.sensitivity import FOLDER

SCRIPTS = (population, ensemble, robustness, pretraining, intervals, extremes, shap_correlation, product, search,
           sensitivity)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m analysis.export',
                                     description='Write the paper tables and paper_numbers.json of one run.')
    parser.add_argument('run', type=Path, help='finished run folder of the workflow')
    parser.add_argument('--out', type=Path, required=True,
                        help='folder for the tables and paper_numbers.json, outside the run folder; it must not exist '
                             'or must be empty')
    parser.add_argument('--base', type=Path,
                        help='folder with lake_metadata.csv and lake_temperature_observations.csv '
                             '(default: Config().fixed.base_path)')
    parser.add_argument('--observations', type=Path,
                        help='observations_filtered.csv (default: Config().fixed.observations_path)')
    parser.add_argument('--hydrolakes', type=Path,
                        help='lakes_matched_hydrolakes.csv (default: Config().fixed.hydrolakes_path)')
    args = parser.parse_args(argv)
    if args.base is None or args.observations is None or args.hydrolakes is None:
        paths = Config().fixed
        args.base = args.base or Path(paths.base_path)
        args.observations = args.observations or Path(paths.observations_path)
        args.hydrolakes = args.hydrolakes or Path(paths.hydrolakes_path)
    if not args.run.is_dir():
        parser.error(f'run folder not found: {args.run}')
    try:
        finished = completed_steps(args.run) == STEPS
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not finished:
        parser.error(f'{args.run / STATUS} does not list every workflow command as finished')
    if not args.hydrolakes.is_file():
        parser.error(f'HydroLAKES file not found: {args.hydrolakes}')
    inputs = {'observations': args.observations, 'hydrolakes': args.hydrolakes,
              'lake_metadata': args.base / 'lake_metadata.csv'}
    # The code and inputs of the run, and the results of modules 1 to 6 that module 7 read, as recorded at their start
    for record, key, paths in ((args.run / RECORD, 'inputs', inputs),
                               (args.run / FOLDER / RECORD, 'results', {name: args.run / name for name in RESULTS})):
        if not record.is_file():
            parser.error(f'{record} not found')
        stored = json.loads(record.read_text())
        differ = [str(path) for name, path in paths.items()
                  if not path.is_file() or file_hash(path) != stored[key][name]]
        if key == 'inputs' and stored['code'] != code_hash():
            differ.append('the code of lake_model/')
        if differ:
            parser.error(f'missing or not as recorded in {record}: {", ".join(differ)}')
    if args.out.resolve().is_relative_to(args.run.resolve()):
        parser.error('--out must not be inside the run folder')
    if args.out.exists() and not (args.out.is_dir() and not any(args.out.iterdir())):
        parser.error(f'--out must not exist or must be empty: {args.out}')
    if not args.out.parent.is_dir():
        parser.error(f'the folder that should hold --out does not exist: {args.out.parent}')
    args.out.mkdir(exist_ok=True)

    context = Context(args.run, args.base, args.observations, args.out, hydrolakes=args.hydrolakes)
    for script in SCRIPTS:
        context.numbers.script = script.__name__.rsplit('.', 1)[-1] + '.py'
        script.run(context)
    context.numbers.to_json(args.out / 'paper_numbers.json')
    tables = len(list(args.out.glob('table_*.csv')))
    print(f'Wrote {tables} tables and {len(context.numbers.entries)} numbers to {args.out}')
    undefined = sorted(id for id, entry in context.numbers.entries.items() if entry['value'] is None)
    if undefined:
        print(f'Undefined numbers (value null, text {UNDEFINED}):', ', '.join(undefined))


if __name__ == '__main__':
    main()
