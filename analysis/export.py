"""Compute every table and number of the paper from the row-level outputs of one run.

    python -m analysis.export RUN --out OUT [--base DIR] [--observations FILE]

Writes OUT/table_*.csv and OUT/paper_numbers.json, and nothing outside OUT.
"""

import argparse
from pathlib import Path

from analysis import (ensemble, extremes, intervals, population, pretraining, product, robustness,
                      shap_correlation)
from analysis.common import UNDEFINED, Context
from lake_model.config import Config
from lake_model.experiment.workflow import STATUS, STEPS, completed_steps

SCRIPTS = (population, ensemble, robustness, pretraining, intervals, extremes, shap_correlation, product)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m analysis.export',
                                     description='Write the paper tables and paper_numbers.json of one run.')
    parser.add_argument('run', type=Path, help='run folder')
    parser.add_argument('--out', type=Path, required=True, help='output folder; must not exist or be empty')
    parser.add_argument('--base', type=Path,
                        help='folder with lake_metadata.csv and lake_temperature_observations.csv '
                             '(default: Config().fixed.base_path)')
    parser.add_argument('--observations', type=Path,
                        help='observations_filtered.csv (default: Config().fixed.observations_path)')
    args = parser.parse_args(argv)
    if args.base is None or args.observations is None:
        paths = Config().fixed
        args.base = args.base or Path(paths.base_path)
        args.observations = args.observations or Path(paths.observations_path)
    if not args.run.is_dir():
        parser.error(f'run folder not found: {args.run}')
    if (args.run / STATUS).exists() and completed_steps(args.run) != STEPS:
        parser.error(f'{args.run / STATUS} does not list every workflow command as finished')
    if args.out.exists() and not (args.out.is_dir() and not any(args.out.iterdir())):
        parser.error(f'--out must not exist or must be empty: {args.out}')
    args.out.mkdir(exist_ok=True)

    context = Context(args.run, args.base, args.observations, args.out)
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
