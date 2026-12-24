"""
Scenarios from the command line:

    python -m simulator example > scenario.json                 a scenario to start from
    python -m simulator run scenario.json                       results with 95% confidence intervals
    python -m simulator compare one.json two.json               differences to the first scenario
    python -m simulator sweep scenario.json fleet.trucks 0 2 4  one setting with several values
"""

import argparse
import json
import sys

from simulator.dataset import Dataset
from simulator.scenario import Laboratory, Scenario, sweep
from simulator.warsaw import WARSAW_FILE

# Name in the results, title, factor and digits
COLUMNS = (
    ('served_share', 'People served [%]', 100, 1), ('served_a_day', 'Served a day', 1, 0),
    ('empty_share', 'Time without bikes [%]', 100, 1), ('relocated_a_day', 'Bikes moved a day', 1, 0),
    ('truck_km_a_day', 'Truck km a day', 1, 0), ('cost_a_day', 'Cost a day', 1, 0)
)


def cell(value, factor, digits, sign=''):
    mean, margin = value
    if mean is None:
        return '-'
    text = f'{mean * factor:{sign},.{digits}f}'
    return text if margin is None else f'{text} ± {margin * factor:,.{digits}f}'


def print_table(header, rows):
    print('| ' + ' | '.join(header) + ' |')
    print('| ' + ' | '.join('---' for _ in header) + ' |')
    for row in rows:
        print('| ' + ' | '.join(row) + ' |')


def report(answers, records=None, steps=False):
    """Results of all scenarios, and differences to the first one. In a sweep (steps) also to the previous one."""
    rows = [[answer.scenario.name] + [cell(answer.table()[name], factor, digits) for name, _, factor, digits in COLUMNS]
            for answer in answers]
    if records:
        rows.append(['What really happened (served: estimate)', f"{records['served_share'] * 100:.1f}",
                     f"{records['rentals_a_day']:,.0f}", f"{records['empty_share'] * 100:.1f}",
                     f"{records['relocated_a_day']:,.0f}", '-', '-'])
    print_table(['Scenario'] + [title for _, title, _, _ in COLUMNS], rows)
    if len(answers) > 1:
        print(f"\nDifferences to '{answers[0].scenario.name}':\n")
        rows = []
        for previous, answer in zip(answers, answers[1:]):
            difference = answer.against(answers[0])
            row = [answer.scenario.name] + [
                cell(difference[name], factor, digits, '+') for name, _, factor, digits in COLUMNS
            ] + [cell(difference['cost_of_a_trip'], 1, 2)]
            rows.append(row + ([cell(answer.against(previous)['cost_of_a_trip'], 1, 2)] if steps else []))
        header = ['Scenario'] + [title for _, title, _, _ in COLUMNS] + ['Cost of one more trip']
        print_table(header + (['The same, against the previous row'] if steps else []), rows)


def read_scenario(path):
    with open(path, encoding='utf-8') as file:
        return Scenario.from_dict(json.load(file))


def number_or_text(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main(arguments=None):
    parser = argparse.ArgumentParser(prog='python -m simulator', description='Simulate a bike-sharing system.')
    parser.add_argument('--data', default=WARSAW_FILE, help='data set (default: Warsaw 2023)')
    parser.add_argument('--repeats', type=int, default=5, help='simulations of each scenario (default: 5)')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('example', help='print a scenario to start from')
    commands.add_parser('run', help='simulate one scenario').add_argument('scenario')
    commands.add_parser('compare', help='simulate several scenarios').add_argument('scenarios', nargs='+')
    sweeping = commands.add_parser('sweep', help='try several values of one setting')
    sweeping.add_argument('scenario')
    sweeping.add_argument('setting', help='for example fleet.trucks or bikes_scale')
    sweeping.add_argument('values', nargs='+', type=number_or_text)
    options = parser.parse_args(arguments)

    if options.command == 'example':
        print(json.dumps(Scenario(name='My scenario').to_dict(), indent=2))
        return 0
    try:
        laboratory = Laboratory(Dataset.load(options.data))
        if options.command == 'run':
            scenario = read_scenario(options.scenario)
            report([laboratory.run(scenario, options.repeats)], laboratory.records(scenario.start, scenario.days))
        elif options.command == 'compare':
            report(laboratory.run_all([read_scenario(path) for path in options.scenarios], options.repeats))
        else:
            answers = sweep(
                laboratory, read_scenario(options.scenario), options.setting, options.values, options.repeats
            )
            report(answers, steps=True)
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
