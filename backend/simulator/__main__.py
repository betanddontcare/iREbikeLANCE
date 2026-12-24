"""
The simulator from the command line:

    python -m simulator example > scenario.json                 a scenario to start from
    python -m simulator run scenario.json                       results with 95% confidence intervals
    python -m simulator compare one.json two.json               differences to the first scenario
    python -m simulator sweep scenario.json fleet.trucks 0 2 4  one setting with several values
    python -m simulator run scenario.json --report results.zip  also a report with tables and maps
    python -m simulator train settings.json --name "My agent"   train an agent
    python -m simulator agents                                  list trained agents
"""

import argparse
import json
import logging
import sys

from simulator.dataset import Dataset
from simulator.report import pack_report
from simulator.scenario import Laboratory, Scenario, default_scenario, sweep
from simulator.system import data_file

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


def add_scenario_commands(commands):
    commands.add_parser('example', help='print a scenario to start from')
    running = commands.add_parser('run', help='simulate one scenario')
    running.add_argument('scenario')
    comparing = commands.add_parser('compare', help='simulate several scenarios')
    comparing.add_argument('scenarios', nargs='+')
    sweeping = commands.add_parser('sweep', help='try several values of one setting')
    sweeping.add_argument('scenario')
    sweeping.add_argument('setting', help='for example fleet.trucks or bikes_scale')
    sweeping.add_argument('values', nargs='+', type=number_or_text)
    for parser in (running, comparing, sweeping):
        parser.add_argument('--report', metavar='FILE.zip', help='also save a report with tables and maps')


def add_agent_commands(commands):
    training = commands.add_parser('train', help='train an agent')
    training.add_argument('settings', nargs='?', help='JSON file with settings, also agent.json of another agent')
    training.add_argument('--name', help='name of the new agent')
    commands.add_parser('agents', help='list trained agents')


def simulate(options):
    laboratory = Laboratory(Dataset.load(options.data))
    if options.command == 'sweep':
        answers = sweep(laboratory, read_scenario(options.scenario), options.setting, options.values, options.repeats)
    else:
        paths = options.scenarios if options.command == 'compare' else [options.scenario]
        answers = laboratory.run_all([read_scenario(path) for path in paths], options.repeats)
    records = laboratory.records_for([answer.scenario for answer in answers])
    report(answers, records, steps=options.command == 'sweep')
    if options.report:
        with open(options.report, 'wb') as file:
            file.write(pack_report(answers, options.repeats, records).getvalue())


def train_agent(options):
    from simulator import agents  # only when needed, because it takes a few seconds
    dataset, settings = Dataset.load(options.data), {}
    if options.settings:
        with open(options.settings, encoding='utf-8') as file:
            settings = json.load(file)
    training = agents.training_from_dict({**agents.default_training(dataset), **settings.get('training', settings)})
    agent = agents.create(options.name or settings.get('name', 'Agent'), training)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s', datefmt='%H:%M:%S')
    folder = agents.folder_of(agent)
    if not agents.train_in_folder(folder, dataset):
        raise ValueError(f"The training failed; see {folder}")
    print(f"The agent is in {folder}. Use it in scenarios with: \"strategy\": \"agent\", \"agent\": \"{agent}\"")


def list_agents():
    from simulator import agents
    rows = []
    for agent in agents.list_agents():
        training, last = agent['training'], agent['tests'][-1] if agent['tests'] else None
        rows.append([
            agent['id'], agent['name'], agent['status'], training['approach'], training['algorithm'],
            f"{agent['steps']:,}", *(f"{last[name] * 100:.1f}" if last else '-' for name in ('agent', 'planner', 'rule'))
        ])
    print_table(['Agent', 'Name', 'Status', 'Approach', 'Algorithm', 'Decisions', 'Served in the test [%]', 'Planner [%]',
                 'Simple rule [%]'], rows)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog='python -m simulator', description='Simulate a bike-sharing system.')
    parser.add_argument('--data', default=data_file(), help='data set (default: SIMULATOR_DATA or Warsaw 2023)')
    parser.add_argument('--repeats', type=int, default=5, help='simulations of each scenario (default: 5)')
    commands = parser.add_subparsers(dest='command', required=True)
    add_scenario_commands(commands)
    add_agent_commands(commands)
    options = parser.parse_args(arguments)

    try:
        if options.command == 'example':
            print(json.dumps(default_scenario(Dataset.load(options.data)).to_dict(), indent=2))
        elif options.command == 'train':
            train_agent(options)
        elif options.command == 'agents':
            list_agents()
        else:
            simulate(options)
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
