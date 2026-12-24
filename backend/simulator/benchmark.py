"""
Comparison of all strategies in months that neither the demand model nor the agents have seen.

    python -m simulator.benchmark

writes docs/BENCHMARK.md. The agents come from backend/data/agents.
"""

import argparse
import logging
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from simulator.agents import describe
from simulator.dataset import Dataset
from simulator.report import number
from simulator.scenario import Laboratory, Scenario
from simulator.simulation import Fleet
from simulator.strategies import Planner, memory_for
from simulator.validation import DOCS_DIR
from simulator.warsaw import WARSAW_FILE

logger = logging.getLogger(__name__)

AGENTS = ('stations', 'tours')
MONTHS = (('2023-06-12', 28), ('2023-09-04', 28))
FLEETS = (1, 2, 3, 5, 8, 12)
# At the pace of the real operator (docs/VALIDATION.md): small vans, long stops, work day and night
SLOW = Fleet(trucks=8, capacity=10, stop_minutes=21, shift=(0, 24))
MEMORIES = (3, 6, 12, 24, 36)
TUNING = ('2023-08-07', 21)  # other days than in the comparison


def check_agents():
    """The agents must not have learned from the months of the comparison."""
    for agent in AGENTS:
        described = describe(agent)
        if described is None or not described['usable']:
            raise ValueError(f"There is no trained agent '{agent}'")
        for first, last in described['training']['periods']:
            for start, days in MONTHS:
                if pd.Timestamp(first) < pd.Timestamp(start) + pd.Timedelta(days=days) and pd.Timestamp(start) <= pd.Timestamp(last):
                    raise ValueError(f"The agent '{agent}' has learned from {start}")


def make_scenarios(start, days, fleet=Fleet(trucks=5), strategies=('rule', 'stations', 'planner', 'tours'), **settings):
    """The same days and trucks with every strategy."""
    names = {'none': 'No trucks', 'operator': 'Recorded relocations, repeated', 'random': 'Random moves', 'rule': 'Simple rule',
             'stations': 'Agent *Stations*', 'planner': 'Planner', 'tours': 'Agent *Tours*'}
    return [
        Scenario(
            name=names[strategy], start=start, days=days, fleet=fleet, strategy='agent' if strategy in AGENTS else strategy,
            agent=strategy if strategy in AGENTS else None, **settings
        ) for strategy in strategies
    ]


def share(answer):
    return number(answer.table()['served_share'], 100)


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    return '\n'.join(lines + ['| ' + ' | '.join(row) + ' |' for row in rows])


def compare_strategies(laboratory, repeats):
    """All strategies with five trucks, in both months."""
    everything = ('none', 'operator', 'random', 'rule', 'stations', 'planner', 'tours')
    months = [laboratory.run_all(make_scenarios(*month, strategies=everything), repeats) for month in MONTHS]
    rows = []
    for number_, answer in enumerate(months[0]):
        against = answer.against(months[0][0]) if number_ else None
        rows.append([answer.scenario.name] + [share(month[number_]) for month in months] + [
            number(answer.table()[name], digits=0) for name in ('relocated_a_day', 'truck_km_a_day')
        ] + [number(against['cost_of_a_trip'], digits=2) if against and answer.scenario.strategy != 'operator' else '–'])
    records = [laboratory.records(*month) for month in MONTHS]
    rows.append(['What really happened (estimate)'] + [f"{month['served_share'] * 100:.1f}" for month in records]
                + [f"{records[0]['relocated_a_day']:,.0f}", '–', '–'])
    header = ['Five trucks', 'June', 'September', 'Bikes moved a day (June)', 'Truck km a day (June)',
              'Cost of one more trip, PLN (June)']
    return months, records, table(header, rows)


def compare_fleets(laboratory, repeats):
    """All strategies with fleets of other sizes, and at the pace of the real operator."""
    fleets = [Fleet(trucks=trucks) for trucks in FLEETS] + [replace(SLOW, trucks=trucks) for trucks in (4, 8)]
    answers = [laboratory.run_all(make_scenarios(*MONTHS[0], fleet=fleet), repeats) for fleet in fleets]

    def rows(chosen):
        return [[group[0].scenario.name] + [share(answer) for answer in group] for group in zip(*chosen)]

    usual = table(['Trucks'] + [str(trucks) for trucks in FLEETS], rows(answers[:-2]))
    slow = table(['At the pace of the operator', '4 vans', '8 vans'], rows(answers[-2:]))
    return answers, usual, slow


def compare_on_records(laboratory):
    """Recorded trips only, without the people who found no bike."""
    strategies = ('none', 'rule', 'stations', 'planner', 'tours')
    answers = laboratory.run_all(make_scenarios(*MONTHS[0], strategies=strategies, demand='recorded'), 1)
    return answers, table(['Five trucks', 'Recorded trips served'], [[answer.scenario.name, share(answer)] for answer in answers])


def try_memories(laboratory, repeats):
    """How far the planner should look ahead, for fleets of different sizes."""
    rows, start, days = [], *TUNING
    for name, fleet in (('2 trucks', Fleet(trucks=2)), ('5 trucks', Fleet(trucks=5)), ('12 trucks', Fleet(trucks=12)),
                        ('8 slow vans', SLOW)):
        world = laboratory.world(Scenario(start=start, days=days, fleet=fleet))
        chosen = memory_for(world.simulation(0))
        results = []
        for memory in (*MEMORIES, chosen):
            shares = [
                world.simulation(seed).run(Planner(world.changed_model, memory_hours=memory)).summary()['served_share']
                for seed in range(repeats)
            ]
            results.append(np.mean(shares) * 100)
        rows.append([name] + [f'{result:.1f}' for result in results[:-1]] + [f'{results[-1]:.1f} ({chosen:.0f} h)'])
    return table(['Memory of the planner'] + [f'{memory} h' for memory in MEMORIES] + ['chosen by the planner'], rows)


def write_benchmark(dataset, repeats=5, path=os.path.join(DOCS_DIR, 'BENCHMARK.md')):
    check_agents()
    laboratory, began = Laboratory(dataset), time.time()
    months, records, strategies = compare_strategies(laboratory, repeats)
    logger.info("Strategies compared, %.0f s", time.time() - began)
    fleets, usual, slow = compare_fleets(laboratory, repeats)
    logger.info("Fleets compared, %.0f s", time.time() - began)
    recorded, on_records = compare_on_records(laboratory)
    memories = try_memories(laboratory, max(2, repeats // 2))
    logger.info("All done, %.0f s", time.time() - began)

    june = {answer.scenario.name: answer for answer in months[0]}
    planner = june['Planner']

    def difference(name):
        return number(june[name].against(planner)['served_share'], 100, 2, '+')

    with open(path, 'w', encoding='utf-8') as file:
        file.write(TEXT.format(
            strategies=strategies, usual=usual, slow=slow, on_records=on_records, memories=memories, repeats=repeats,
            real=records[0]['served_share'] * 100, slow_planner=share(fleets[-1][2]), slow_rule=share(fleets[-1][0]),
            tours=difference('Agent *Tours*'), stations=difference('Agent *Stations*'), rule=difference('Simple rule'),
            relocated=june['Recorded relocations, repeated'].table()['relocated_a_day'][0]
        ))


TEXT = '''# Benchmark of strategies

This file is written by `python -m simulator.benchmark` (in the `backend` directory). It compares everything that can move bikes \
in the simulator, on days that neither the demand model nor the agents have seen: four weeks from 12 June and four weeks from \
4 September 2023. How the strategies work is described in [STRATEGIES.md](./STRATEGIES.md).

The main number is the **share of people who get a bike**, in %. It counts also the people whom the records do not show, because \
they left with nothing; their number is an estimate ([validation](./VALIDATION.md)). ± is half of the 95% confidence interval \
from {repeats} simulations with random demand. All strategies meet the same people.

## The same trucks

Five trucks for 20 bikes, at work from 5 to 23, two minutes for a stop and 45 seconds for a bike. These numbers are assumptions, \
not data of the operator. Costs: 70 PLN for an hour of a truck with a driver and 1.20 PLN for a kilometre.

{strategies}

Differences to the planner in June, in percentage points, measured on the same people:

- agent *Tours*, which chooses among the best tours of the planner: {tours}
- agent *Stations*, which has learned everything from the beginning: {stations}
- simple rule: {rule}

"Recorded relocations, repeated" makes the relocations of the real operator on random days, where they do not fit to what happens. \
Some of them are not possible then, so they move {relocated:,.0f} bikes a day. It is a lower limit for the real operator; the last row \
is what the operator achieved.

## Fleets of other sizes

Share of people who get a bike in June:

{usual}

The agents have learned with random fleets, from one truck to ten, so the same agent works with all of them.

## At the pace of the real operator

The trucks above are faster than the real ones. From the records: a load has about six bikes and seldom more than ten, takes about \
an hour, and about eight vans work at once, day and night ([validation](./VALIDATION.md)). With vans for 10 bikes, 21 minutes for a \
stop and work around the clock the results in June are:

{slow}

With eight such vans the planner serves {slow_planner}% of people and the simple rule {slow_rule}%. The estimate for the real operator \
on the same days is {real:.1f}%. The planner knows the demand of the whole season and nothing goes wrong in its work: no traffic jams, \
broken bikes to collect or stations that cannot be reached. So this is a limit of what better decisions could give, not a promise.

## Recorded trips only

{on_records}

Recorded trips took place thanks to the real operator, so with the operator's work all of them are served by definition.

## Memory of the planner

The planner assumes that the effect of a tour lasts for some time (`memory_hours`), and chooses this time from the size of the \
fleet: a large one comes back to every station soon. The choice was tuned on other days (three weeks from 7 August):

{memories}
'''


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(prog='python -m simulator.benchmark', description=__doc__.split('\n\n')[0])
    parser.add_argument('--repeats', type=int, default=5, help='simulations of each scenario (default: 5)')
    write_benchmark(Dataset.load(WARSAW_FILE), parser.parse_args().repeats)
