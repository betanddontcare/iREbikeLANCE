"""
Compare learning approaches without the web interface, with several random seeds each.

    python benchmark.py                                         all approaches from config.py, one seed
    python benchmark.py --approaches candidates --seeds 1 2 3   chosen approach, three trainings
    python benchmark.py --help                                  all options

Every agent is tested on days that were not used in its training. The script prints a table with the averages
over the seeds. The trainings are saved like those started in the web interface and are visible there; when the
script is run again, the ones that are already finished are used without training them again.
"""

import argparse
import os

import numpy as np

from approaches import resolve_approach
from config import (
    APPROACH_PRESETS, DATA_DIR, OPTIMAL_REWARD_WEIGHTS, REQUIRED_FILES, TRAINED_MODELS_SUBDIR, TRAINING_CONFIG,
    VERSION
)
from data_processing import load_simulation_data
from evaluation import compare_with_references
from runs import load_run
from training import train_agent
from utils import get_data_file_path

COLUMNS = [
    ('Successful trips [%]', 'success_rate', 1),
    ('Reward per day', 'avg_reward', 1),
    ('Bikes moved per day', 'avg_relocations_per_episode', 0),
    ('Moves per day', 'moves_per_episode', 0),
    ('Distance per move [km]', 'avg_distance', 1)
]

def parse_arguments():
    training, testing = TRAINING_CONFIG['optimal_training_period'], TRAINING_CONFIG['test_period']
    parser = argparse.ArgumentParser(description='Compare learning approaches on the same data.')
    parser.add_argument('--approaches', nargs='+', choices=list(APPROACH_PRESETS), default=list(APPROACH_PRESETS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--stations', type=int, default=TRAINING_CONFIG['default_stations'])
    parser.add_argument('--steps', type=int, help='training steps (default: as recommended for the approach)')
    parser.add_argument('--train', nargs=2, metavar=('START', 'END'), default=[training['start'], training['end']])
    parser.add_argument('--test', nargs=2, metavar=('START', 'END'), default=[testing['start'], testing['end']])
    parser.add_argument('--device', default='auto')
    return parser.parse_args()

def format_table(results):
    """Markdown table with the average (± standard deviation) of each metric over the trainings."""
    lines = ['| Strategy | ' + ' | '.join(title for title, _, _ in COLUMNS) + ' |', '| --- ' * (len(COLUMNS) + 1) + '|']
    for name, tests in results.items():
        cells = []
        for _, metric, digits in COLUMNS:
            values = [test[metric] for test in tests]
            spread = f' ± {np.std(values):.{digits}f}' if np.std(values) >= 0.5 * 10 ** -digits else ''
            cells.append(f'{np.mean(values):.{digits}f}{spread}')
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return '\n'.join(lines)

def main():
    args = parse_arguments()
    data = None
    results = {}
    
    for approach_name in args.approaches:
        preset = APPROACH_PRESETS[approach_name]
        for seed in args.seeds:
            steps = args.steps or preset['steps']
            run_dir = os.path.join(DATA_DIR, TRAINED_MODELS_SUBDIR,
                                   f'benchmark_{approach_name}_{args.stations}stations_{steps}steps_seed{seed}')
            wanted = {
                'version': VERSION, 'approach': resolve_approach(preset['settings']),
                'reward_weights': OPTIMAL_REWARD_WEIGHTS, 'start_date': args.train[0], 'end_date': args.train[1],
                'total_timesteps': steps, 'seed': seed
            }
            run = load_run(run_dir)
            if run is None or any(run['setup'].get(name) != value for name, value in wanted.items()):
                if data is None:
                    print(f"Loading data of {args.stations} stations...", flush=True)
                    data = load_simulation_data(
                        {name: get_data_file_path(filename) for name, (filename, _) in REQUIRED_FILES.items()},
                        start_date=args.train[0], end_date=args.train[1], top_n_stations=args.stations
                    )
                print(f"Training: {preset['name']}, seed {seed}, {steps:,} steps...", flush=True)
                train_agent(data, run_dir, args.train[0], args.train[1], total_timesteps=steps, seed=seed,
                            device=args.device, approach=preset['settings'])
            
            comparison, simulation = compare_with_references(run_dir, *args.test)
            for key, strategy in comparison.items():
                name = f"Agent: {preset['name']}, {steps:,} steps" if key == 'user' else strategy['name']
                results.setdefault(name, []).append(strategy)
    
    print(f"\nTraining {args.train[0]} to {args.train[1]}, test {args.test[0]} to {args.test[1]} "
          f"({len(simulation.episode_starts)} days), {args.stations} stations, seeds: "
          f"{', '.join(map(str, args.seeds))}\n")
    print(format_table(results))

if __name__ == '__main__':
    main()
