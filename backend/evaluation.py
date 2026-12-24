"""
Testing: trained agents and reference strategies go through the same days of the same simulation.
"""

import functools
import logging
import pickle
import os

import numpy as np

from approaches import ALGORITHMS, make_agent_env
from config import REQUIRED_FILES
from data_processing import load_simulation_data
from environment import MAX_BIKES_PER_MOVE, BikeSharingEnv
from runs import MODEL_FILE, NORMALIZATION_FILE, SETUP_FILE, load_json
from utils import get_data_file_path

logger = logging.getLogger(__name__)

def run_episodes(env, choose_action, label='', episode_starts=None):
    """Run one episode from each start step (by default: every day of env) and sum up the results.

    choose_action maps an observation to an action; label describes the decisions in the UI.
    """
    episode_rewards = []
    decisions = []
    dist_errors, empty_counts, full_counts = [], [], []
    trips_completed = 0
    trips_failed = 0
    bikes_relocated = 0
    
    for start_step in (env.unwrapped.episode_starts if episode_starts is None else episode_starts):
        obs, _ = env.reset(options={'start_step': start_step})
        done = False
        episode_reward = 0.0
        
        while not done:
            obs, reward, terminated, truncated, info = env.step(choose_action(obs))
            done = terminated or truncated
            episode_reward += float(reward)
            trips_completed += info['trips_completed']
            trips_failed += info['trips_failed']
            dist_errors.append(info['dist_error'])
            empty_counts.append(info['empty_stations'])
            full_counts.append(info['full_stations'])
            
            if info['bikes_moved'] > 0:
                bikes_relocated += info['bikes_moved']
                decisions.append({
                    'from_station': info['from_station_id'],
                    'to_station': info['to_station_id'],
                    'bikes_moved': info['bikes_moved'],
                    'distance': info['move_distance'],
                    'efficiency': label
                })
        
        episode_rewards.append(episode_reward)
    
    trips_total = trips_completed + trips_failed
    
    return {
        'avg_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'success_rate': 100.0 * trips_completed / trips_total if trips_total > 0 else 0.0,
        'episodes': len(episode_rewards),
        'total_relocations': int(bikes_relocated),
        'avg_relocations_per_episode': bikes_relocated / len(episode_rewards),
        'moves_per_episode': len(decisions) / len(episode_rewards),
        'avg_distance': float(np.mean([d['distance'] for d in decisions])) if decisions else 0.0,
        'distribution_error': float(np.mean(dist_errors)),
        'empty_stations': float(np.mean(empty_counts)),
        'full_stations': float(np.mean(full_counts)),
        'decisions': decisions[:10]
    }

def surplus_rule(simulation, use_forecast):
    """Strategy without learning: from the station with the largest surplus to the one with the largest shortage."""
    def choose_action(obs):
        forecast = simulation.demand_forecast[simulation.known_step] if use_forecast else 0
        surplus, shortage = simulation.movable_bikes(forecast)
        source, destination = int(np.argmax(surplus)), int(np.argmax(shortage))
        bikes = int(max(0, min(MAX_BIKES_PER_MOVE, surplus[source], shortage[destination])))
        return np.array([source, destination, bikes])
    
    return choose_action

def evaluate_reference_strategies(simulation, seed=42):
    """Evaluate strategies that do not learn, on every day of the simulation."""
    simulation.action_space.seed(seed)
    
    return {
        'no_moves': {
            'name': 'No Moves',
            'description': 'The bikes stay where the users leave them',
            **run_episodes(simulation, lambda obs: np.array([0, 0, 0]))
        },
        'baseline': {
            'name': 'Baseline (Random)',
            'description': 'Random decisions without training',
            **run_episodes(simulation, lambda obs: simulation.action_space.sample(), 'Random')
        },
        'rule': {
            'name': 'Simple Rule',
            'description': 'From the largest surplus of bikes to the largest shortage',
            **run_episodes(simulation, surplus_rule(simulation, use_forecast=False), 'Rule')
        },
        'rule_forecast': {
            'name': 'Simple Rule + Forecast',
            'description': 'The same rule with the demand expected in the next hours',
            **run_episodes(simulation, surplus_rule(simulation, use_forecast=True), 'Rule')
        }
    }

def evaluate_trained_model(model, env, obs_normalizer, episode_starts=None):
    """Evaluate trained model, by default on every day of env (the same protocol as the other strategies).

    obs_normalizer: the VecNormalize statistics from training; the policy was trained on normalized
    observations, so they have to be normalized the same way here.
    """
    def choose_action(obs):
        action, _ = model.predict(obs_normalizer.normalize_obs(obs), deterministic=True)
        return action
    
    return run_episodes(env, choose_action, 'Trained', episode_starts)

def load_agent(run_dir):
    """Load a trained agent: the model, its normalization statistics and the setup of the training."""
    setup = load_json(run_dir, SETUP_FILE)
    model = ALGORITHMS[setup['approach']['algorithm']].load(os.path.join(run_dir, MODEL_FILE))
    with open(os.path.join(run_dir, NORMALIZATION_FILE), 'rb') as f:
        return model, pickle.load(f), setup

@functools.lru_cache(maxsize=1)
def _load_test_data(station_uids, max_bikes_users, start_date, end_date, history_period):
    """Data for the tested days, kept in memory: comparing several trainings usually needs the same data."""
    return load_simulation_data(
        {name: get_data_file_path(filename) for name, (filename, _) in REQUIRED_FILES.items()},
        start_date=start_date,
        end_date=end_date,
        station_uids=station_uids,
        max_bikes_users=max_bikes_users,
        history_period=history_period
    )

def create_test_simulation(setup, start_date, end_date):
    """Create the simulation of the given days with the stations, bikes and rewards from the training."""
    data = _load_test_data(
        tuple(setup['station_uids']), setup['max_bikes_users'], start_date, end_date,
        # The agent knows the usual demand from its training, not the demand of the tested days
        history_period=(setup['start_date'], setup['end_date'])
    )
    return BikeSharingEnv(
        **data,
        reward_weights=setup['reward_weights'],
        use_weather=setup['approach']['use_weather'],
        use_forecast=setup['approach']['use_forecast']
    )

def compare_with_references(run_dir, start_date, end_date):
    """Test a trained agent and the reference strategies on every day of the given period."""
    model, obs_normalizer, setup = load_agent(run_dir)
    simulation = create_test_simulation(setup, start_date, end_date)
    logger.info(f"Testing on {len(simulation.episode_starts)} days, {start_date} to {end_date}, "
                f"{simulation.num_stations} stations...")
    
    comparison = evaluate_reference_strategies(simulation, seed=setup['seed'])
    comparison['user'] = {
        'name': 'Your Trained Model',
        'description': f"{setup['approach']['algorithm']}, {setup['total_timesteps']:,} steps",
        **evaluate_trained_model(model, make_agent_env(simulation, setup['approach']), obs_normalizer)
    }
    for strategy in comparison.values():
        logger.info(f"  {strategy['name']}: {strategy['success_rate']:.1f}% of trips successful, "
                    f"{strategy['avg_relocations_per_episode']:.0f} bikes moved per day")
    
    return comparison, simulation
