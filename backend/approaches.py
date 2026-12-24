"""
Learning approaches: what the agent chooses from, how it is rewarded and which algorithm trains it.

The simulation itself is always BikeSharingEnv. Everything here can be selected, so that different approaches
can be compared on the same data.
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import APPROACH_PRESETS
from environment import MAX_BIKES_PER_MOVE

DEFAULT_APPROACH = APPROACH_PRESETS['article']['settings']

ALGORITHMS = {'PPO': PPO, 'A2C': A2C}

CHOICES = {
    'action_space': ('all', 'candidates'),
    'reward_mode': ('configured', 'gain'),
    'algorithm': tuple(ALGORITHMS)
}

# Numeric settings: type, lowest and highest value
RANGES = {
    'n_candidates': (int, 2, 50),
    'learning_rate': (float, 1e-6, 1.0),
    'gamma': (float, 0.0, 1.0),
    'n_envs': (int, 1, 64),
    'rollout_steps': (int, 2, 1000000),
    'batch_size': (int, 2, 1000000)
}

# Names of the settings in the app, where they differ from the names in the code
LABELS = {'n_envs': 'n_envs (simulations)', 'rollout_steps': 'rollout_steps (steps per update)'}

def resolve_approach(settings=None):
    """Complete the settings with the defaults and check them. Raises ValueError with the reason."""
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("The learning approach must be an object with settings")

    approach = {**DEFAULT_APPROACH, **(settings or {})}
    unknown = [name for name in approach if name not in DEFAULT_APPROACH]
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(unknown)}")

    for name, options in CHOICES.items():
        if approach[name] not in options:
            raise ValueError(f"{name} must be one of: {', '.join(options)}")

    for name, (kind, low, high) in RANGES.items():
        value = approach[name]
        # In Python True and False are numbers too
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not low <= value <= high or (kind is int and value != int(value)):
            raise ValueError(
                f"{LABELS.get(name, name)} must be a {'whole ' if kind is int else ''}number from {low:g} to {high:g}"
            )
        approach[name] = kind(value)

    for name in ('use_weather', 'use_forecast'):
        if not isinstance(approach[name], bool):
            raise ValueError(f"{name} must be true or false")

    if approach['rollout_steps'] < 2 * approach['n_envs']:
        raise ValueError(f"{LABELS['rollout_steps']} must be at least twice {LABELS['n_envs']}")

    return approach

class CandidateActions(gym.Wrapper):
    """Let the agent choose among the most promising stations instead of all pairs of stations.

    At each step the stations are ranked by the number of bikes above or below their target level. The agent
    picks one of the n largest surpluses, one of the n largest shortages and what part of the possible
    transfer to carry out. It sees only these stations and the distances between them, so the size of the
    problem does not depend on the number of stations in the network.
    """

    TRANSFER_PARTS = (0, 0.25, 0.5, 0.75, 1)

    def __init__(self, env, n_candidates):
        super().__init__(env)
        simulation = env.unwrapped
        self.n_candidates = min(n_candidates, simulation.num_stations)
        self.distances = np.asarray(simulation.distance_matrix, dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.n_candidates, self.n_candidates, len(self.TRANSFER_PARTS)])
        self.observation_space = spaces.Box(low=-9999, high=9999, shape=self._observe().shape, dtype=np.float32)

    def _observe(self):
        """Rank the stations and describe the candidates."""
        simulation = self.unwrapped
        bikes, capacity = simulation.bike_counts, simulation.station_caps
        forecast = simulation.visible_forecast()
        fill = bikes / capacity

        self.surplus, self.shortage = simulation.movable_bikes(forecast)
        self.sources = np.argsort(-self.surplus, kind='stable')[:self.n_candidates]
        self.destinations = np.argsort(-self.shortage, kind='stable')[:self.n_candidates]

        def describe(stations, movable):
            return [movable[stations], bikes[stations], capacity[stations], forecast[stations], fill[stations]]

        return np.concatenate([
            *describe(self.sources, self.surplus),
            *describe(self.destinations, self.shortage),
            self.distances[np.ix_(self.sources, self.destinations)].ravel(),
            simulation.visible_weather(),
            simulation.time_features[simulation.known_step],
            [
                (simulation.current_step - simulation.episode_start_step) / simulation.max_episode_length,
                np.mean(bikes == 0), np.mean(fill >= 0.95), np.mean(fill)
            ]
        ]).astype(np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        return self._observe(), info

    def step(self, action):
        source, destination = self.sources[action[0]], self.destinations[action[1]]
        possible = min(MAX_BIKES_PER_MOVE, self.surplus[source], self.shortage[destination])
        bikes = int(max(0, possible) * self.TRANSFER_PARTS[action[2]])

        _, reward, terminated, truncated, info = self.env.step(np.array([source, destination, bikes]))
        return self._observe(), reward, terminated, truncated, info

class GainReward(gym.Wrapper):
    """Reward the agent with its gain over the same day without any moves.

    Demand differs between days much more than one move can change, which hides the effect of the moves.
    The reward of a day without moves does not depend on the agent, so subtracting it removes these
    differences and does not change which moves are the best.
    """

    def __init__(self, env, passive_simulation, passive_rewards):
        super().__init__(env)
        self.passive_simulation = passive_simulation
        self.passive_rewards = passive_rewards  # start step of a day -> rewards without moves

    def _simulate_without_moves(self, start_step):
        self.passive_simulation.reset(options={'start_step': start_step})
        rewards, done = [], False
        while not done:
            _, reward, done, _, _ = self.passive_simulation.step(np.array([0, 0, 0]))
            rewards.append(reward)
        return rewards

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        start_step = self.unwrapped.episode_start_step
        if start_step not in self.passive_rewards:
            self.passive_rewards[start_step] = self._simulate_without_moves(start_step)
        return result

    def step(self, action):
        simulation = self.unwrapped
        step_of_day = simulation.current_step - simulation.episode_start_step
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward -= self.passive_rewards[simulation.episode_start_step][step_of_day]
        return obs, reward, terminated, truncated, info

def make_agent_env(env, approach):
    """The environment as the agent sees it."""
    if approach['action_space'] == 'candidates':
        return CandidateActions(env, approach['n_candidates'])
    return env

def make_training_env(simulation, approach):
    """Simulations for the training: every episode is a random day; observations and rewards are normalized."""
    passive_rewards = {}  # shared, so that every day without moves is simulated only once

    def make_env():
        env = simulation.clone(random_start=True)
        if approach['reward_mode'] == 'gain':
            env = GainReward(env, simulation.clone(), passive_rewards)
        return Monitor(make_agent_env(env, approach))

    env = DummyVecEnv([make_env] * approach['n_envs'])
    return VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10., gamma=approach['gamma'])

def create_model(approach, env, seed, device='auto', tensorboard_log=None):
    """Create an untrained agent."""
    settings = {
        'policy': 'MlpPolicy',
        'env': env,
        'tensorboard_log': tensorboard_log,
        'device': device,
        'learning_rate': approach['learning_rate'],
        'n_steps': approach['rollout_steps'] // approach['n_envs'],
        'gamma': approach['gamma'],
        'ent_coef': 0.01,
        'vf_coef': 0.5,
        'max_grad_norm': 0.5,
        'seed': seed
    }
    if approach['algorithm'] == 'PPO':
        settings.update(batch_size=approach['batch_size'], n_epochs=10, gae_lambda=0.95, clip_range=0.2)

    return ALGORITHMS[approach['algorithm']](**settings)
