"""Test the selectable learning approaches."""

import numpy as np
import pandas as pd
import pytest

from approaches import (
    DEFAULT_APPROACH, CandidateActions, GainReward, create_model, make_agent_env, make_training_env, resolve_approach
)
from config import APPROACH_PRESETS
from environment import BikeSharingEnv
from evaluation import surplus_rule

@pytest.fixture
def simulation():
    """Three days of five stations; many bikes move from A and B to D, and E is about to lose bikes."""
    steps = pd.date_range('2023-05-15', '2023-05-18', freq='15min')
    leaving = {h: {'outflow': 6, 'inflow': 0, 'ratio': 1.0} for h in range(24)}
    return BikeSharingEnv(
        grouped_trips={ts: [
            {'from_station': 'A', 'to_station': 'D'}, {'from_station': 'B', 'to_station': 'D'},
            {'from_station': 'D', 'to_station': 'C'}
        ] * (ts.day - 14) for ts in steps},
        grouped_bike_counts={ts: {'A': 18, 'B': 9, 'C': 12, 'D': 2, 'E': 11} for ts in steps[:-1]},
        station_uids=['A', 'B', 'C', 'D', 'E'],
        station_capacity=dict.fromkeys('ABCDE', 20),
        station_hourly_patterns={'E': {'weekday': leaving, 'weekend': leaving}},
        distance_matrix=np.abs(np.subtract.outer(np.arange(5.0), np.arange(5.0)))
    )

class TestSettings:
    """Test the settings of an approach."""
    
    def test_default_is_the_method_from_the_article(self):
        """Without any settings the agent learns as described in the article."""
        approach = resolve_approach()
        
        assert approach == DEFAULT_APPROACH == APPROACH_PRESETS['article']['settings']
        assert (approach['algorithm'], approach['gamma'], approach['action_space']) == ('PPO', 0.99, 'all')
        assert approach['use_weather'] and approach['use_forecast']
    
    @pytest.mark.parametrize('preset', APPROACH_PRESETS)
    def test_presets_are_complete(self, preset):
        """The interface shows every setting of a preset."""
        settings = APPROACH_PRESETS[preset]['settings']
        assert set(settings) == set(DEFAULT_APPROACH)
        assert resolve_approach(settings) == settings
    
    def test_missing_settings_have_default_values(self):
        """A request needs only the settings that it changes; whole numbers may come as 10.0."""
        assert resolve_approach({'gamma': 1, 'n_envs': 4.0}) == {**DEFAULT_APPROACH, 'gamma': 1.0, 'n_envs': 4}
    
    @pytest.mark.parametrize('settings,reason', [
        ({'algorithm': 'DQN'}, 'algorithm must be one of: PPO, A2C'),
        ({'action_space': 'some'}, 'action_space'),
        ({'gamma': 1.5}, 'gamma must be a number from 0 to 1'),
        ({'gamma': float('nan')}, 'gamma'),
        ({'learning_rate': '0.1'}, 'learning_rate'),
        ({'n_envs': 2.5}, r'n_envs \(simulations\) must be a whole number from 1 to 64'),
        ({'n_envs': True}, 'n_envs'),
        ({'use_weather': 'no'}, 'use_weather must be true or false'),
        ({'n_envs': 64, 'rollout_steps': 100}, r'\(steps per update\) must be at least twice n_envs \(simulations\)'),
        ({'learningRate': 0.1}, 'Unknown settings: learningRate'),
        ([], 'object')
    ])
    def test_wrong_settings_are_explained(self, settings, reason):
        """A setting is never ignored or changed silently."""
        with pytest.raises(ValueError, match=reason):
            resolve_approach(settings)
    
    def test_settings_reach_the_algorithm(self, simulation):
        """What is selected in the interface is what the library gets."""
        settings = {'learning_rate': 0.01, 'gamma': 0.5, 'n_envs': 4, 'rollout_steps': 64, 'batch_size': 16}
        for algorithm in ('PPO', 'A2C'):
            approach = resolve_approach({'algorithm': algorithm, **settings})
            env = make_training_env(simulation, approach)
            model = create_model(approach, env, seed=1, device='cpu')
            
            assert type(model).__name__ == algorithm
            assert (model.learning_rate, model.gamma, model.n_envs, model.n_steps) == (0.01, 0.5, 4, 16)
            assert env.gamma == 0.5
        assert create_model({**approach, 'algorithm': 'PPO'}, env, seed=1, device='cpu').batch_size == 16

class TestInputs:
    """Test switching the inputs of the agent on and off."""
    
    @pytest.mark.parametrize('action_space', ['all', 'candidates'])
    def test_hidden_forecast(self, simulation, action_space):
        """Without the forecast the agent sees zeros in its place and ranks stations by the current state."""
        approach = resolve_approach({'action_space': action_space, 'n_candidates': 5})
        with_forecast, _ = make_agent_env(simulation, approach).reset()
        without_forecast, _ = make_agent_env(simulation.clone(use_forecast=False), approach).reset()
        
        assert with_forecast.shape == without_forecast.shape
        assert -12 in with_forecast and -12 not in without_forecast  # 6 bikes per hour for two hours
    
    def test_hidden_weather(self, simulation):
        """Without the weather the agent sees zeros in its place."""
        simulation.weather_features = np.full((simulation.total_steps, 4), 7.25, dtype=np.float32)
        assert np.sum(simulation.reset()[0] == 7.25) == 4
        assert np.sum(simulation.clone(use_weather=False).reset()[0] == 7.25) == 0

class TestCandidateActions:
    """Test the choice among the most promising stations."""
    
    def test_candidates_are_ordered(self, simulation):
        """Sources start with the largest expected surplus, destinations with the largest shortage."""
        env = CandidateActions(simulation, 3)
        env.reset()  # the target at midnight is 12 bikes
        
        assert [simulation.station_uids[i] for i in env.sources] == ['A', 'C', 'B']
        # E lacks 13 bikes (11 now, 12 will leave, 12 are the target), but has room for only 9
        assert [simulation.station_uids[i] for i in env.destinations] == ['D', 'E', 'B']
    
    def test_first_candidates_and_whole_transfer_are_the_simple_rule(self, simulation):
        """The simple rule is one of the strategies that the agent can find."""
        env = CandidateActions(simulation.clone(), 3)
        rule = surplus_rule(simulation, use_forecast=True)
        env.reset(options={'start_step': 96})
        simulation.reset(options={'start_step': 96})
        for _ in range(96):
            _, agent_reward, _, _, agent_info = env.step(np.array([0, 0, 4]))
            _, rule_reward, _, _, rule_info = simulation.step(rule(None))
            assert agent_info == rule_info and agent_reward == rule_reward
    
    @pytest.mark.parametrize('part,bikes', [(0, 0), (1, 1), (2, 3), (3, 4), (4, 6)])
    def test_part_of_the_transfer(self, simulation, part, bikes):
        """The last number of the action is the part of the transfer: 6 bikes from A to D here."""
        env = CandidateActions(simulation, 3)
        env.reset()
        assert env.step(np.array([0, 0, part]))[4]['bikes_moved'] == bikes
    
    def test_observation_does_not_grow_with_the_network(self, simulation):
        """The agent sees only the candidates, so its problem has the same size for every network."""
        env = CandidateActions(simulation, 3)
        assert env.reset()[0].shape == env.observation_space.shape == (2 * 5 * 3 + 3 * 3 + 4 + 3 + 4,)
        assert env.observation_space.contains(env.reset()[0])
    
    def test_small_network(self, simulation):
        """There cannot be more candidates than stations."""
        env = CandidateActions(simulation, 50)
        assert env.action_space.nvec.tolist() == [5, 5, 5]
        env.reset()
        assert all(np.isfinite(env.step(env.action_space.sample())[0]).all() for _ in range(96))

class TestGainReward:
    """Test the reward counted as the gain over a day without moves."""
    
    def test_no_moves_no_gain(self, simulation):
        """Doing nothing is worth exactly zero, on every day."""
        env = GainReward(simulation, simulation.clone(), {})
        for start_step in simulation.episode_starts:
            env.reset(options={'start_step': start_step})
            assert [env.step(np.array([0, 0, 0]))[1] for _ in range(96)] == [0] * 96
    
    def test_gain_is_the_difference_of_rewards(self, simulation):
        """The gain does not change which moves are better, only the level from which they are counted."""
        plain, env = simulation.clone(), GainReward(simulation, simulation.clone(), {})
        moves = [np.array([0, 3, 5]), np.array([2, 3, 2]), np.array([0, 4, 1])]
        for start_step in (0, 192):
            plain.reset(options={'start_step': start_step})
            passive = [plain.step(np.array([0, 0, 0]))[1] for _ in moves]
            plain.reset(options={'start_step': start_step})
            rewards = [plain.step(move)[1] for move in moves]
            env.reset(options={'start_step': start_step})
            assert [env.step(move)[1] for move in moves] == pytest.approx(np.subtract(rewards, passive))

class TestTrainingEnv:
    """Test the simulations used in the training."""
    
    @pytest.mark.parametrize('settings', [{}, {'action_space': 'candidates', 'reward_mode': 'gain', 'n_candidates': 2}])
    def test_simulations_are_independent(self, simulation, settings):
        """Simulations run side by side do not disturb each other and visit different days."""
        env = make_training_env(simulation, resolve_approach({**settings, 'n_envs': 6}))
        env.seed(1)
        env.reset()
        simulations = [monitor.unwrapped for monitor in env.venv.envs]
        
        assert len({id(each.bike_counts) for each in simulations}) == 6
        assert len({id(each.station_target) for each in simulations}) == 6
        assert len({each.episode_start_step for each in simulations}) > 1
        
        before = simulation.bike_counts.copy()
        for _ in range(3):
            env.step(np.array([env.action_space.sample() for _ in range(6)]))
        assert np.array_equal(simulation.bike_counts, before)
