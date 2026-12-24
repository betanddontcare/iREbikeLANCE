"""Test bike sharing environment."""

import pytest
import numpy as np
import pandas as pd
from config import OPTIMAL_REWARD_WEIGHTS
from environment import BikeSharingEnv

class TestEnvironment:
    """Test bike sharing environment."""
    
    @pytest.fixture
    def sample_env_data(self):
        """Sample data for environment testing."""
        timestamps = pd.date_range('2023-05-15 10:00:00', periods=4, freq='15min')
        
        return {
            'grouped_trips': {
                ts: [{'from_station': '101', 'to_station': '102'}] for ts in timestamps
            },
            'grouped_bike_counts': {
                ts: {'101': 10, '102': 5, '103': 8} for ts in timestamps
            },
            'station_uids': ['101', '102', '103'],
            'station_capacity': {'101': 20, '102': 25, '103': 15}
        }
    
    def test_environment_initialization(self, sample_env_data):
        """Test environment initialization."""
        env = BikeSharingEnv(
            grouped_trips=sample_env_data['grouped_trips'],
            grouped_bike_counts=sample_env_data['grouped_bike_counts'],
            station_uids=sample_env_data['station_uids'],
            station_capacity=sample_env_data['station_capacity']
        )
        
        assert env.num_stations == 3
        assert len(env.station_uids) == 3
        assert env.max_bikes == 50
        assert env.time_step_minutes == 15
    
    def test_environment_reset(self, sample_env_data):
        """Test environment reset functionality."""
        env = BikeSharingEnv(
            grouped_trips=sample_env_data['grouped_trips'],
            grouped_bike_counts=sample_env_data['grouped_bike_counts'],
            station_uids=sample_env_data['station_uids'],
            station_capacity=sample_env_data['station_capacity']
        )
        
        obs, info = env.reset()
        
        assert isinstance(obs, np.ndarray)
        assert obs.shape[0] > 0
        assert env.current_step == 0
        assert env.completed_trips == 0
        assert env.failed_trips == 0

class TestEpisodes:
    """Test which days the episodes cover."""
    
    @pytest.fixture
    def make_env(self):
        """Environment covering three days, with one more bike at the station on each day."""
        steps = pd.date_range('2023-05-15', '2023-05-18', freq='15min')
        
        def make(**kwargs):
            return BikeSharingEnv(
                grouped_trips={ts: [{'from_station': '101', 'to_station': '102'}] for ts in steps},
                grouped_bike_counts={ts: {'101': ts.day - 10, '102': 5} for ts in steps[:-1]},
                station_uids=['101', '102'],
                station_capacity={'101': 20, '102': 20},
                **kwargs
            )
        return make
    
    def test_every_full_day_can_start_an_episode(self, make_env):
        """Episodes start at midnight of each day in the range."""
        assert make_env().episode_starts == [0, 96, 192]
    
    def test_training_uses_all_days(self, make_env):
        """Random starts reach the whole range, not only its first day, and depend on the seed."""
        env = make_env(random_start=True)
        env.reset(seed=1)
        starts = [env.reset()[0][0] for _ in range(30)]  # bikes at station 101 tell the days apart
        assert set(starts) == {5, 6, 7}
        
        env.reset(seed=1)
        assert [env.reset()[0][0] for _ in range(30)] == starts
    
    def test_chosen_day(self, make_env):
        """Evaluation can choose the day; an episode lasts one day."""
        env = make_env()
        env.reset(options={'start_step': 96})
        assert env.bike_counts[0] == 6
        
        steps, done = 0, False
        while not done:
            _, _, done, _, _ = env.step(np.array([0, 0, 0]))
            steps += 1
        assert steps == 96
    
    def test_observation_does_not_depend_on_day_number(self, make_env):
        """The step feature counts from the start of the episode, on every day of the range."""
        env = make_env()
        step_feature = 2 * env.num_stations
        for start in env.episode_starts:
            obs, _ = env.reset(options={'start_step': start})
            assert obs[step_feature] == 0
            obs = env.step(np.array([0, 0, 0]))[0]
            assert obs[step_feature] == pytest.approx(1 / 96)

class TestReward:
    """Test the configurable reward function."""
    
    def episode_reward(self, **changed_weights):
        """Total reward of a fixed series of moves in a setting where every reward component occurs."""
        steps = pd.date_range('2023-05-15', '2023-05-16', freq='15min')
        demand = {h: {'outflow': 10, 'inflow': 0, 'ratio': 1.0} for h in range(24)}
        env = BikeSharingEnv(
            grouped_trips={ts: [
                {'from_station': 'B', 'to_station': 'A'}, {'from_station': 'E', 'to_station': 'A'}
            ] for ts in steps},
            grouped_bike_counts={ts: {'A': 15, 'B': 2, 'E': 0, 'F': 10} for ts in steps[:-1]},
            station_uids=['A', 'B', 'E', 'F'],
            station_capacity={'A': 20, 'B': 20, 'E': 20, 'F': 10},
            station_hourly_patterns={'B': {'weekday': demand, 'weekend': demand}},
            reward_weights={**OPTIMAL_REWARD_WEIGHTS, **changed_weights},
            distance_matrix=np.full((4, 4), 2.5)
        )
        env.reset()
        return sum(env.step(np.array(move))[1] for move in [(0, 1, 3), (0, 1, 1), (0, 0, 5)])
    
    @pytest.mark.parametrize('weight', sorted(OPTIMAL_REWARD_WEIGHTS))
    def test_every_weight_changes_the_reward(self, weight):
        """No weight offered in the interface may be ignored."""
        changed = self.episode_reward(**{weight: OPTIMAL_REWARD_WEIGHTS[weight] * 2})
        assert changed != pytest.approx(self.episode_reward(), abs=1e-6)
    
    @pytest.mark.parametrize('weight,amount', [
        ('move_cost_coef', 4),              # 3 + 1 bikes moved
        ('distance_cost_factor', 4 * 2.5),  # over 2.5 km
        ('proactive_bonus', 4),             # to a station that is about to lose bikes
        ('diversity_bonus', 1)              # only the first move: the second one repeats the route
    ])
    def test_moving_costs_and_bonuses_are_linear(self, weight, amount):
        """The weight is applied once to the moved bikes, kilometers or routes."""
        difference = self.episode_reward(**{weight: -0.5}) - self.episode_reward(**{weight: 0.0})
        assert difference == pytest.approx(-0.5 * amount, rel=1e-4)
