"""Test how agents and reference strategies are tested."""

import numpy as np
import pandas as pd
import pytest

from environment import BikeSharingEnv
from evaluation import evaluate_reference_strategies, run_episodes, surplus_rule

def make_simulation(bikes, trips=(), days=1, **kwargs):
    """Stations A, B and C, 3 km apart in a row, with the same bikes and trips at every step."""
    steps = pd.date_range('2023-05-15', periods=96 * days + 1, freq='15min')
    return BikeSharingEnv(
        grouped_trips={ts: [{'from_station': a, 'to_station': b} for a, b in trips] for ts in steps},
        grouped_bike_counts={ts: dict(zip('ABC', bikes)) for ts in steps[:-1]},
        station_uids=['A', 'B', 'C'],
        station_capacity=dict.fromkeys('ABC', 20),
        distance_matrix=np.abs(np.subtract.outer(np.arange(3), np.arange(3))) * 3.0,
        **kwargs
    )

class TestRunEpisodes:
    """Test how episodes are summed up."""
    
    def test_summary_covers_all_moves(self):
        """Totals and averages cover the whole episode, not only the decisions listed in the UI."""
        moves = iter([np.array([i % 2, (i + 1) % 2, 2]) for i in range(96)])
        result = run_episodes(make_simulation([10, 10, 10]), lambda obs: next(moves), 'Trained')
        
        assert result['total_relocations'] == 192
        assert result['moves_per_episode'] == 96
        assert result['avg_distance'] == 3
        assert len(result['decisions']) == 10
        assert result['decisions'][0] == {
            'from_station': 'A', 'to_station': 'B', 'bikes_moved': 2, 'distance': 3.0, 'efficiency': 'Trained'
        }
    
    def test_averages_per_day(self):
        """Effort is given per day, so that periods of different length can be compared."""
        moves = iter(range(1000))
        move_once_a_day = lambda obs: np.array([0, 2, 5 if next(moves) % 96 == 0 else 0])
        result = run_episodes(make_simulation([10, 10, 5], days=3), move_once_a_day)
        
        assert (result['episodes'], result['total_relocations']) == (3, 15)
        assert (result['avg_relocations_per_episode'], result['moves_per_episode']) == (5, 1)
    
    def test_strategy_that_never_moves_bikes(self):
        """No moves and no trips give zeros: NaN would break the JSON answer."""
        result = run_episodes(make_simulation([10, 10, 10]), lambda obs: np.array([0, 0, 0]))
        
        assert result['total_relocations'] == result['avg_distance'] == result['success_rate'] == 0
        assert not any(np.isnan(value) for value in result.values() if isinstance(value, float))

class TestReferenceStrategies:
    """Test the strategies that the agent is compared with."""
    
    def test_rule_levels_the_stations(self):
        """The rule takes bikes from the largest surplus to the largest shortage; the target is 12 bikes here."""
        simulation = make_simulation([20, 13, 2])
        simulation.reset()
        rule = surplus_rule(simulation, use_forecast=False)
        
        assert rule(None).tolist() == [0, 2, 8]  # A has 8 bikes too many, C lacks 10
        simulation.step(rule(None))
        assert rule(None).tolist() == [1, 2, 1]
        simulation.step(rule(None))
        assert rule(None)[2] == 0  # no station has too many bikes any more
    
    def test_rule_with_forecast_acts_in_advance(self):
        """Bikes go to the station that is about to lose them."""
        leaving = {h: {'outflow': 5, 'inflow': 0, 'ratio': 1.0} for h in range(24)}
        simulation = make_simulation([16, 12, 12], station_hourly_patterns={'B': {'weekday': leaving}})
        simulation.reset()
        
        assert surplus_rule(simulation, use_forecast=False)(None)[2] == 0
        assert surplus_rule(simulation, use_forecast=True)(None).tolist() == [0, 1, 4]
    
    def test_better_strategies_serve_more_trips(self):
        """Users ride from A to C all day long, so A runs out of bikes unless someone brings them back."""
        results = evaluate_reference_strategies(make_simulation([10, 20, 5], trips=[('A', 'C')]), seed=1)
        success = {name: result['success_rate'] for name, result in results.items()}
        
        assert list(results) == ['no_moves', 'baseline', 'rule', 'rule_forecast']
        assert success['no_moves'] == pytest.approx(100 * 10 / 96)
        assert success['rule'] > success['baseline'] > success['no_moves']
        assert results['no_moves']['moves_per_episode'] == 0
    
    def test_random_decisions_are_repeatable(self):
        """The same seed gives the same random decisions."""
        def test(seed):
            simulation = make_simulation([10, 20, 5], trips=[('A', 'C'), ('B', 'A')])
            return evaluate_reference_strategies(simulation, seed)['baseline']
        
        assert test(1) == test(1)
        assert test(1) != test(2)
