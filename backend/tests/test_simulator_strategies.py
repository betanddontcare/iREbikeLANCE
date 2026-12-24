"""Tests of planning and strategies."""

from types import SimpleNamespace

import numpy as np
import pytest

from simulator.dataset import Dataset
from simulator.demand import CELLS, DemandModel
from simulator.planning import BikeValue, Goals, weather_factors
from simulator.simulation import Fleet, Simulation
from simulator.strategies import Planner, RandomMoves, SimpleRule, Strategy, memory_for, planned_changes
from simulator.warsaw import WARSAW_FILE
from small_system import make_dataset, make_demand


def known_model(dataset, rate, returns, usable=(0, 1, 1, 1, 1, 1)):
    """A demand model with given people and returned bikes per hour at each station."""
    return SimpleNamespace(
        dataset=dataset, rate=np.tile(np.array(rate, float), (CELLS, 1)),
        recorded_rate=np.tile(np.array(rate, float), (CELLS, 1)),
        returns=np.tile(np.array(returns, float), (CELLS, 1)), usable=np.array(usable, float),
        predicted_intensity=lambda hours: np.ones(len(hours))
    )


class TestBikeValue:
    """Expected losses, compared with cases that can be solved on paper."""

    def losses(self, rate, returns=0.0, goals=Goals(), memory=8.0, racks=10, **options):
        dataset = make_dataset([[0]], racks=racks)
        value = BikeValue(known_model(dataset, [rate], [returns], **options), 0, 1440, goals, memory)
        table, _, _, hour = value.at(0)
        return table[hour, 0]

    def test_empty_station_loses_everybody(self):
        """rate * memory people come in the time that counts."""
        assert self.losses(2.0)[0] == pytest.approx(2.0 * 8, rel=0.01)

    def test_each_bike_helps_one_person(self):
        """The first person comes after 1 / rate hours on average, and from then on the station is empty."""
        losses = self.losses(2.0)
        assert losses[1] / losses[0] == pytest.approx(2.0 / (2.0 + 1 / 8), rel=0.02)
        assert losses[5] / losses[0] == pytest.approx((2.0 / (2.0 + 1 / 8)) ** 5, rel=0.05)

    def test_more_bikes_never_harm(self):
        for returns in (0.0, 1.5, 4.0):
            losses = self.losses(3.0, returns, usable=(0, 0.4, 0.7, 0.8, 0.9, 1))
            assert (np.diff(losses) <= 1e-6).all() and losses[-1] >= 0

    def test_nobody_comes(self):
        assert self.losses(0.0, returns=1.0) == pytest.approx(0)

    def test_crowded_racks(self):
        """Bikes next to full racks cost something as long as they stand there."""
        losses = self.losses(0.0, goals=Goals(crowding_cost=0.5), racks=10)
        assert losses[:11] == pytest.approx(0)
        assert losses[14] == pytest.approx(4 * 0.5 * 8, rel=0.01)

    def test_later_weeks_are_calculated_when_needed(self):
        dataset = make_dataset([[0]])
        value = BikeValue(known_model(dataset, [1.0], [0.0]), 0, 20 * 1440)
        for day in (0, 8, 19):
            table, _, _, hour = value.at(day * 1440 + 60)
            assert table[hour, 0, 0] == pytest.approx(10, rel=0.01)


def test_weather_factors():
    """Bad weather excuses lost trips (alpha) and makes driving harder (beta)."""
    weather = {
        'temperature': np.array([20.0, 20.0, -3.0]), 'wind': np.array([5.0, 25.0, 5.0]),
        'condition': np.array(['Sunny', 'Moderate rain at times', 'Heavy snow'])
    }
    alpha, beta = weather_factors(weather, np.arange(3))
    suitability = np.array([1, 0.5 * 0.7, 0.05 * 0.5])
    assert alpha == pytest.approx(1 - 0.5 * (1 - suitability))
    assert beta == pytest.approx(1 + 0.3 * (1 - suitability))


class TestStrategies:
    """What trucks are told to do."""

    # Station 0 has many bikes and no users, station 1 is empty and busy, station 2 needs nothing
    dataset = make_dataset([[25, 0, 5]], spacing_km=2.0)
    model = known_model(dataset, [0.0, 3.0, 0.01], [0.0, 0.0, 0.0])

    def simulation(self, trucks=1, minutes=600, **fleet):
        requests = [(1, 2, minute, 10) for minute in range(60, 600, 20)]
        return Simulation(
            self.dataset, make_demand(requests, (0, 1, 1, 1, 1, 1)), 0, minutes, walking=None,
            fleet=Fleet(trucks=trucks, shift=(0, 24), **fleet)
        )

    def test_planner_brings_bikes_where_they_are_needed(self):
        simulation = self.simulation()
        result = simulation.run(Planner(self.model))
        first = result.truck_log[:2, [1, 5]]
        assert first[0, 0] == 0 and first[1, 0] == 1 and first[0, 1] == -first[1, 1] > 5
        assert result.summary()['served_share'] > 0.9
        assert simulation.run.__self__ is simulation

    def test_planner_knows_the_plans_of_other_trucks(self):
        simulation = self.simulation(trucks=2, capacity=20)
        planner = Planner(self.model)
        planner.prepare(simulation)
        stops = planner.decide(simulation, simulation.advance())
        simulation.send(0, stops)
        assert planned_changes(simulation).tolist() == [-stops[0][1], -stops[1][1], 0]
        second = simulation.advance()
        assert second == 1
        again = planner.decide(simulation, second)
        assert not isinstance(again, list) or again[0][1] < stops[0][1]

    def test_costs_can_stop_the_work(self):
        cheap = self.simulation().run(Planner(self.model, Goals(trip_value=10, km_cost=1)))
        expensive = self.simulation().run(Planner(self.model, Goals(trip_value=10, km_cost=100)))
        handled = self.simulation().run(Planner(self.model, Goals(trip_value=1, bike_cost=5)))
        assert len(cheap.truck_log) > 0
        assert len(expensive.truck_log) == len(handled.truck_log) == 0

    def test_simple_rule_moves_from_the_fullest_to_the_emptiest(self):
        result = self.simulation(capacity=4).run(SimpleRule())
        assert result.truck_log[:2, [1, 5]].tolist() == [[0, 4], [1, -4]]

    def test_random_moves_are_repeatable(self):
        logs = [self.simulation(trucks=2).run(RandomMoves(seed=3)).truck_log for _ in range(2)]
        assert len(logs[0]) > 0 and np.array_equal(*logs)

    def test_large_fleet_looks_less_far_ahead(self):
        memories = [memory_for(self.simulation(trucks=trucks)) for trucks in (1, 3)]
        assert memories[0] >= memories[1] >= 3

    def test_own_strategy_needs_only_one_method(self):
        class Ping(Strategy):
            def decide(self, simulation, truck):
                return [(0, 1), (2, -1)] if simulation.now < 100 else 60

        result = self.simulation().run(Ping())
        assert result.truck_log[:, 5].sum() == 0 and len(result.truck_log) > 2


def test_better_strategies_serve_more_people_in_warsaw():
    dataset = Dataset.load(WARSAW_FILE)
    start = dataset.minute('2023-06-12')
    minutes = 7 * 1440
    model = DemandModel(dataset, exclude=(start, start + minutes))
    demand = model.generate(start, start + minutes, 1)
    served = [
        Simulation(dataset, demand, start, minutes, fleet=Fleet(trucks=5)).run(strategy).summary()['served_share']
        for strategy in (None, RandomMoves(), SimpleRule(), Planner(model))
    ]
    assert served == sorted(served)
    assert served[3] > served[2] + 0.04 > served[0] + 0.08
