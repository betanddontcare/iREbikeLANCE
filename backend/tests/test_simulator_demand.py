"""Tests of the demand model."""

import numpy as np
import pytest

from simulator.demand import DemandModel, fit_poisson, recorded_demand
from simulator.simulation import Simulation
from small_system import make_dataset, make_demand


def observed_system(rate, usable, days=28, bikes_at_start=6, delivery=6, seed=1, busy_days=None):
    """Simulate a system with known demand and write down what a record of it would show.

    rate: people per hour at each station; every four hours the operator brings each station up to `delivery` bikes.
    """
    generator = np.random.default_rng(seed)
    n_stations, minutes = len(rate), days * 1440
    level = np.ones(days) if busy_days is None else busy_days
    count = generator.poisson(np.outer(np.repeat(level, 24), rate))
    hour, origin = np.nonzero(count)
    hour, origin = np.repeat(hour, count[hour, origin]), np.repeat(origin, count[hour, origin])
    start = hour * 60 + generator.integers(60, size=len(hour))
    destination = (origin + generator.integers(1, n_stations, size=len(hour))) % n_stations
    demand = make_demand(np.column_stack([origin, destination, start, np.full(len(hour), 20)]), usable)

    empty = make_dataset([[bikes_at_start] * n_stations])
    simulation = Simulation(empty, demand, 0, minutes, walking=None, log_minutes=np.arange(0, minutes, 5), seed=seed)
    simulation.world = simulation.world._replace(horizon=240)
    while True:
        simulation.advance()
        if simulation.world.horizon >= minutes:
            break
        simulation.state.bikes[:] = np.where(
            generator.random(n_stations) < 0.7, delivery, simulation.state.bikes
        )
        simulation.world = simulation.world._replace(horizon=simulation.world.horizon + 240)
    result = simulation.result()

    served = result.served
    starts, ends = demand.start[served] // 5 * 5, (demand.start[served] + demand.duration[served] + 4) // 5 * 5
    trips = np.column_stack([demand.origin[served], demand.destination[served], starts, ends])
    dataset = make_dataset(result.log, trips, start='2023-06-05 00:00')
    return dataset, count


class TestHiddenDemand:
    """Records show only those who got a bike."""

    rate = np.array([0.5, 1.0, 2.0, 4.0, 1.0, 0.3, 3.0, 1.5])
    usable = np.array([0, 0.4, 0.8, 1.0, 1.0, 1.0])

    def test_real_demand_is_recovered_from_the_records(self):
        dataset, count = observed_system(self.rate, self.usable)
        rentals = np.bincount(dataset.trip_from, minlength=len(self.rate)) / (28 * 24)
        assert rentals[3] < 0.8 * self.rate[3]  # the busiest station is often empty

        model = DemandModel(dataset)
        assert model.rate.mean(axis=0) == pytest.approx(self.rate, rel=0.12)
        assert model.usable[1:3] == pytest.approx(self.usable[1:3], abs=0.07)
        wanted, rented = model.demand_and_rentals()
        assert wanted.sum() == pytest.approx(count.sum(), rel=0.04)
        assert rented.sum() == pytest.approx(len(dataset.trip_start), rel=0.01)

    def test_busy_days(self):
        level = np.tile([0.6, 1.4], 14)
        dataset, _ = observed_system(self.rate, self.usable, busy_days=level)
        model = DemandModel(dataset)
        by_day = model.intensity[:28 * 24].reshape(28, 24).mean(axis=1)
        assert np.corrcoef(by_day, level)[0, 1] > 0.95

    def test_excluded_days_do_not_influence_the_model(self):
        dataset, _ = observed_system(self.rate, self.usable, days=14)
        changed, _ = observed_system(self.rate, self.usable, days=14)
        last_day = changed.trip_start >= 13 * 1440
        changed.trip_from = np.where(last_day, 0, changed.trip_from)
        period = (13 * 1440, 14 * 1440)
        models = [DemandModel(data, exclude=period) for data in (dataset, changed)]
        assert np.array_equal(models[0].rate, models[1].rate)
        assert not np.allclose(DemandModel(dataset).rate, DemandModel(changed).rate)


@pytest.fixture(scope='module')
def model():
    rate = np.array([1.0, 2.0, 4.0])
    return DemandModel(observed_system(rate, np.array([0, 1.0, 1, 1, 1, 1]), delivery=20)[0])


class TestRandomDays:
    """New days drawn from the model."""

    def test_drawn_like_recorded(self, model):
        draws = [model.generate(0, 28 * 1440, seed) for seed in range(20)]
        wanted, _ = model.demand_and_rentals()
        assert np.mean([len(demand) for demand in draws]) == pytest.approx(wanted.sum(), rel=0.02)
        demand = draws[0]
        assert (np.diff(demand.start) >= 0).all() and demand.start.min() >= 0 and demand.start.max() < 28 * 1440
        assert (demand.destination != demand.origin).all()
        # 20 minutes in reality; records round it up to whole readings
        assert demand.duration.mean() == pytest.approx(20, abs=1.5)

    def test_seed_scale_and_stations(self, model):
        base = model.generate(0, 7 * 1440, 1)
        assert np.array_equal(base.start, model.generate(0, 7 * 1440, 1).start)
        assert not np.array_equal(base.start[:50], model.generate(0, 7 * 1440, 2).start[:50])
        assert len(model.generate(0, 7 * 1440, 1, scale=2.0)) == pytest.approx(2 * len(base), rel=0.1)
        closed = model.generate(0, 7 * 1440, 1, rate_factor=np.array([1, 0, 1]))
        assert set(closed.origin) == {0, 2}

    def test_part_of_an_hour(self, model):
        demand = model.generate(90, 150, 1)
        assert demand.start.min() >= 0 and demand.start.max() < 60


def test_recorded_demand_leaves_out_relocations():
    dataset = make_dataset(
        [[5, 5]] * 5, trips=[(0, 1, 0, 10), (1, 0, 5, 20), (0, 1, 10, 20)], relocated=[False, True, False]
    )
    demand = recorded_demand(dataset, 5, 15)
    assert (demand.origin.tolist(), demand.start.tolist(), demand.duration.tolist()) == ([0], [5], [10])


def test_poisson_regression_finds_the_coefficients():
    generator = np.random.default_rng(1)
    terms = np.column_stack([np.ones(3000), generator.normal(size=3000), generator.random(3000) < 0.2])
    expected = generator.uniform(20, 200, size=3000)
    counts = generator.poisson(expected * np.exp(terms @ [0.1, 0.4, -0.6]))
    assert fit_poisson(terms, counts, expected) == pytest.approx([0.1, 0.4, -0.6], abs=0.02)
