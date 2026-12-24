"""Tests of the simulation engine."""

import numpy as np
import pytest

from simulator import engine
from simulator.demand import recorded_demand
from simulator.simulation import Fleet, Simulation, Walking
from small_system import make_dataset, make_demand


def simulate(dataset, requests, minutes=120, usable=(0, 1), **options):
    options.setdefault('walking', None)
    return Simulation(dataset, make_demand(requests, usable), 0, minutes, **options)


class TestUsers:
    """Renting, riding and returning."""

    def test_bike_is_away_during_the_ride(self):
        dataset = make_dataset([[2, 0]])
        result = simulate(dataset, [(0, 1, 10, 25)], log_minutes=[10, 11, 34, 35]).run()
        assert result.outcome.tolist() == [engine.SERVED]
        assert result.log.tolist() == [[2, 0], [1, 0], [1, 0], [1, 1]]

    def test_no_bike_means_a_lost_trip(self):
        result = simulate(make_dataset([[1, 0]]), [(0, 1, 5, 10), (0, 1, 6, 10), (1, 0, 20, 5)]).run()
        assert result.outcome.tolist() == [engine.SERVED, engine.NO_BIKE, engine.SERVED]
        assert result.summary()['served_share'] == pytest.approx(2 / 3)

    def test_last_bikes_do_not_always_work(self):
        one_bike, two_bikes = 600, 100
        dataset = make_dataset([[1] * one_bike + [2] * two_bikes])
        requests = [(station, 0, 5, 10) for station in range(one_bike + two_bikes)]
        outcome = simulate(dataset, requests, usable=(0, 0.3, 1)).run().outcome
        assert (outcome[:one_bike] == engine.SERVED).mean() == pytest.approx(0.3, abs=0.05)
        assert set(outcome[:one_bike]) == {engine.SERVED, engine.NO_WORKING_BIKE}
        assert (outcome[one_bike:] == engine.SERVED).all()

    def test_walking_to_a_neighbour(self):
        """The station is empty, the nearest one with bikes is 1 km away (15 minutes along the streets)."""
        dataset = make_dataset([[0, 0, 3]], spacing_km=0.5)
        everybody = Walking(share=1.0, scale_km=1e9)
        result = simulate(dataset, [(0, 1, 10, 20)], walking=everybody, log_minutes=[24, 26, 46]).run()
        assert result.outcome.tolist() == [engine.SERVED_NEARBY]
        assert result.rented_at.tolist() == [2]
        assert result.log.tolist() == [[0, 0, 3], [0, 0, 2], [0, 1, 2]]

    def test_somebody_else_takes_the_bike_first(self):
        dataset = make_dataset([[0, 1]], spacing_km=1.0)
        result = simulate(
            dataset, [(0, 1, 10, 20), (1, 0, 15, 100)], walking=Walking(share=1.0, scale_km=1e9)
        ).run()
        assert result.outcome.tolist() == [engine.NO_BIKE, engine.SERVED]

    def test_full_station_only_matters_with_a_limit(self):
        dataset = make_dataset([[5, 2, 0]], racks=2)
        requests = [(0, 1, 0, 10)]
        free = simulate(dataset, requests).run()
        assert free.log[-1].tolist() == [4, 3, 0]
        limited = simulate(dataset, requests, rack_limit=1.0).run()
        assert limited.redirected.tolist() == [1]
        assert limited.log[-1].tolist() == [4, 2, 1]  # station 0 is full as well
        assert limited.summary()['no_rack_share'] == 1.0


class TestRecords:
    """The recorded past can be repeated."""

    def test_operator_and_other_changes(self):
        dataset = make_dataset(
            [[6, 0, 1], [2, 0, 0], [1, 3, 0], [1, 3, 1]],
            trips=[(0, 1, 0, 10)] * 3 + [(0, 1, 5, 40)], relocated=[True, True, True, False]
        )
        # Besides the trips, one bike vanished from station 0 and one was away from station 2 for a while
        users = recorded_demand(dataset, 0, 20)
        assert len(users) == 1
        result = Simulation(dataset, users, 0, 20, operator=True, walking=None, log_minutes=[0, 5, 10, 15]).run()
        assert np.array_equal(result.log, dataset.reading_bikes)
        assert result.relocated == 3

        without = Simulation(dataset, users, 0, 20, walking=None, log_minutes=[10]).run()
        assert without.log.tolist() == [[4, 0, 0]] and without.relocated == 0

    def test_bikes_on_the_road_at_the_start(self):
        dataset = make_dataset([[3, 0]] * 13, trips=[(0, 1, 0, 60)])
        dataset.other_changes = tuple(np.zeros(0, dtype=np.int64) for _ in range(3))
        result = Simulation(dataset, make_demand([]), 30, 60, walking=None, log_minutes=[29, 30]).run()
        assert result.log.tolist() == [[3, 0], [3, 1]]

    def test_random_history_is_repeated_exactly(self):
        """Any trips and changes: the replay gives every reading back."""
        generator = np.random.default_rng(3)
        n_stations, n_readings = 6, 200
        bikes, trips, on_road = np.full(n_stations, 8), [], []
        readings = []
        for reading in range(n_readings):
            for trip in [trip for trip in on_road if trip[3] == reading]:
                bikes[trip[1]] += 1
                on_road.remove(trip)
            readings.append(bikes.copy())
            for station in range(n_stations):
                for _ in range(min(bikes[station], generator.poisson(0.4))):
                    trip = (station, generator.integers(n_stations), reading, reading + generator.integers(1, 9))
                    bikes[station] -= 1
                    on_road.append(trip)
                    if trip[0] != trip[1]:  # round trips are not recorded as trips
                        trips.append(trip)
        trips = [(a, b, start * 5, end * 5) for a, b, start, end in trips]
        dataset = make_dataset(readings, trips, relocated=generator.random(len(trips)) < 0.2)
        minutes = (n_readings - 1) * 5
        result = Simulation(
            dataset, recorded_demand(dataset, 0, minutes), 0, minutes, operator=True, walking=None,
            log_minutes=dataset.reading_minutes[:-1]
        ).run()
        assert len(dataset.other_changes[0]) > 0
        assert result.lost.sum() == 0 and result.other_lost == 0
        assert np.array_equal(result.log, dataset.reading_bikes[:-1])


class Plan:
    """A strategy that carries out a fixed list of orders."""

    def __init__(self, *orders):
        self.orders = list(orders)
        self.asked = []

    def prepare(self, simulation):
        pass

    def decide(self, simulation, truck):
        self.asked.append((simulation.now, truck))
        return self.orders.pop(0) if self.orders else None


class TestTrucks:
    """Driving, loading and working hours."""

    # Stations every 5 km along a street: 12 minutes at 25 km/h
    fleet = dict(speed_kmh=25, street_factor=1.0, stop_minutes=2, bike_minutes=0.5, shift=(0, 24))

    def system(self, bikes):
        return make_dataset([bikes], spacing_km=5.0)

    def depot(self, dataset, station=0):
        return dataset.lat[station], dataset.lon[station]

    def test_one_job_step_by_step(self):
        dataset = self.system([10, 0])
        plan = Plan([(0, 6), (1, -6)])
        result = simulate(
            dataset, [], fleet=Fleet(trucks=1, depot=self.depot(dataset), **self.fleet), log_minutes=[0, 1, 21, 22]
        ).run(plan)
        # At station 0 from the start: 2 + 6 * 0.5 = 5 minutes, 12 minutes of driving, 5 minutes of unloading
        assert result.log.tolist() == [[10, 0], [4, 0], [4, 0], [4, 6]]
        stops = result.truck_log[:2]
        assert stops[:, 1:5].round(3).tolist() == [[0, 0, 0, 5], [1, 5, 17, 22]]
        assert stops[:, 5:8].round(2).tolist() == [[6, 6, 0], [-6, 0, 5]]
        assert plan.asked[1][0] == 22

    def test_capacity_and_empty_stations_limit_the_load(self):
        dataset = self.system([30, 2, 0])
        fleet = Fleet(trucks=1, capacity=8, depot=self.depot(dataset), **self.fleet)
        result = simulate(dataset, [], minutes=300, fleet=fleet).run(Plan([(1, 5), (0, 20), (2, -20)]))
        assert result.truck_log[:3, 5].tolist() == [2, 6, -8]
        assert result.log[-1].tolist() == [24, 0, 8]
        assert result.summary()['relocated_a_day'] == pytest.approx(8 * 1440 / 300)

    def test_new_work_starts_only_during_the_shift(self):
        dataset = make_dataset([[5, 5]], start='2023-06-05 00:00', spacing_km=5.0)  # 02:00 of the local time
        fleet = Fleet(trucks=2, depot=self.depot(dataset), **{**self.fleet, 'shift': (3, 5)})
        plan = Plan()
        simulate(dataset, [], minutes=1440, fleet=fleet).run(plan)
        assert plan.asked[:2] == [(60, 0), (60, 1)]
        assert max(minute for minute, _ in plan.asked) < 180

    def test_daily_limit_and_return_to_the_depot(self):
        dataset = self.system([50, 0])
        fleet = Fleet(trucks=1, max_km=9, depot=self.depot(dataset), **self.fleet)
        orders = [[(0, 5), (1, -5)] for _ in range(10)]
        result = simulate(dataset, [], minutes=2 * 1440, fleet=fleet).run(Plan(*orders))
        # Each day: 5 km there and 5 km back for the next load, which exceeds the limit, then the last delivery
        loaded = result.truck_log[result.truck_log[:, 5] > 0]
        assert np.histogram(loaded[:, 3], [0, 1440, 2880])[0].tolist() == [2, 2]
        assert result.truck_log[-1, 1] == 2  # the depot has the number after the last station

    def test_long_log_does_not_disturb_the_simulation(self):
        """The log grows during the simulation."""
        dataset = make_dataset([[500, 0]], spacing_km=0.1)
        fleet = Fleet(trucks=3, **{**self.fleet, 'stop_minutes': 0, 'bike_minutes': 0.5})
        orders = [[(0, 1), (1, -1), (1, 1), (0, -1)] for _ in range(3000)]
        result = simulate(dataset, [], minutes=3000, fleet=fleet, log_minutes=[2999]).run(Plan(*orders))
        assert len(result.truck_log) > 2048
        on_board = result.truck_log[:, 5].sum()
        assert result.log[-1].sum() + on_board == 500

    def test_too_many_stops_are_refused(self):
        with pytest.raises(ValueError):
            simulate(self.system([1, 1]), [], fleet=Fleet(trucks=1)).send(0, [(0, 1)] * (engine.MAX_STOPS + 1))


def test_bikes_never_vanish_or_multiply():
    """Users, walking, racks, broken bikes and trucks together."""
    generator = np.random.default_rng(5)
    n_stations, minutes = 12, 3000
    dataset = make_dataset([generator.integers(0, 15, n_stations)], spacing_km=0.4, racks=12)
    # Everybody is back before the end
    requests = np.column_stack([
        generator.integers(n_stations, size=(4000, 2)), generator.integers(minutes - 500, size=4000),
        generator.integers(2, 60, size=4000)
    ])
    orders = [[(int(generator.integers(n_stations)), 7), (int(generator.integers(n_stations)), -7)] for _ in range(500)]
    options = dict(minutes=minutes, usable=(0, 0.4, 0.8, 1), walking=Walking(), rack_limit=1.0)
    simulation = simulate(dataset, requests, fleet=Fleet(trucks=3, shift=(0, 24)), **options)
    result = simulation.run(Plan(*orders))

    assert (result.log >= 0).all()
    assert simulation.state.bikes.sum() + simulation.trucks.load.sum() == dataset.reading_bikes.sum()
    outcomes = {engine.SERVED, engine.SERVED_NEARBY, engine.NO_BIKE, engine.NO_WORKING_BIKE}
    assert set(result.outcome) == outcomes

    # The same people come whatever the trucks do, and the same simulation gives the same result
    still = [simulate(dataset, requests, **options) for _ in range(2)]
    assert np.array_equal(still[0].requests.luck, simulation.requests.luck)
    assert np.array_equal(still[0].run().outcome, still[1].run().outcome)
    assert not np.array_equal(still[0].result().outcome, result.outcome)
