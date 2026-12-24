"""Tests of the preparation of raw records."""

import numpy as np

from simulator.cleaning import (
    find_frozen_readings, group_trips, possible_trips, rebuild_trips, relocation_probability
)


class TestFrozenReadings:
    """The source sometimes repeats an old state."""

    def busy_readings(self, n_readings=60, n_stations=40):
        generator = np.random.default_rng(1)
        steps = generator.integers(-1, 2, size=(n_readings, n_stations))
        return (20 + np.cumsum(steps, axis=0)).astype(np.int16)

    def test_old_state_mixed_with_the_current_one(self):
        readings = self.busy_readings()
        old = readings[10].copy()
        frozen_at = [20, 23, 24, 30]
        readings[frozen_at] = old
        frozen = find_frozen_readings(readings, np.zeros(len(readings)))
        assert list(np.nonzero(frozen)[0]) == frozen_at

    def test_nothing_happens_at_night(self):
        """Without any traffic the state may stay the same for hours."""
        readings = np.tile(np.arange(40, dtype=np.int16), (20, 1))
        assert not find_frozen_readings(readings, np.zeros(20)).any()


class TestRebuiltTrips:
    """Trips are built again from the good readings only."""

    def rebuild(self, trips, good):
        columns = np.array(trips, dtype=np.int64).T
        return rebuild_trips(*columns, np.array(good, dtype=bool))[:, :4].tolist()

    def test_old_state_makes_a_bike_jump_there_and_back(self):
        # The bike went from 1 to 2, then two frozen readings (4 and 6) showed it at station 1 again
        trips = [(7, 1, 2, 1, 3), (7, 2, 1, 3, 4), (7, 1, 2, 4, 5), (7, 2, 1, 5, 6), (7, 1, 2, 6, 7), (7, 2, 3, 8, 9)]
        good = [1, 1, 1, 1, 0, 1, 0, 1, 1, 1]
        assert self.rebuild(trips, good) == [[1, 2, 1, 3], [2, 3, 8, 9]]

    def test_good_readings_change_nothing(self):
        trips = [(1, 5, 6, 0, 2), (1, 6, 5, 3, 4), (2, 5, 6, 1, 2), (2, 7, 5, 5, 6)]
        assert self.rebuild(trips, [1] * 7) == [list(trip[1:]) for trip in trips]

    def test_times_move_to_the_nearest_good_readings(self):
        assert self.rebuild([(1, 5, 6, 2, 4), (1, 6, 7, 8, 9)], [1, 1, 0, 1, 0, 1, 1, 1, 1, 1]) == [
            [5, 6, 1, 5], [6, 7, 8, 9]
        ]

    def test_no_more_bikes_than_in_the_reading(self):
        bikes = np.array([[2, 0], [-1, 5]])
        possible = possible_trips(np.array([0, 0, 0, 1, 0]), np.array([0, 0, 0, 0, 1]), bikes)
        assert possible.tolist() == [True, True, False, False, True]  # -1: the reading does not know


class TestRelocations:
    """Bikes moved by the operator travel together."""

    def test_loading_takes_more_than_one_reading(self):
        group = group_trips(
            np.array([1, 1, 1, 1, 2]), np.array([3, 3, 3, 3, 3]), np.array([0, 5, 5, 40, 0]), np.array([50, 50, 55, 90, 50])
        )
        assert group[0] == group[1] == group[2]
        assert len({group[0], group[3], group[4]}) == 3

    def test_two_ways_of_moving_bikes_are_told_apart(self):
        generator = np.random.default_rng(1)

        def groups(n, bikes, distance, minutes, left, found, popularity):
            return {
                'bikes': generator.integers(*bikes, size=n), 'distance_km': generator.uniform(*distance, size=n),
                'minutes': generator.integers(*minutes, size=n), 'bikes_left': generator.integers(*left, size=n),
                'bikes_found': generator.integers(*found, size=n), 'popularity': generator.uniform(*popularity, size=n),
                'companions': np.zeros(n, dtype=int)
            }

        parts = [
            groups(5000, (1, 2), (0.3, 3), (5, 30), (1, 15), (0, 15), (0, 5)),     # single riders
            groups(300, (3, 6), (0.3, 3), (5, 30), (3, 15), (0, 15), (0, 5)),      # friends
            groups(300, (3, 6), (2, 9), (40, 120), (12, 40), (0, 3), (0, 0.3)),    # small loads of the operator
            groups(400, (6, 12), (2, 9), (40, 120), (12, 40), (0, 3), (0, 0.3))    # large loads
        ]
        together = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
        probability = relocation_probability(together)

        assert (probability[:5000] == 0).all()
        assert (probability[5000:5300] < 0.5).mean() > 0.95
        assert (probability[5300:5600] > 0.5).mean() > 0.95
        assert (probability[5600:] > 0.5).mean() > 0.95
