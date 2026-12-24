"""Tests of the simulator's data set."""

import numpy as np
import pytest

from simulator.dataset import UNKNOWN, Dataset
from small_system import make_dataset


class TestTime:
    """The time axis is in UTC; hours and days are read from the local clock."""

    def test_local_clock_and_the_autumn_change(self):
        dataset = make_dataset([[1]], start='2023-10-28 00:00')
        assert str(dataset.local_time(0)) == '2023-10-28 02:00:00'
        assert dataset.minute('2023-10-28 02:00') == 0
        # The clocks went back on 29 October, so that day had 25 hours
        assert dataset.minute('2023-10-30') - dataset.minute('2023-10-29') == 25 * 60
        hours, _ = dataset.hour_and_day_type([dataset.minute('2023-10-28 08:00'), dataset.minute('2023-10-30 08:00')])
        assert list(hours) == [8, 8]

    def test_free_days_are_weekends_and_holidays(self):
        dataset = make_dataset([[1]], start='2023-06-05 00:00', holidays=('2023-06-08',))
        days = [dataset.minute(f'2023-06-{day:02d} 12:00') for day in range(6, 13)]
        _, is_free = dataset.hour_and_day_type(days)
        assert list(is_free) == [False, False, True, False, True, True, False]


class TestState:
    """Bikes at stations at any moment."""

    def test_missing_station_keeps_its_last_known_state(self):
        dataset = make_dataset([[4, 2], [UNKNOWN, 3], [UNKNOWN, 1]])
        assert list(dataset.bikes_at(10)) == [4, 1]

    def test_bikes_that_left_after_the_reading_are_gone(self):
        dataset = make_dataset([[4, 2], [2, 2]], trips=[(0, 1, 0, 60)])
        assert list(dataset.bikes_at(0)) == [4, 2]
        assert list(dataset.bikes_at(3)) == [2, 2]  # one in the trip, one without any trace

    def test_no_state_before_the_first_reading(self):
        with pytest.raises(ValueError):
            make_dataset([[1]], reading_minutes=np.array([5])).bikes_at(4)


class TestOtherChanges:
    """Changes in the readings that trips do not explain."""

    def test_trips_and_other_changes_add_up_to_the_readings(self):
        dataset = make_dataset([[5, 0], [3, 0], [3, 1], [4, 1]], trips=[(0, 1, 0, 10)])
        minutes, stations, changes = dataset.other_changes
        assert list(zip(minutes, stations, changes)) == [(0, 0, -1), (15, 0, 1)]

    def test_station_missing_from_some_readings(self):
        """A bike that came in the meantime is there for the trip that needs it."""
        dataset = make_dataset([[0, 3], [UNKNOWN, 3], [0, 4]], trips=[(0, 1, 5, 10)])
        minutes, stations, changes = dataset.other_changes
        assert list(zip(minutes, stations, changes)) == [(1, 0, 1)]


def test_saved_file_gives_the_same_data(tmp_path):
    dataset = make_dataset(
        [[4, 2], [UNKNOWN, 3], [3, 250]], trips=[(1, 0, 5, 300), (0, 1, 0, 10)], relocated=[True, False],
        weather={'temperature': np.array([1.5, 2.5])}, features={'population': np.array([10.0, 20.0])},
        holidays=('2023-06-08',), notes={'raw_trips': 2}
    )
    dataset.save(tmp_path / 'system.npz')
    loaded = Dataset.load(tmp_path / 'system.npz')

    assert (loaded.name, loaded.timezone, loaded.start) == (dataset.name, dataset.timezone, dataset.start)
    assert (loaded.holidays, loaded.notes) == (dataset.holidays, dataset.notes)
    assert np.array_equal(loaded.reading_bikes, dataset.reading_bikes)
    assert np.array_equal(loaded.station_names, dataset.station_names)
    trips = np.column_stack([loaded.trip_from, loaded.trip_to, loaded.trip_start, loaded.trip_end, loaded.trip_relocated])
    assert trips.tolist() == [[0, 1, 0, 10, 0], [1, 0, 5, 300, 1]]  # sorted by time
    assert np.array_equal(loaded.weather['temperature'], [1.5, 2.5])
    assert np.array_equal(loaded.features['population'], [10, 20])
