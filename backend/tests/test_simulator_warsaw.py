"""Tests of the simulator on the real data set of Warsaw, which is part of the repository."""

import json
import zipfile

import numpy as np
import pytest

from simulator import warsaw
from simulator.dataset import UNKNOWN, Dataset
from simulator.demand import DemandModel, recorded_demand
from simulator.simulation import Simulation


@pytest.fixture(scope='module')
def warsaw_data():
    return Dataset.load(warsaw.WARSAW_FILE)


def test_repaired_days_are_ordinary_days(warsaw_data):
    """On 10-11 October 2023 the source repeated an old state, which gave over 200,000 false trips."""
    raw = warsaw_data.notes['days_with_frozen_readings']
    day = warsaw_data.local_time(warsaw_data.trip_start).strftime('%Y-%m-%d')
    for date in ('2023-10-10', '2023-10-11'):
        assert raw[date]['raw_trips'] > 80000
        assert 8000 < (day == date).sum() < 16000


@pytest.mark.parametrize('first_day', ['2023-06-05', '2023-10-09'])
def test_recorded_week_is_repeated_exactly(warsaw_data, first_day):
    """Also the week with the rebuilt trips."""
    start = warsaw_data.minute(first_day)
    minutes = 7 * 1440
    readings = (warsaw_data.reading_minutes >= start) & (warsaw_data.reading_minutes < start + minutes)
    result = Simulation(
        warsaw_data, recorded_demand(warsaw_data, start, start + minutes), start, minutes, operator=True, walking=None,
        log_minutes=warsaw_data.reading_minutes[readings] - start
    ).run()
    recorded = warsaw_data.reading_bikes[readings]
    known = recorded != UNKNOWN
    assert np.array_equal(result.log[known], recorded[known])
    assert result.summary()['served_share'] == 1.0


def test_users_and_the_operator_work_at_different_hours(warsaw_data):
    """The hour was not used to tell them apart."""
    hour, _ = warsaw_data.hour_and_day_type(warsaw_data.trip_start)
    night, evening = (hour >= 1) & (hour < 5), (hour >= 16) & (hour < 20)
    operator = warsaw_data.trip_relocated
    assert night[operator].mean() > 5 * night[~operator].mean()
    assert evening[operator].mean() < 0.4 * evening[~operator].mean()


def test_random_week_resembles_the_recorded_one(warsaw_data):
    start = warsaw_data.minute('2023-06-12')
    end = start + 7 * 1440
    model = DemandModel(warsaw_data, exclude=(start, end))
    wanted, rented = model.demand_and_rentals()
    assert 0.2 < 1 - rented.sum() / wanted.sum() < 0.35  # hidden demand

    result = Simulation(warsaw_data, model.generate(start, end, 1), start, end - start, operator=True, seed=1).run()
    recorded = len(recorded_demand(warsaw_data, start, end))
    assert result.served.sum() == pytest.approx(recorded, rel=0.08)


def test_data_set_is_built_from_raw_archives(tmp_path, monkeypatch):
    """The builder reads the same formats as the raw files in the repository."""
    def archive(name, file, text):
        with zipfile.ZipFile(tmp_path / name, 'w') as output:
            output.writestr(file, text)

    stations = [{'uid': str(uid), 'name': f'Station {uid} ', 'geoCoords': {'lat': 52.2 + uid / 100, 'lng': 21.0}}
                for uid in (1, 2)]
    archive('output_1.zip', 'output_1.json', json.dumps({'stations_data': stations}))
    archive('bikeRacks.zip', 'bikeRacks.json', json.dumps([{'uid': '1', 'bikeRacks': 10}, {'uid': '2', 'bikeRacks': 6}]))
    archive('attributes.zip', 'attributes.geojson', json.dumps({'features': [
        {'properties': {'uid': uid, 'lat': 52.0, 'lon': 21.0, 'pop_2023': uid * 100.0}} for uid in (1, 2)]}))
    archive('weather.zip', 'weather.csv', ''.join(
        f'2023-06-{day:02d} {hour:02d}:00,52.2,{lon},{hour + lon - 21},Sunny,0.0,5.0\n'
        for day in (5, 6) for hour in range(24) for lon in (21, 23)))
    archive('stations.zip', 'stations.json', json.dumps({
        '2023-06-05 10:00:00': {'1': 3, '2': 1}, '2023-06-05 10:10:00': {'1': 2, '2': 2},
        '2023-06-05 10:05:00': {'1': 2, '2': 1}
    }, indent=4))
    archive('trips.zip', 'trips.json', json.dumps({'777': [
        {'from': '1', 'to': '2', 'departure_time': '2023-06-05T10:00:00', 'arrival_time': '2023-06-05T10:10:00'}
    ]}, indent=4))
    monkeypatch.setattr(warsaw, 'DATA_DIR', str(tmp_path))

    dataset = warsaw.build()
    assert dataset.station_names.tolist() == ['Station 1', 'Station 2']
    assert dataset.racks.tolist() == [10, 6]
    assert dataset.reading_minutes.tolist() == [600, 605, 610]
    assert dataset.reading_bikes.tolist() == [[3, 1], [2, 1], [2, 2]]
    trip = (dataset.trip_from[0], dataset.trip_to[0], dataset.trip_start[0], dataset.trip_end[0])
    assert trip == (0, 1, 600, 610) and not dataset.trip_relocated.any()
    # 10:00 in UTC is 12:00 in Warsaw; the mean of two places
    assert dataset.weather['temperature'][10] == 13.0
    assert dataset.features['pop_2023'].tolist() == [100, 200]
