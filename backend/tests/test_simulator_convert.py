"""Tests of data from other cities."""

import json

import numpy as np
import pandas as pd
import pytest

from simulator import agents
from simulator.__main__ import main as simulator
from simulator.convert import convert, find_relocations, main
from simulator.dataset import Dataset
from simulator.demand import DemandModel, recorded_demand
from simulator.scenario import Laboratory, Scenario, default_scenario
from simulator.simulation import Fleet, Simulation
from tests.small_system import make_dataset

# Two trips in the form published by many cities: New York, Chicago, Washington...
PUBLISHED = '''ride_id,rideable_type,started_at,ended_at,start_station_name,start_station_id,end_station_name,end_station_id,start_lat,start_lng,end_lat,end_lng,member_casual
A,classic,2024-05-06 08:00:30,2024-05-06 08:10:10,First St,5905.12,Park & Lake,JC014,40.700,-74.000,40.710,-74.010,member
B,classic,2024-05-07 09:00:00,2024-05-07 09:15:00,Park & Lake,JC014,First St,5905.12,40.712,-74.010,40.702,-74.000,casual
C,electric,2024-05-07 10:00:00,2024-05-07 10:05:00,,,First St,5905.12,40.700,-74.000,40.700,-74.000,member
D,classic,2024-05-07 11:00:00,2024-05-09 11:05:00,First St,5905.12,First St,5905.12,40.700,-74.000,40.700,-74.000,member
'''


# The same two trips in other published forms: Oslo (times with a zone) and New York before 2021
OSLO = '''started_at,ended_at,duration,start_station_id,start_station_name,start_station_description,start_station_latitude,start_station_longitude,end_station_id,end_station_name,end_station_description,end_station_latitude,end_station_longitude
2024-05-06 12:00:30.135000+00:00,2024-05-06 12:10:10+00:00,580,5905.12,First St,by the park,40.700,-74.000,JC014,Park & Lake,,40.710,-74.010
2024-05-07 13:00:00+00:00,2024-05-07 13:15:00.500000+00:00,900,JC014,Park & Lake,,40.712,-74.010,5905.12,First St,by the park,40.702,-74.000
'''
OLD_NEW_YORK = '''"tripduration","starttime","stoptime","start station id","start station name","start station latitude","start station longitude","end station id","end station name","end station latitude","end station longitude","bikeid"
"580","2024-05-06 08:00:30.1350","2024-05-06 08:10:10.0000","5905.12","First St","40.700","-74.000","JC014","Park & Lake","40.710","-74.010","1"
"900","2024-05-07 09:00:00.0000","2024-05-07 09:15:00.0000","JC014","Park & Lake","40.712","-74.010","5905.12","First St","40.702","-74.000","2"
'''


def write(folder, **files):
    """Files given by names without the extension; dictionaries become JSON files."""
    for name, content in files.items():
        if isinstance(content, dict):
            (folder / f'{name}.json').write_text(json.dumps(content), encoding='utf-8')
        else:
            (folder / f'{name}.csv').write_text(content, encoding='utf-8')
    return str(folder)


SYSTEM = {'name': 'New York', 'timezone': 'America/New_York'}


class TestTripsOnly:

    def test_published_form(self, tmp_path):
        data = convert(write(tmp_path, system=SYSTEM, trips=PUBLISHED))
        assert list(data.station_ids) == ['5905.12', 'JC014'] and list(data.station_names) == ['First St', 'Park & Lake']
        assert data.lat[0] == pytest.approx(40.700) and data.lat[1] == pytest.approx(40.711)
        # C has no first station and D is too long
        assert (data.trip_from.tolist(), data.trip_to.tolist()) == ([0, 1], [1, 0])
        assert str(data.local_time(int(data.trip_start[0]))) == '2024-05-06 08:00:00'
        assert (data.trip_end - data.trip_start).tolist() == [11, 15]  # whole minutes that contain the trip
        assert not data.known_bikes and data.other_changes[0].size == 0
        assert data.bikes_at(5000).tolist() == [10, 10]
        assert data.notes['trips_in_files'] == 4 and data.notes['stations_without_racks'] == 2

    @pytest.mark.parametrize('trips', [OSLO, OLD_NEW_YORK], ids=['Oslo', 'New York before 2021'])
    def test_other_published_forms(self, tmp_path, trips):
        data = convert(write(tmp_path, system=SYSTEM, trips=trips))
        assert list(data.station_names) == ['First St', 'Park & Lake'] and data.lat[1] == pytest.approx(40.711)
        assert (data.trip_from.tolist(), data.trip_to.tolist()) == ([0, 1], [1, 0])
        assert [str(moment) for moment in data.local_time(data.trip_start)] == ['2024-05-06 08:00:00', '2024-05-07 09:00:00']

    def test_saved_and_read(self, tmp_path):
        folder = write(tmp_path, system={**SYSTEM, 'bikes_only_in_racks': True, 'currency': 'USD'}, trips=PUBLISHED)
        assert main([folder, str(tmp_path / 'city.npz')]) == 0
        data = Dataset.load(tmp_path / 'city.npz')
        assert not data.known_bikes and data.notes['currency'] == 'USD' and data.trip_from.tolist() == [0, 1]
        scenario = default_scenario(data)
        assert scenario.rack_limit == 1.0 and (scenario.start, scenario.days) == ('2024-05-06', 1)

    @pytest.mark.parametrize('field,form', [('short_name', 2), ('name', 3), ('station_id', 2)])
    def test_stations_from_gbfs(self, tmp_path, field, form):
        """Trips may name stations by any field of GBFS, and version 3 writes names as lists of translations."""
        def station(number, identifier, name, capacity):
            names = {'station_id': f'uuid-{number}', 'short_name': f'x{number}', 'name': name, field: identifier}
            if form == 3:
                names = {key: value if key == 'station_id' else [{'text': value, 'language': 'en'}] for key, value in names.items()}
            return {**names, 'lat': 40.7 + number / 100, 'lon': -74.0, 'capacity': capacity}

        stations = [station(0, 'JC014', 'Park', 31), station(1, '5905.12', 'First', 19), station(2, 'Z9', 'Unused', None)]
        folder = write(tmp_path, system=SYSTEM, trips=PUBLISHED, station_information={'data': {'stations': stations}})
        data = convert(folder)
        assert data.station_ids.tolist() == ['JC014', '5905.12', 'Z9'] and data.racks.tolist() == [31, 19, 20]
        assert data.trip_from.tolist() == [1, 0]

    def test_simulated(self, tmp_path):
        """Without readings the demand is the recorded trips, and trucks can still be compared."""
        draw = np.random.default_rng(1)
        rows = []
        for day in pd.date_range('2024-05-06', periods=14):
            for hour, (origin, destination) in ((8, (0, 1)), (17, (2, 1))):
                for _ in range(30):
                    start = day + pd.Timedelta(hours=hour, minutes=int(draw.integers(60)))
                    rows.append((origin, destination, start.isoformat(), (start + pd.Timedelta(minutes=12)).isoformat()))
        trips = pd.DataFrame(rows, columns=['from', 'to', 'start', 'end']).to_csv(index=False)
        stations = 'id,name,lat,lon,racks,bikes\n0,Homes,40.70,-74.00,30,20\n1,Offices,40.71,-74.00,30,5\n2,School,40.72,-74.00,30,20\n'
        data = convert(write(tmp_path, system=SYSTEM, trips=trips, stations=stations))
        assert data.bikes_at(0).tolist() == [20, 5, 20]
        model = DemandModel(data)
        assert model.usable.tolist() == [0, 1, 1, 1, 1, 1]
        assert model.recorded_rate[[8, 17]].round(6).tolist() == [[30, 0, 0], [0, 0, 30]]

        laboratory = Laboratory(data)
        scenarios = [Scenario(name=name, strategy=name, start='2024-05-13', days=5, fleet=Fleet(trucks=1)) for name in ('none', 'planner')]
        nothing, planner = laboratory.run_all(scenarios, 2)
        assert planner.table()['served_share'][0] > nothing.table()['served_share'][0] + 0.2
        assert laboratory.records_for(scenarios) is None  # what really happened is not known
        with pytest.raises(ValueError, match='no weather'):
            laboratory.run(Scenario.from_dict({'start': '2024-05-13', 'days': 1, 'weather': {'rain': 1}}))
        training = agents.default_training(data)
        assert (training['test_start'], training['test_days']) == ('2024-05-13', 6)
        assert training['periods'] == [['2024-05-06', '2024-05-12']]


class TestReadings:
    """Bikes at stations show the work of the operator and people who found no bike."""

    STATIONS = 'station_id,station_name,latitude,longitude,capacity\na,A,52.2,21.0,10\nb,B,52.21,21.0,10\n'

    def files(self, folder):
        # A truck takes 6 bikes from A after 10:10 and leaves them at B before 10:30; one person rides from B to A
        bikes = {'a': [8, 8, 8, 2, 2, 2, 3], 'b': [1, 1, 1, 1, 1, 7, 6]}
        times = pd.date_range('2024-05-06T10:00', periods=7, freq='5min')
        readings = '\n'.join(
            ['time,station_id,num_bikes_available']
            + [f'{time.isoformat()}+02:00,{station},{number}' for station in 'ab' for time, number in zip(times, bikes[station])]
        )
        trips = 'from,to,start,end\nb,a,2024-05-06T10:26:00+02:00,2024-05-06T10:29:00+02:00\n'
        return write(folder, system={'name': 'Small', 'timezone': 'Europe/Warsaw'}, stations=self.STATIONS, readings=readings, trips=trips)

    def test_operator_found(self, tmp_path):
        data = convert(self.files(tmp_path))
        assert data.known_bikes and data.reading_minutes.tolist() == [480, 485, 490, 495, 500, 505, 510]
        moved = np.nonzero(data.trip_relocated)[0]
        assert len(moved) == 6 and set(data.trip_from[moved]) == {0} and set(data.trip_to[moved]) == {1}
        assert set(data.trip_start[moved]) == {490} and set(data.trip_end[moved]) == {505}
        assert data.other_changes[0].size == 0

    def test_replay_is_exact(self, tmp_path):
        data = convert(self.files(tmp_path))
        demand = recorded_demand(data, 480, 510)
        for operator, last in ((True, [2, 7]), (False, [8, 1])):
            result = Simulation(data, demand, 480, 30, operator=operator, walking=None, log_minutes=data.reading_minutes[:-1] - 480).run()
            assert result.served.all()
            if operator:
                assert np.array_equal(result.log, data.reading_bikes[:-1])
            assert result.log[-1].tolist() == last

    def test_rare_readings_are_refused(self, tmp_path):
        folder = self.files(tmp_path)
        write(tmp_path, readings='time,station,bikes\n2024-05-06T10:00Z,a,3\n2024-05-06T11:00Z,a,3\n')
        with pytest.raises(ValueError, match='at least every 15 minutes'):
            convert(folder)

    def test_loads_are_matched_in_order(self):
        """First taken, first left; small changes and very old loads are not the work of a truck."""
        bikes = [[10, 10, 0, 0], [5, 10, 0, 0], [5, 4, 0, 0], [5, 4, 7, 0], [5, 2, 7, 4]]
        moved = find_relocations(make_dataset(bikes))
        assert [tuple(row) for row in np.unique(moved, axis=0)] == [(0, 2, 0, 15), (1, 2, 5, 15), (1, 3, 5, 20)]
        assert np.unique(moved, axis=0, return_counts=True)[1].tolist() == [5, 2, 4]
        late = make_dataset([[10, 0]] + [[4, 0]] * 200 + [[4, 6]])
        assert len(find_relocations(late)) == 0


class TestWeather:

    # Head and names of columns as in files of Open-Meteo
    OPEN_METEO = ('latitude,longitude,elevation\n40.7,-74.0,10.0\n\n'
                  'time,temperature_2m (°C),rain (mm),wind_speed_10m (km/h)\n'
                  + '\n'.join(f'2024-05-06T{hour:02d}:00,{hour},{0.5 if hour == 9 else 0},10' for hour in range(24)))

    def test_local_clock(self, tmp_path):
        data = convert(write(tmp_path, system=SYSTEM, trips=PUBLISHED, weather=self.OPEN_METEO))
        nine = data.minute('2024-05-06 09:00') // 60
        assert data.weather['temperature'][nine] == 9 and data.weather['rain'][nine] == 0.5 and data.weather['wind'][nine] == 10
        assert len(data.weather['temperature']) == data.end // 60 + 1 and data.weather['condition'][nine] == ''


class TestMistakes:

    @pytest.mark.parametrize('files,reason', [
        ({'system': SYSTEM}, 'There is no file with trips'),
        ({'system': {'name': 'X'}, 'trips': PUBLISHED}, "system.json has no 'timezone'"),
        ({'system': SYSTEM, 'trips': 'from,to,start\n1,2,3\n'}, 'trips.csv has no column for: end. It has: from, to, start'),
        ({'system': SYSTEM, 'trips': 'from,to,start,end\n1,2,2024-05-01,2024-05-01\n'}, 'need coordinates of stations'),
        ({'system': SYSTEM, 'trips': PUBLISHED, 'stations': 'id,lat,lon\n77,40,-74\n'}, "refer to unknown stations, for example '5905.12'"),
        ({'trips': PUBLISHED}, 'system.json')
    ])
    def test_explained(self, tmp_path, capsys, files, reason):
        assert main([write(tmp_path, **files), str(tmp_path / 'city.npz')]) == 1
        assert reason in capsys.readouterr().err


def test_command_line_with_another_city(tmp_path, capsys):
    folder = write(tmp_path, system=SYSTEM, trips=PUBLISHED)
    main([folder, str(tmp_path / 'city.npz')])
    capsys.readouterr()
    assert simulator(['--data', str(tmp_path / 'city.npz'), 'example']) == 0
    scenario = json.loads(capsys.readouterr().out)
    assert scenario['start'] == '2024-05-06'
    (tmp_path / 'scenario.json').write_text(json.dumps({**scenario, 'strategy': 'none'}))
    assert simulator(['--data', str(tmp_path / 'city.npz'), '--repeats', '1', 'run', str(tmp_path / 'scenario.json')]) == 0
    assert 'What really happened' not in capsys.readouterr().out
