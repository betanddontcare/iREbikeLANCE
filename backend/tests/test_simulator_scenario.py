"""Tests of scenarios, on the data of Warsaw."""

import json
from dataclasses import replace

import numpy as np
import pytest

from simulator.__main__ import main
from simulator.dataset import Dataset
from simulator.planning import Goals
from simulator.scenario import (
    Event, Laboratory, NewStation, Scenario, Weather, changed, mean_and_margin, sweep
)
from simulator.simulation import Fleet
from simulator.warsaw import WARSAW_FILE


@pytest.fixture(scope='module')
def laboratory():
    return Laboratory(Dataset.load(WARSAW_FILE))


BASE = Scenario(start='2023-06-13', days=2, strategy='none')


def number(laboratory, name):
    return list(laboratory.dataset.station_names).index(name)


class TestSettings:
    """Scenarios written as plain data."""

    def test_there_and_back(self):
        scenario = Scenario(
            name='Everything', weather=Weather(like='2023-07-26', rain=0.5), closed=('Rondo ONZ',),
            added=(NewStation(52.23, 21.01, demand=1.5),), events=(Event('Arkadia', '2023-06-14 18:00', '2023-06-14 20:00'),),
            fleet=Fleet(trucks=3, max_km=100, depot=(52.2, 21.0)), goals=Goals(trip_value=8, km_cost=1.2), walking=None
        )
        assert Scenario.from_dict(scenario.to_dict()) == scenario
        assert Scenario.from_dict({}) == Scenario()

    @pytest.mark.parametrize('values,reason', [
        ({'trucks': 3}, 'Unknown settings in the scenario: trucks'),
        ({'fleet': {'truck': 3}}, 'Unknown settings in fleet: truck'),
        ({'fleet': 3}, 'fleet must be an object'),
        ({'added': [{'lat': 52.2}]}, 'Wrong settings in added'),
        ({'strategy': 'magic'}, 'strategy must be one of'),
        ({'days': 0}, 'days must be from 1'),
        ({'days': 'two'}, 'Wrong settings in the scenario'),
        ({'demand': 'recorded', 'demand_scale': 2}, 'Recorded trips cannot change'),
        ({'fleet': {'capacity': 0}}, 'A fleet has'),
        ([], 'the scenario must be an object')
    ])
    def test_mistakes_are_explained(self, values, reason):
        with pytest.raises(ValueError, match=reason):
            Scenario.from_dict(values)

    def test_one_setting_changed(self):
        assert changed(BASE, 'fleet.trucks', 7).fleet.trucks == 7
        assert changed(BASE, 'bikes_scale', 1.2).bikes_scale == 1.2
        with pytest.raises(ValueError):
            changed(BASE, 'fleet.trains', 1)

    def test_wrong_places_and_dates(self, laboratory):
        with pytest.raises(ValueError, match="no station 'Atlantis'"):
            laboratory.world(replace(BASE, closed=('Atlantis',)))
        with pytest.raises(ValueError, match='The data cover 2023-05-06 - 2023-11-29'):
            laboratory.world(replace(BASE, start='2024-06-01'))


class TestChanges:
    """What each change does to the system."""

    def requests(self, laboratory, scenario, seeds=3):
        world = laboratory.world(scenario)
        return world, [world.draw_demand(seed) for seed in range(seeds)]

    def test_new_station_takes_over_a_part_of_the_neighbours(self, laboratory):
        old = number(laboratory, 'Rondo ONZ')
        data = laboratory.dataset
        place = NewStation(float(data.lat[old]), float(data.lon[old]), bikes=9)
        _, before = self.requests(laboratory, BASE)
        world, after = self.requests(laboratory, replace(BASE, added=(place,)))
        new = data.n_stations

        def count(draws, station):
            return np.mean([(demand.origin == station).sum() for demand in draws])

        # In the same place the people divide equally between both stations
        assert count(after, new) > 0.6 * count(after, old) > 0
        assert count(after, old) == pytest.approx(count(before, old) / 2, rel=0.2)
        assert np.mean([len(demand) for demand in after]) == pytest.approx(np.mean([len(demand) for demand in before]), rel=0.02)
        assert world.bikes[new] == 9
        assert any((demand.destination == new).any() for demand in after)

    def test_station_in_an_empty_place_brings_new_users(self, laboratory):
        far = NewStation(52.10, 21.30, demand=2.0)  # outside the network
        world, after = self.requests(laboratory, replace(BASE, added=(far,)), 10)
        new = laboratory.dataset.n_stations
        assert world.moves[0].max() < 0.01
        # As many people as the changed model expects, which strategies use
        cells = world.model.cell[world.hours]
        expected = (world.changed_model.rate[cells, new] * world.intensity).sum()
        assert np.mean([(demand.origin == new).sum() for demand in after]) == pytest.approx(expected, rel=0.2)

    def test_closed_station(self, laboratory):
        station = number(laboratory, 'Rondo ONZ')
        world = laboratory.world(replace(BASE, closed=('Rondo ONZ',), strategy='planner'))
        assert world.bikes[station] == 0 and world.bikes.sum() == laboratory.world(BASE).bikes.sum()
        result = world.run(1)
        assert (result.log[:, station] == 0).all()
        assert not (result.truck_log[:, 1] == station).any()
        at_station = result.simulation.demand.origin == station
        assert 0 < result.served[at_station].mean() < 0.4  # some walk to other stations

    def test_number_of_bikes(self, laboratory):
        total = laboratory.world(BASE).bikes.sum()
        for scale in (0.5, 1.3):
            assert laboratory.world(replace(BASE, bikes_scale=scale)).bikes.sum() == pytest.approx(total * scale, abs=1)

    def test_weather_changes_the_demand(self, laboratory):
        _, usual = self.requests(laboratory, BASE)
        _, rainy = self.requests(laboratory, replace(BASE, weather=Weather(rain=2.0)))
        assert len(rainy[0]) < 0.8 * len(usual[0])
        world = laboratory.world(replace(BASE, weather=Weather(like='2023-11-20')))
        assert world.dataset.weather['temperature'][world.hours].max() < 8
        assert laboratory.dataset.weather['temperature'][world.hours].max() > 15  # the data stay as they were

    def test_visitors_of_an_event(self, laboratory):
        event = Event('Metro Stadion Narodowy', '2023-06-14 18:00', '2023-06-14 21:00', visitors=300)
        station = number(laboratory, event.station)
        _, before = self.requests(laboratory, BASE, 1)
        _, after = self.requests(laboratory, replace(BASE, events=(event,)), 1)
        extra = {name: (getattr(after[0], name) == station).sum() - (getattr(before[0], name) == station).sum()
                 for name in ('origin', 'destination')}
        assert extra == {'origin': 300, 'destination': 300}
        assert (np.diff(after[0].start) >= 0).all()


class TestAnswers:
    """Repeated runs and comparisons."""

    def test_same_people_in_every_scenario(self, laboratory):
        """Differences between scenarios are known better than the results themselves."""
        trucks = replace(BASE, strategy='rule', fleet=Fleet(trucks=4))
        nobody, rule = laboratory.run_all([BASE, trucks], repeats=4)
        difference = rule.against(nobody)
        assert difference['served_share'][0] > 0.02
        assert difference['served_share'][1] < nobody.table()['served_share'][1] * 1.5
        # 18 paid hours of four drivers and the kilometres
        cost = rule.table()['cost_a_day'][0]
        assert cost == pytest.approx(4 * 18 * 70 + rule.table()['truck_km_a_day'][0] * 1.2)
        assert difference['cost_of_a_trip'][0] == pytest.approx(cost / difference['served_a_day'][0])

    def test_order_of_the_runs_does_not_matter(self, laboratory):
        """Simulations run at the same time and give the same results as one by one."""
        scenario = replace(BASE, strategy='planner', fleet=Fleet(trucks=3))
        together = laboratory.run(scenario, 3)
        world = laboratory.world(scenario)
        alone = [world.run(seed).summary()['served_share'] for seed in range(3)]
        assert [summary['served_share'] for summary in together.summaries] == alone

    def test_recorded_trips_need_one_run(self, laboratory):
        answer = laboratory.run(replace(BASE, demand='recorded', strategy='operator'), 5)
        assert len(answer.summaries) == 1
        assert answer.table()['served_share'] == (1.0, None)

    def test_sweep_and_stopping(self, laboratory):
        answers = sweep(laboratory, replace(BASE, strategy='planner'), 'fleet.trucks', (1, 6), repeats=2)
        shares = [answer.table()['served_share'][0] for answer in answers]
        assert shares[1] > shares[0] + 0.03
        with pytest.raises(InterruptedError):
            laboratory.run(BASE, 3, progress=lambda done, total: False)

    def test_results_by_station_and_hour(self, laboratory):
        answer = laboratory.run(BASE, 2)
        stations, hours = answer.stations(), answer.by_hour()
        served = np.mean([summary['served_a_day'] for summary in answer.summaries])
        assert stations['served_a_day'].sum() == pytest.approx(served)
        assert len(hours['requests']) == 48
        assert (hours['served'] <= hours['requests']).all()

    def test_records_of_the_real_system(self, laboratory):
        records = laboratory.records('2023-06-12', 14)
        assert 0.65 < records['served_share'] < 0.8
        assert 700 < records['relocated_a_day'] < 1200


def test_margin_of_error():
    assert mean_and_margin([3.0]) == (3.0, None)
    mean, margin = mean_and_margin([1.0, 2.0, 3.0])
    assert mean == 2.0 and margin == pytest.approx(4.30 / np.sqrt(3), rel=0.01)


class TestCommandLine:
    """python -m simulator"""

    @pytest.fixture
    def files(self, tmp_path):
        paths = []
        for scenario in (BASE, replace(BASE, name='Rule', strategy='rule', fleet=Fleet(trucks=2))):
            paths.append(tmp_path / f'{scenario.strategy}.json')
            paths[-1].write_text(json.dumps(scenario.to_dict()))
        return [str(path) for path in paths]

    def test_example_is_a_valid_scenario(self, capsys):
        assert main(['example']) == 0
        assert Scenario.from_dict(json.loads(capsys.readouterr().out)).name == 'My scenario'

    def test_run_compare_and_sweep(self, files, capsys):
        assert main(['--repeats', '2', 'run', files[0]]) == 0
        assert 'What really happened' in capsys.readouterr().out
        assert main(['--repeats', '2', 'compare', *files]) == 0
        output = capsys.readouterr().out
        assert "Differences to 'Scenario'" in output and '| Rule | +' in output
        assert main(['--repeats', '1', 'sweep', files[1], 'fleet.trucks', '1', '3']) == 0
        assert 'fleet.trucks = 3' in capsys.readouterr().out

    def test_mistakes_are_explained(self, files, tmp_path, capsys):
        assert main(['run', str(tmp_path / 'nothing.json')]) == 1
        assert main(['sweep', files[0], 'fleet.wheels', '4']) == 1
        assert "no setting 'fleet.wheels'" in capsys.readouterr().err
