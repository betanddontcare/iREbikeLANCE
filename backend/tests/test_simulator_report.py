"""Tests of the report with results of simulations."""

import csv
import io
import json
import zipfile

import pytest

from simulator.__main__ import main
from simulator.dataset import Dataset
from simulator.report import build_page, build_tables, pack_report
from simulator.scenario import Laboratory, Scenario
from simulator.simulation import Fleet
from simulator.warsaw import WARSAW_FILE


@pytest.fixture(scope='module')
def laboratory():
    return Laboratory(Dataset.load(WARSAW_FILE))


@pytest.fixture(scope='module')
def answers(laboratory):
    return laboratory.run_all([
        Scenario(name='Nothing <b>', days=1, strategy='none'), Scenario(name='Two & two', days=1, fleet=Fleet(trucks=2))
    ], repeats=2)


def rows_of(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_page(laboratory, answers):
    page = build_page(answers, 2, laboratory.records_for([answer.scenario for answer in answers]))
    assert 'Nothing &lt;b&gt;' in page and 'Two &amp; two' in page and '<b>' not in page
    assert 'What really happened' in page and 'Differences to' in page and page.count('<svg') == 4
    assert 'src=' not in page and 'http' not in page  # needs nothing from the internet
    alone = build_page(answers[:1], 1)
    assert 'What really happened' not in alone and 'Differences to' not in alone


def test_tables(answers):
    tables = build_tables(answers)
    runs, stations, hours = (rows_of(tables[name]) for name in ('runs.csv', 'stations.csv', 'hours.csv'))
    assert len(runs) == 4 and len(hours) == 2 * 24
    assert len(stations) == 2 * answers[0].world.dataset.n_stations
    # Tables agree with each other
    for answer in answers:
        name = answer.scenario.name
        first = next(row for row in runs if row['scenario'] == name)
        served = sum(float(row['served']) for row in hours if row['scenario'] == name)
        assert served == pytest.approx(float(first['served_a_day']))
        mean = next(row for row in rows_of(tables['summary.csv']) if (row['scenario'], row['result']) == (name, 'served_a_day'))
        by_station = sum(float(row['served_a_day']) for row in stations if row['scenario'] == name)
        assert by_station == pytest.approx(float(mean['mean']), rel=1e-4)
    stops = rows_of(tables['truck_stops.csv'])
    assert {row['truck'] for row in stops} == {'1', '2'} and {row['scenario'] for row in stops} == {'Two & two'}


def test_archive_repeats_the_simulations(answers, tmp_path, capsys):
    with zipfile.ZipFile(pack_report(answers, 2)) as archive:
        archive.extractall(tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert {'report.html', 'README.txt', 'scenario_1.json', 'scenario_2.json', 'summary.csv'} <= names
    assert Scenario.from_dict(json.loads((tmp_path / 'scenario_2.json').read_text())) == answers[1].scenario
    assert main(['--repeats', '2', 'compare', str(tmp_path / 'scenario_1.json'), str(tmp_path / 'scenario_2.json'),
                 '--report', str(tmp_path / 'again.zip')]) == 0
    share = answers[1].table()['served_share'][0]
    assert f'{share * 100:.1f}' in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path / 'again.zip') as archive:
        assert archive.read('runs.csv').decode() == (tmp_path / 'runs.csv').read_text()
