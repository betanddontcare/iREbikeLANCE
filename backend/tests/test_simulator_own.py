"""Tests of own strategies: one file, one class."""

import pytest

from simulator.dataset import Dataset
from simulator.own import describe_own, list_own, load_own
from simulator.scenario import Laboratory, Scenario
from simulator.simulation import Fleet, Simulation
from simulator.strategies import Strategy
from simulator.warsaw import WARSAW_FILE
from tests.small_system import make_dataset, make_demand

GOOD = '''
from simulator.strategies import Strategy

class Mine(Strategy):
    """Moves one bike.

    And nothing more."""

    name = 'One bike'

    def decide(self, simulation, truck):
        return [(0, 1), (1, -1)] if simulation.now == 0 else 60
'''


@pytest.fixture
def folder(tmp_path):
    (tmp_path / 'good.py').write_text(GOOD)
    (tmp_path / '_helper.py').write_text('')
    (tmp_path / 'notes.txt').write_text('')
    return str(tmp_path)


def test_list_and_descriptions(folder, tmp_path):
    (tmp_path / 'broken.py').write_text('from simulator.strategies import Strategy\n\nclass Mine(Strategy:\n    pass\n')
    (tmp_path / 'empty.py').write_text('from simulator.strategies import Strategy, Planner\n')
    assert list_own(folder) == ['broken', 'empty', 'good'] and list_own(folder + '/nothing') == []
    broken, empty, good = describe_own(folder)
    assert good == {'id': 'good', 'name': 'One bike', 'description': 'Moves one bike.'}
    assert 'SyntaxError' in broken['error'] and 'line 3 of broken.py' in broken['error']
    assert 'exactly one class derived from Strategy, not 0' in empty['error']


def test_used_in_a_simulation(folder):
    data = make_dataset([[5, 0, 0]] * 13)
    strategy = load_own('good', 'a model', 'goals', 7, folder)
    assert isinstance(strategy, Strategy) and (strategy.model, strategy.goals, strategy.seed) == ('a model', 'goals', 7)
    result = Simulation(data, make_demand([]), 0, 60, fleet=Fleet(trucks=1, shift=(0, 24))).run(strategy)
    assert list(result.log[-1]) == [4, 1, 0]


def test_changes_work_at_once(folder, tmp_path):
    (tmp_path / 'good.py').write_text(GOOD.replace('One bike', 'Another name'))
    assert describe_own(folder)[0]['name'] == 'Another name'


@pytest.mark.parametrize('name', ['nothing', '../good', '_helper', 'notes'])
def test_only_files_of_the_folder(folder, name):
    with pytest.raises(ValueError, match='There is no strategy'):
        load_own(name, None, None, folder=folder)


@pytest.fixture(scope='module')
def laboratory():
    return Laboratory(Dataset.load(WARSAW_FILE))


class TestInScenarios:

    def test_example_helps(self, laboratory):
        nothing, example = laboratory.run_all(
            [Scenario(strategy=name, days=1, fleet=Fleet(trucks=3)) for name in ('none', 'example')], repeats=1
        )
        assert example.table()['served_share'][0] > nothing.table()['served_share'][0] + 0.01

    @pytest.mark.parametrize('rule,reason', [
        ('return [(1000, 5)]', 'ValueError: There is no station number 1000'),
        ('return simulation.bikes', 'AttributeError.*line 5 of wrong.py'),
        ('return [(0, 1)] * 20', 'ValueError: A truck needs from 1 to 12 stops')
    ])
    def test_mistakes_are_explained(self, laboratory, tmp_path, monkeypatch, rule, reason):
        (tmp_path / 'wrong.py').write_text(
            'from simulator.strategies import Strategy\n\nclass Wrong(Strategy):\n'
            f'    def decide(self, simulation, truck):\n        {rule}\n'
        )
        monkeypatch.setattr('simulator.own.OWN_DIR', str(tmp_path))
        with pytest.raises(ValueError, match=reason):
            laboratory.run(Scenario(strategy='wrong', days=1, fleet=Fleet(trucks=1)), repeats=1)
