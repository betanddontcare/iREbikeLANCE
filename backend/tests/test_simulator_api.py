"""Tests of the web interface of the simulator."""

import io
import time
import zipfile

import numpy as np
import pytest

from app import app
from simulator import agents, api

DAY = {'name': 'One day', 'start': '2023-06-13', 'days': 1}


@pytest.fixture(scope='module', autouse=True)
def service(tmp_path_factory):
    """A service of its own, with an empty folder for agents."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(api, 'service', api.Service())
        patch.setattr(agents, 'AGENTS_DIR', str(tmp_path_factory.mktemp('agents')))
        yield


@pytest.fixture(scope='module')
def client():
    return app.test_client()


def wait_for(client, key, seconds=120):
    for _ in range(seconds * 10):
        run = client.get(f'/api/simulator/runs/{key}').get_json()
        if run['status'] not in api.WORKING:
            return run
        time.sleep(0.1)
    raise AssertionError('The simulation takes too long')


def simulate(client, **request):
    response = client.post('/api/simulator/runs', json=request)
    assert response.status_code == 202, response.get_json()
    return wait_for(client, response.get_json()['id'])


@pytest.fixture(scope='module')
def finished(client):
    return simulate(client, repeats=2, scenarios=[
        {**DAY, 'name': 'Operator', 'strategy': 'operator'},
        {**DAY, 'name': 'Planner', 'fleet': {'trucks': 2},
         'added': [{'name': 'Nowa', 'lat': 52.23, 'lon': 21.01, 'racks': 20, 'bikes': 8}]}
    ])


def test_info(client):
    info = client.get('/api/simulator/info').get_json()
    assert info['name'].startswith('Warsaw') and len(info['stations']) == 310 and info['currency'] == 'PLN'
    assert info['has_weather'] and info['has_relocations'] and info['known_bikes']
    assert set(info['stations'][0]) == {'id', 'name', 'lat', 'lon', 'racks'}
    assert info['scenario']['strategy'] == 'planner' and info['training']['algorithm'] == 'PPO'
    # The default scenario can be sent back as it is
    assert client.post('/api/simulator/runs', json={'scenarios': [{**info['scenario'], 'days': 1}], 'repeats': 1}).status_code == 202


def test_strategies(client):
    listed = client.get('/api/simulator/strategies').get_json()
    assert 'planner' in listed['built_in'] and listed['agents'] == []
    assert any(own['id'] == 'example' and own['description'] for own in listed['own'])


def test_results(finished):
    assert finished['status'] == 'done' and (finished['done'], finished['total']) == (4, 4)
    operator, planner = finished['answers']
    assert operator['against_first'] is None
    difference = planner['against_first']['served_share'][0]
    assert difference == pytest.approx(planner['table']['served_share'][0] - operator['table']['served_share'][0])
    assert len(planner['stations']['served_a_day']) == 311 and len(operator['stations']['served_a_day']) == 310
    assert sum(planner['by_clock']['requests']) > sum(planner['by_clock']['served']) > 0
    assert 0.5 < finished['records']['served_share'] < 1


def test_list_of_runs(client, finished):
    runs = client.get('/api/simulator/runs').get_json()['runs']
    mine = next(run for run in runs if run['id'] == finished['id'])
    assert mine['names'] == ['Operator', 'Planner'] and len(mine['served_share']) == 2 and 'answers' not in mine


def test_replay_adds_up(client, finished):
    """Bikes at stations and on the road, trips and lost requests of the replay agree with the results."""
    path = f"/api/simulator/runs/{finished['id']}/replay"
    replay = client.get(path, query_string={'scenario': 1, 'day': 0}).get_json()
    assert replay['date'] == '2023-06-13' and np.shape(replay['bikes']) == (145, 311)
    served, lost = len(replay['trips']['from']), len(replay['lost']['station'])
    first = api.service.find(finished['id']).answers[1].summaries[0]
    assert served + lost == first['requests'] and lost == first['lost']
    assert len(replay['trucks']) == 2
    for truck in replay['trucks']:
        assert truck['from'][0] == 311 and truck['from'][1:] == truck['to'][:-1]  # from the depot, stop after stop
        assert np.all(np.array(truck['departure']) <= truck['arrival']) and np.all(np.array(truck['arrival']) <= truck['end'])
        assert np.array_equal(np.cumsum(truck['bikes']), truck['load'])
    assert replay['relocations']['bikes'] == []

    operator = client.get(path, query_string={'scenario': 0}).get_json()
    assert sum(operator['relocations']['bikes']) > 100 and operator['trucks'] == []
    assert client.get(path, query_string={'day': 1}).status_code == 400
    assert client.get(path, query_string={'scenario': 2}).status_code == 400


def test_report(client, finished):
    response = client.get(f"/api/simulator/runs/{finished['id']}/report")
    assert response.status_code == 200 and '.zip' in response.headers['Content-Disposition']
    assert 'report.html' in zipfile.ZipFile(io.BytesIO(response.data)).namelist()


def test_sweep(client):
    run = simulate(client, scenario=DAY, setting='fleet.trucks', values=[0, 1, 3], repeats=1)
    assert run['values'] == [0, 1, 3] and run['setting'] == 'fleet.trucks'
    shares = [answer['table']['served_share'][0] for answer in run['answers']]
    assert shares == sorted(shares) and run['answers'][2]['against_previous']['cost_of_a_trip'][0] > 0


@pytest.mark.parametrize('request_body,reason', [
    ([], 'needs a JSON object'), ({}, 'no scenario to simulate'), ({'scenarios': [{'trucks': 5}]}, 'Unknown settings'),
    ({'scenarios': [{**DAY, 'closed': ['Nowhere']}]}, "no station 'Nowhere'"),
    ({'scenarios': [{**DAY, 'start': '2024-06-01'}]}, 'The data cover 2023-'),
    ({'scenarios': [{**DAY, 'start': 'yesterday'}]}, 'yesterday'),
    ({'scenarios': [DAY], 'repeats': 1000}, 'repeats must be a whole number from 1 to 30'),
    ({'scenarios': [DAY], 'repeats': True}, 'repeats must be'),
    ({'scenarios': [DAY] * 31}, 'At most 30 scenarios'),
    ({'scenarios': [{**DAY, 'days': 150}] * 20}, 'at most 2000 days'),
    ({'scenarios': [{**DAY, 'strategy': 'agent'}]}, 'needs the name of a trained agent'),
    ({'scenarios': [{**DAY, 'strategy': 'agent', 'agent': 'nobody'}]}, "There is no agent 'nobody'"),
    ({'scenarios': [{**DAY, 'added': [{'lat': 50.06, 'lon': 19.94}]}]}, 'km from the nearest station'),
    ({'scenarios': [{**DAY, 'events': [{'station': 'Arkadia', 'start': '2023-06-20', 'end': '2023-06-21'}]}]}, 'must start and end'),
    ({'scenarios': [{**DAY, 'weather': {'like': '2021-01-01'}}]}, 'no weather for 2021-01-01'),
    ({'scenario': DAY, 'setting': 'fleet.wheels', 'values': [4]}, "no setting 'fleet.wheels'"),
    ({'scenario': DAY, 'setting': 'fleet.trucks', 'values': []}, 'needs a list of values'),
    ({'scenario': DAY, 'setting': 'fleet.trucks', 'values': ['many']}, 'Wrong value of fleet.trucks')
])
def test_mistakes_are_explained(client, request_body, reason):
    response = client.post('/api/simulator/runs', json=request_body)
    assert response.status_code == 400 and reason in response.get_json()['error']


def test_missing_run(client):
    for path in ('', '/replay', '/report'):
        response = client.get(f'/api/simulator/runs/nothing{path}')
        assert response.status_code == 404 and 'Run it again' in response.get_json()['error']


def test_stopped_and_forgotten(client):
    key = client.post('/api/simulator/runs', json={'scenarios': [{**DAY, 'days': 7}] * 10, 'repeats': 10}).get_json()['id']
    waiting = client.post('/api/simulator/runs', json={'scenarios': [DAY]}).get_json()['id']
    assert client.delete(f'/api/simulator/runs/{waiting}').status_code == 200
    assert client.delete(f'/api/simulator/runs/{key}').status_code == 200
    assert wait_for(client, key)['status'] == 'cancelled' and wait_for(client, waiting)['status'] == 'cancelled'
    client.delete(f'/api/simulator/runs/{key}')
    assert client.get(f'/api/simulator/runs/{key}').status_code == 404


def test_old_runs_are_forgotten():
    service = api.Service()
    for number in range(api.MOST_RUNS + 3):
        run = api.Run([api.Scenario()], 1)
        run.status = 'done' if number else 'running'
        service.runs[run.id] = run
    keys = list(service.runs)
    service._forget_old_runs()
    # A working run stays, however old it is
    assert list(service.runs) == [keys[0]] + keys[-(api.MOST_RUNS - 1):]


class TestAgents:

    SMALL = {'approach': 'stations', 'algorithm': 'A2C', 'steps': 64, 'n_envs': 2, 'test_days': 1}

    def test_trained_and_used(self, client):
        response = client.post('/api/simulator/agents', json={'name': 'Small', 'training': self.SMALL})
        assert response.status_code == 202 and response.get_json()['id'] == 'small'
        second = client.post('/api/simulator/agents', json={'name': 'Second', 'training': self.SMALL})
        assert second.status_code == 409 and 'being trained' in second.get_json()['error']
        for _ in range(600):
            agent = client.get('/api/simulator/strategies').get_json()['agents'][0]
            if agent['status'] not in agents.WORKING:
                break
            time.sleep(0.2)
        assert agent['status'] == 'done' and agent['usable'] and agent['tests'][-1]['planner'] > 0.5
        run = simulate(client, scenarios=[{**DAY, 'strategy': 'agent', 'agent': 'small'}], repeats=1)
        assert run['status'] == 'done', run['error']
        assert client.post('/api/simulator/agents/small/stop').get_json() == {'stopped': False}
        assert client.delete('/api/simulator/agents/small').status_code == 200
        assert client.get('/api/simulator/strategies').get_json()['agents'] == []

    def test_mistakes_are_explained(self, client):
        response = client.post('/api/simulator/agents', json={'training': {'approach': 'magic'}})
        assert response.status_code == 400 and 'approach must be one of' in response.get_json()['error']
        assert client.delete('/api/simulator/agents/nobody').status_code == 400
        assert client.delete('/api/simulator/agents/..%2F..%2Fdata').status_code in (400, 404, 405)


def test_the_built_page_comes_from_the_backend(client, tmp_path, monkeypatch):
    monkeypatch.setattr('app.PAGE_DIR', str(tmp_path))
    missing = client.get('/')
    assert missing.status_code == 404 and b'npm run build' in missing.data
    (tmp_path / 'static' / 'js').mkdir(parents=True)
    (tmp_path / 'index.html').write_text('the page')
    (tmp_path / 'static' / 'js' / 'main.js').write_text('its code')
    assert client.get('/').data == b'the page' and client.get('/static/js/main.js').data == b'its code'
    (tmp_path.parent / 'secret.txt').write_text('not for the page')
    assert client.get('/../secret.txt').status_code == 404 and client.get('/%2e%2e/secret.txt').status_code == 404
    assert client.get('/api/nothing').status_code == 404


def test_another_city(tmp_path, monkeypatch):
    monkeypatch.setenv('SIMULATOR_DATA', str(tmp_path / 'nowhere.npz'))
    with pytest.raises(ValueError, match='There is no data set'):
        _ = api.Service().laboratory


def test_numbers_that_json_does_not_have():
    assert api.plain({'a': np.array([1.5, np.nan]), 'b': np.float32(np.inf), 'c': (np.int64(3), None)}) == {
        'a': [1.5, None], 'b': None, 'c': [3, None]
    }
