"""Test Flask API endpoints."""

import pytest
import io
import json
import os
import zipfile
import pandas as pd
from queue import Queue
from unittest.mock import Mock, patch

import app as app_module
from config import APPROACH_PRESETS, REQUIRED_FILES
from conftest import save_run, use_data_dir, write_small_dataset
from training import train_with_distance_awareness_with_debug

@pytest.fixture
def client():
    """Create test client for Flask app."""
    from app import app
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

@pytest.fixture
def loaded_data(monkeypatch):
    """Static data as if it was loaded: snapshots of three days and two hours of weather."""
    monkeypatch.setitem(app_module.real_data, 'loaded_attributes', True)
    monkeypatch.setitem(app_module.real_data, 'available_snapshot_timestamps', [
        '2023-05-15 00:02:00', '2023-05-16 12:02:00', '2023-05-17 23:57:00'
    ])
    monkeypatch.setitem(app_module.real_data, 'weather', pd.DataFrame({
        'timestamp': pd.to_datetime(['2023-05-15 08:00', '2023-05-15 09:00']),
        'temperature': [11.04, 12.0], 'precipitation': [0.0, 0.0], 'wind_speed': [7.2, 9.0],
        'condition': ['Clear', 'Overcast'], 'category': [0, 4]
    }))

@pytest.fixture
def running_job(monkeypatch):
    """A training in progress whose process is only a stand-in."""
    job = Mock(queue=Queue())
    job.process.is_alive.return_value = True
    monkeypatch.setattr(app_module, 'current_job', job)
    monkeypatch.setattr(app_module, 'training_state', {
        **app_module.training_state, 'is_training': True, 'status': 'training', 'error': None,
        'progress': 0, 'results': None, 'log_messages': [], 'metrics': {}, 'training_metrics': {}
    })
    return job

class TestFlaskAPI:
    """Test Flask API endpoints."""
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'status' in data
        assert data['status'] == 'healthy'
    
    def test_system_status_endpoint(self, client):
        """Test system status endpoint."""
        response = client.get('/api/system/status')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'status' in data
        assert 'backend_ready' in data
        assert 'training_active' in data
    
    def test_optimal_reward_weights_endpoint(self, client):
        """Test optimal reward weights endpoint."""
        response = client.get('/api/training/reward_weights')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'optimal_weights' in data
        assert 'description' in data

class TestDataEndpoints:
    """Test data loading and data endpoints."""
    
    def test_missing_data_is_reported(self, tmp_path, monkeypatch):
        """A fresh copy without unpacked data must not pretend to be ready."""
        monkeypatch.setattr(app_module, 'get_data_file_path', lambda name, sub_dir=None: str(tmp_path / (sub_dir or '') / name))
        monkeypatch.setattr(app_module, 'real_data', {
            'stations': {}, 'weather': pd.DataFrame(), 'trips_count': 0, 'bike_racks': {},
            'available_snapshot_timestamps': [], 'loaded_attributes': False,
            'loading_in_progress': True, 'load_errors': []
        })
        
        app_module._load_static_data_blocking()
        
        assert app_module.real_data['loaded_attributes'] is False
        errors = ' '.join(app_module.real_data['load_errors'])
        assert 'trips.json' in errors and 'snapshots' in errors and 'README' in errors
    
    def test_stations_have_their_names(self, tmp_path, monkeypatch, client):
        """The map shows the names that the users know, not numbers."""
        write_small_dataset(tmp_path)
        (tmp_path / 'bikeRacks.json').write_text(json.dumps([{'uid': '100', 'bikeRacks': 10}]), encoding='utf-8')
        snapshots = tmp_path / app_module.SNAPSHOTS_JSON_SUBDIR
        snapshots.mkdir()
        (snapshots / '2023-05-15_00-02-00.json').write_text(json.dumps({'100': 4, '200': 5}), encoding='utf-8')
        use_data_dir(monkeypatch, tmp_path)
        monkeypatch.setattr(app_module, 'real_data', {
            'stations': {}, 'weather': pd.DataFrame(), 'trips_count': 0, 'bike_racks': {},
            'available_snapshot_timestamps': [], 'loaded_attributes': False,
            'loading_in_progress': True, 'load_errors': []
        })
        app_module._load_static_data_blocking()
        assert app_module.real_data['load_errors'] == []
        
        stations = client.get('/api/stations?timestamp=2023-05-15 08:00:00').get_json()['stations']
        assert [(station['id'], station['name'], station['bikes']) for station in stations] == [
            ('100', 'Plac 100', 4), ('200', 'Plac 200', 5)
        ]
    
    def test_weather_for_the_closest_hour(self, client, loaded_data):
        """The weather comes from the data; there is none when the data does not cover the time."""
        weather = client.get('/api/weather?timestamp=2023-05-15 08:20:00').get_json()
        assert weather == [{
            'timestamp': '2023-05-15 08:00:00', 'temperature': 11.0, 'condition': 'Clear',
            'precipitation': 0.0, 'wind_speed': 7.2, 'category': 0
        }]
        
        assert client.get('/api/weather?timestamp=2023-08-01 08:20:00').get_json() == []
        assert len(client.get('/api/weather').get_json()) == 2

class TestAccess:
    """Test what the server gives to whom."""
    
    def test_only_trained_models_can_be_downloaded(self, client, tmp_path, monkeypatch):
        """The download address must not give away other files from the disk."""
        monkeypatch.setattr(app_module, 'DATA_DIR', str(tmp_path))
        model = tmp_path / 'trained_models' / 'run' / 'final_model.zip'
        model.parent.mkdir(parents=True)
        model.write_bytes(b'model')
        secret = tmp_path / 'secret.zip'
        secret.write_bytes(b'secret')
        
        def download(path):
            return client.get('/api/model/download', query_string={'path': str(path)})
        
        assert download(model).data == b'model'
        assert download(secret).status_code == 403
        assert download(model.parent / '..' / '..' / 'secret.zip').status_code == 403
        assert download(os.path.abspath(app_module.__file__)).status_code == 403
        assert download(model.parent / 'other.zip').status_code == 404
    
    def test_other_websites_cannot_read_answers(self, client):
        """Only the frontend opened on this computer may read the API from a browser."""
        def allowed_origin(origin):
            return client.get('/health', headers={'Origin': origin}).headers.get('Access-Control-Allow-Origin')
        
        assert allowed_origin('http://localhost:3000') == 'http://localhost:3000'
        assert allowed_origin('http://127.0.0.1:3001') == 'http://127.0.0.1:3001'
        assert allowed_origin('https://example.com') is None
        assert allowed_origin('http://localhost.example.com') is None
    
    def test_server_is_local_by_default(self):
        """The API does not listen on the network and runs without the debugger."""
        assert app_module.API_CONFIG['host'] == '127.0.0.1'
        assert app_module.API_CONFIG['debug'] is False

class TestTrainingControl:
    """Test starting, following and cancelling a training."""
    
    def config(self, **changes):
        weights = ['stepPenalty', 'distErrorCoef', 'moveCostCoef', 'emptyStationPenalty', 'fullStationPenalty',
                   'tripFailurePenalty', 'diversityBonus', 'successfulTripBonus', 'proactiveBonus', 'distanceCostFactor']
        return {
            'numStations': 20, 'steps': 5000, 'rewardWeights': dict.fromkeys(weights, 0.1),
            'trainingDateRange': {'start': '2023-05-15', 'end': '2023-05-16'}, **changes
        }
    
    @pytest.mark.parametrize('changes,reason', [
        ({'numStations': None}, 'stations'),
        ({'steps': 'many'}, 'training step'),
        ({'numStations': 0}, 'stations'),
        ({'trainingDateRange': {'start': '2024-01-10', 'end': '2024-01-12'}}, 'covers 2023-05-15 to 2023-05-17'),
        ({'trainingDateRange': {'start': '2023-05-16', 'end': '2023-05-15'}}, 'after end date'),
        ({'approach': {'algorithm': 'DQN'}}, 'algorithm must be one of'),
        ({'approach': {'gama': 0.9}}, 'Unknown settings: gama')
    ])
    def test_invalid_settings_do_not_start_a_process(self, client, loaded_data, changes, reason):
        """Wrong settings are refused with an explanation."""
        with patch.object(app_module, 'TrainingJob') as job:
            response = client.post('/api/train', json=self.config(**changes))
        
        assert response.status_code == 400
        assert reason in response.get_json()['message']
        job.assert_not_called()
    
    def test_second_training_is_refused(self, client, loaded_data, running_job):
        """Only one training can run at a time."""
        with patch.object(app_module, 'TrainingJob') as job:
            assert client.post('/api/train', json=self.config()).status_code == 409
        job.assert_not_called()
    
    def test_updates_and_result(self, client, running_job):
        """The status shows the messages of the run; progress never goes back."""
        for update in (
            {'status': 'training', 'progress': 50, 'message': 'half way', 'metrics': {'episodes': 7}},
            {'status': 'training', 'progress': 35},
            {'status': 'completed', 'progress': 100, 'message': 'done', 'results': {'model_path': 'm.zip'}}
        ):
            running_job.queue.put(update)
            if update['status'] == 'training':
                app_module.apply_training_update(running_job.queue.get())
                assert client.get('/api/training/status').get_json()['progress'] == 50
        app_module.monitor_training(running_job)
        
        status = client.get('/api/training/status').get_json()
        assert (status['status'], status['isTraining'], status['progress']) == ('completed', False, 100)
        assert not status['has_valid_metrics']
    
    def test_charts_during_the_training(self, client, running_job):
        """The charts grow while the training runs."""
        for steps in ([5000], [5000, 10000]):
            app_module.apply_training_update({'status': 'training', 'training_metrics': {
                'timesteps': steps, 'rewards': [1.0] * len(steps)
            }})
            status = client.get('/api/training/status').get_json()
            assert status['isTraining'] and status['has_valid_metrics']
            assert status['training_metrics']['timesteps'] == steps
    
    def test_result_of_the_run(self, client, running_job):
        """The final message ends the run and brings its results."""
        running_job.queue.put({'status': 'training', 'progress': 50, 'message': 'half way', 'metrics': {'episodes': 7}})
        running_job.queue.put({'status': 'completed', 'progress': 100, 'message': 'done', 'results': {'model_path': 'm.zip'}})
        app_module.monitor_training(running_job)
        status = client.get('/api/training/status').get_json()
        assert status['metrics'] == {'episodes': 7}
        assert [line.split('] ')[1] for line in status['logs']] == ['half way', 'done']
        assert status['results'] == {'model_path': 'm.zip'}
    
    def test_error_reaches_the_user(self, client, running_job):
        """An error inside the training is reported with its real reason."""
        running_job.queue.put({'status': 'error', 'message': 'No trips in this period'})
        app_module.monitor_training(running_job)
        
        status = client.get('/api/training/status').get_json()
        assert (status['status'], status['error']) == ('failed', 'No trips in this period')
    
    def test_killed_process_is_noticed(self, client, running_job):
        """A process that disappears without a result (e.g. out of memory) ends the training."""
        running_job.process.is_alive.return_value = False
        running_job.process.exitcode = -9
        app_module.monitor_training(running_job)
        
        status = client.get('/api/training/status').get_json()
        assert (status['status'], status['isTraining']) == ('failed', False)
        assert 'exit code -9' in status['error']
    
    def test_cancel_stops_the_process(self, client, running_job):
        """Cancelling stops the process, and its late messages do not reach the state."""
        assert client.post('/api/training/cancel').status_code == 200
        running_job.stop.assert_called_once()
        
        running_job.queue.put({'status': 'completed', 'progress': 100, 'results': {'model_path': 'old.zip'}})
        app_module.monitor_training(running_job)
        
        status = client.get('/api/training/status').get_json()
        assert (status['status'], status['results']) == ('cancelled', None)
    
    def test_reasons_from_the_training_function(self, monkeypatch):
        """The training process passes on the message of the original error."""
        monkeypatch.setattr(app_module, 'REQUIRED_FILES', {
            name: (os.path.abspath(__file__), name) for name in app_module.REQUIRED_FILES
        })
        monkeypatch.setattr(app_module.os, 'makedirs', lambda *args, **kwargs: None)
        queue = Queue()
        with patch.object(app_module, 'train_with_distance_awareness_with_debug', side_effect=RuntimeError('real reason')):
            app_module.run_rl_training_process(self.config(), queue)
        
        messages = [queue.get() for _ in range(queue.qsize())]
        assert messages[-1] == {'status': 'error', 'message': 'real reason'}
    
    def test_approach_reaches_the_training_function(self, monkeypatch, tmp_path):
        """The approach selected in the form is the one that is trained, completed with the default settings."""
        for filename, _ in REQUIRED_FILES.values():
            (tmp_path / filename).write_text('', encoding='utf-8')
        use_data_dir(monkeypatch, tmp_path)
        with patch.object(app_module, 'train_with_distance_awareness_with_debug', return_value=(None, {})) as train:
            app_module.run_rl_training_process(self.config(approach={'algorithm': 'A2C', 'gamma': 0.8}), Queue())
        
        approach = train.call_args.kwargs['approach']
        assert approach == {**APPROACH_PRESETS['article']['settings'], 'algorithm': 'A2C', 'gamma': 0.8}

class TestSavedTrainings:
    """Test comparing and downloading trainings from the disk."""
    
    @pytest.fixture
    def models_dir(self, tmp_path, monkeypatch):
        """Empty folder for the trainings."""
        monkeypatch.setattr(app_module, 'DATA_DIR', str(tmp_path))
        monkeypatch.setitem(app_module.training_state, 'results', None)
        return tmp_path / app_module.TRAINED_MODELS_SUBDIR
    
    def test_list_of_trainings(self, client, models_dir):
        """The list has the settings and results of each training."""
        assert client.get('/api/training/runs').get_json() == {'runs': []}
        
        save_run(models_dir, 'first', approach={'algorithm': 'A2C'}, seed=7)
        run, = client.get('/api/training/runs').get_json()['runs']
        assert (run['id'], run['created'], run['tests']) == ('first', '2026-01-01T10:00:00', {})
        assert (run['setup']['stations'], run['setup']['approach']['algorithm'], run['setup']['seed']) == (2, 'A2C', 7)
        assert run['results'] == {
            'success_rate': 70.5, 'avg_reward': -3.5, 'bikes_per_day': 12.0, 'training_time_seconds': 61.0
        }
    
    def test_comparison_needs_a_training_and_a_valid_period(self, client, loaded_data, models_dir):
        """Without a trained model or data for the period there is nothing to compare."""
        def compare(**body):
            response = client.post('/api/training/compare_models', json=body)
            return response.status_code, response.get_json()
        
        assert compare()[0] == 400
        assert compare(run='missing')[0] == 404
        
        save_run(models_dir, 'first')
        status, answer = compare(run='first', testPeriod={'start': '2024-02-01', 'end': '2024-02-02'})
        assert status == 400
        assert 'covers 2023-05-15 to 2023-05-17' in answer['message']
    
    def test_comparison_and_its_saved_results(self, client, loaded_data, tmp_path, models_dir, monkeypatch):
        """A tested agent keeps its results next to those of the reference strategies."""
        dataset = write_small_dataset(tmp_path)
        use_data_dir(monkeypatch, tmp_path)
        train_with_distance_awareness_with_debug(
            dataset['trips'], dataset['stations'], dataset['output_1'], dataset['attributes'], dataset['weather'],
            output_dir=str(models_dir / 'first'), n_stations=2, start_date='2023-05-15', end_date='2023-05-16',
            total_timesteps=64, device='cpu', approach={'rollout_steps': 64}
        )
        period = {'start': '2023-05-16', 'end': '2023-05-17'}
        answer = client.post('/api/training/compare_models', json={'run': 'first', 'testPeriod': period}).get_json()
        
        assert answer['test_configuration']['days'] == 2
        assert answer['test_configuration']['approach']['algorithm'] == 'PPO'
        comparison = answer['comparison']
        analysis = comparison.pop('improvement_analysis')
        assert set(comparison) == {'no_moves', 'baseline', 'rule', 'rule_forecast', 'user'}
        assert analysis['success_rate_improvement_over_no_moves'] == round(
            comparison['user']['success_rate'] - comparison['no_moves']['success_rate'], 2)
        
        run, = client.get('/api/training/runs').get_json()['runs']
        saved = run['tests']['2023-05-16 to 2023-05-17']
        assert saved['days'] == 2
        assert {key: strategy['success_rate'] for key, strategy in saved['strategies'].items()} == {
            key: strategy['success_rate'] for key, strategy in comparison.items()
        }
    
    def test_download_for_use_elsewhere(self, client, models_dir):
        """The archive is named after the training and holds more than the model."""
        save_run(models_dir, 'first')
        response = client.get('/api/model/download?run=first')
        
        assert 'filename=first.zip' in response.headers['Content-Disposition']
        with zipfile.ZipFile(io.BytesIO(response.data)) as package:
            assert {'final_model.zip', 'vec_normalize.pkl', 'training_setup.json'} <= set(package.namelist())
        
        assert client.get('/api/model/download?run=../first').status_code == 404
        assert client.get('/api/model/download').status_code == 400
