"""Test training agents, from the data files to the comparison with other strategies."""

import pickle
from queue import Queue

import numpy as np
import pytest

from approaches import resolve_approach
from config import VERSION
from conftest import use_data_dir, write_small_dataset
from evaluation import compare_with_references, load_agent
from runs import NORMALIZATION_FILE, find_run
from training import train_with_distance_awareness_with_debug

APPROACHES = {
    'article': None,
    'candidates': {
        'action_space': 'candidates', 'n_candidates': 2, 'reward_mode': 'gain', 'gamma': 0.9,
        'n_envs': 4, 'rollout_steps': 512, 'batch_size': 128
    },
    'a2c': {'algorithm': 'A2C', 'rollout_steps': 16, 'n_envs': 2, 'use_weather': False}
}

def drain(queue):
    """All messages sent to the status queue."""
    return [queue.get() for _ in range(queue.qsize())]

@pytest.fixture(scope='module', params=APPROACHES)
def trained(request, tmp_path_factory):
    """Train an agent for 2048 steps on two days; return the approach, folder, metrics and messages."""
    models_dir = tmp_path_factory.mktemp('data')
    dataset = write_small_dataset(models_dir)
    queue = Queue()
    _, metrics = train_with_distance_awareness_with_debug(
        json_trips_path=dataset['trips'],
        json_bike_counts_path=dataset['stations'],
        station_info_json=dataset['output_1'],
        station_attributes_path=dataset['attributes'],
        weather_csv_path=dataset['weather'],
        output_dir=str(models_dir / 'run'),
        n_stations=3,
        start_date='2023-05-15',
        end_date='2023-05-16',
        total_timesteps=2048,
        device='cpu',
        approach=APPROACHES[request.param],
        status_queue=queue
    )
    return request.param, models_dir / 'run', metrics, drain(queue)

class TestTrainingRun:
    """Test short real trainings on a small dataset, one for each approach."""
    
    def test_results_describe_the_final_model(self, trained):
        """The reported metrics come from the saved model, evaluated on every training day."""
        _, _, metrics, _ = trained
        charts = metrics['training_metrics']
        
        assert charts['timesteps'] == [2048]
        assert metrics['success_rate_eval'] == charts['trip_success_rate'][-1]
        assert metrics['mean_reward'] == charts['rewards'][-1]
        assert metrics['eval_episodes'] == 2
        
        # For each measure there is also the level reached on the same days without any moves
        assert set(charts) == {'timesteps', 'references', *charts['references']}
        assert charts['references']['bikes_moved'] == 0
    
    def test_live_metrics(self, trained):
        """Progress only grows, finished episodes are counted and every algorithm reports its loss, also when the whole
        training takes less than a second."""
        approach, _, _, messages = trained
        progress = [message['progress'] for message in messages if 'progress' in message]
        live_metrics = [message['metrics'] for message in messages if 'metrics' in message]
        simulations = resolve_approach(APPROACHES[approach])['n_envs']
        
        assert progress == sorted(progress)
        assert live_metrics
        # An episode has 96 steps
        assert all(metrics['episodes'] == metrics['timestep'] // simulations // 96 * simulations
                   for metrics in live_metrics)
        assert live_metrics[-1]['timestep'] == 2048 and isinstance(live_metrics[-1]['loss'], float)
    
    def test_charts_are_sent_during_the_training(self, trained):
        """Every evaluation reaches the interface at once, not only with the final results."""
        _, _, metrics, messages = trained
        assert [message['training_metrics'] for message in messages if 'training_metrics' in message] == [
            metrics['training_metrics']
        ]
    
    def test_everything_needed_to_repeat_the_training_is_saved(self, trained):
        """The folder of a training describes its data, rewards and approach."""
        approach, run_dir, metrics, _ = trained
        run = find_run(run_dir.parent, 'run')
        
        assert run['setup']['approach'] == resolve_approach(APPROACHES[approach])
        assert run['setup']['version'] == VERSION
        assert run['setup']['station_uids'] == ['200', '800', '900']
        assert (run['setup']['start_date'], run['setup']['end_date']) == ('2023-05-15', '2023-05-16')
        assert (run['setup']['total_timesteps'], run['setup']['seed']) == (2048, 42)
        assert run['results']['success_rate_eval'] == metrics['success_rate_eval']
    
    def test_agent_can_be_tested_on_other_days(self, trained, monkeypatch):
        """The test takes the stations from the training and gives the same results every time."""
        _, run_dir, _, _ = trained
        use_data_dir(monkeypatch, run_dir.parent)
        comparison, simulation = compare_with_references(run_dir, '2023-05-17', '2023-05-17')
        
        assert simulation.station_uids == ['200', '800', '900']
        assert list(comparison) == ['no_moves', 'baseline', 'rule', 'rule_forecast', 'user']
        assert {strategy['episodes'] for strategy in comparison.values()} == {1}
        assert compare_with_references(run_dir, '2023-05-17', '2023-05-17')[0] == comparison
        
        # The weather is that of the tested day, the demand is the one known from the training
        assert simulation.weather_features[36].tolist() == [109, 3, 0.5, 12]
        assert simulation.expected_flow[('weekday', 8)].tolist() == [-1, 0, 1]
    
    def test_agent_learns_from_what_it_may_see(self, trained):
        """Weather and demand change with time in the training, unless they are switched off."""
        approach, run_dir, _, _ = trained
        if approach == 'candidates':
            pytest.skip('the order of the stations changes from step to step')
        with open(run_dir / NORMALIZATION_FILE, 'rb') as f:
            variance = pickle.load(f).obs_rms.var
        
        n = 3  # stations: 200, 800 and 900
        temperature, forecast = 2 * n + 1, 2 * n + 1 + 4 + 3 + 10 * n
        assert (variance[temperature] > 1) == (approach == 'article')
        # Station 800 sends out as many bikes as it receives, so its forecast is always zero
        assert (variance[forecast:forecast + n] > 0.01).tolist() == [True, False, True]
    
    def test_saved_agent_can_be_used(self, trained):
        """The saved files are enough to ask the agent for a decision."""
        _, run_dir, _, _ = trained
        model, obs_normalizer, _ = load_agent(run_dir)
        obs = np.zeros(model.observation_space.shape, dtype=np.float32)
        action, _ = model.predict(obs_normalizer.normalize_obs(obs), deterministic=True)
        assert model.action_space.contains(action)
