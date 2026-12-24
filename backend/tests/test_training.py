"""Test training, evaluation and model comparison."""

import os
from queue import Queue

import numpy as np
import pandas as pd
import pytest

from conftest import write_small_dataset
from app import create_test_environment
from environment import BikeSharingEnv
from training import (
    compare_models_baseline_vs_user, load_training_setup, run_episodes,
    train_with_distance_awareness_with_debug
)

def drain(queue):
    """All messages sent to the status queue."""
    return [queue.get() for _ in range(queue.qsize())]

@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    """Train for one PPO rollout on two days; return the output directory, metrics and messages."""
    output_dir = tmp_path_factory.mktemp('model')
    dataset = write_small_dataset(output_dir)
    queue = Queue()
    _, metrics = train_with_distance_awareness_with_debug(
        json_trips_path=dataset['trips'],
        json_bike_counts_path=dataset['stations'],
        station_info_json=dataset['output_1'],
        station_attributes_path=dataset['attributes'],
        output_dir=str(output_dir),
        n_stations=3,
        start_date='2023-05-15',
        end_date='2023-05-16',
        total_timesteps=2048,
        device='cpu',
        status_queue=queue
    )
    return output_dir, metrics, drain(queue)

class TestTrainingRun:
    """Test a short real training on a small dataset."""
    
    def test_results_describe_the_final_model(self, trained):
        """The reported metrics come from the saved model, evaluated on every training day."""
        _, metrics, _ = trained
        charts = metrics['training_metrics']
        
        assert charts['timesteps'] == [2048]
        assert metrics['success_rate_eval'] == charts['trip_success_rate'][-1]
        assert metrics['mean_reward'] == charts['rewards'][-1]
        assert metrics['eval_episodes'] == 2
    
    def test_live_metrics(self, trained):
        """Progress only grows and finished episodes are counted."""
        _, _, messages = trained
        progress = [message['progress'] for message in messages]
        live_metrics = [message['metrics'] for message in messages if 'metrics' in message]
        
        assert progress == sorted(progress)
        assert live_metrics
        # An episode has 96 steps
        assert all(metrics['episodes'] == metrics['timestep'] // 96 for metrics in live_metrics)
    
    def test_model_can_be_compared_on_other_days(self, trained, monkeypatch):
        """The comparison takes the stations from the training and gives the same results every time."""
        output_dir, _, _ = trained
        model_path = os.path.join(output_dir, 'final_model.zip')
        setup = load_training_setup(model_path)
        assert setup['station_uids'] == ['200', '800', '900']
        
        monkeypatch.setattr('app.get_data_file_path', lambda name: os.path.join(output_dir, name))
        env = create_test_environment(setup, '2023-05-17', '2023-05-17')
        assert env.station_uids == setup['station_uids']
        
        results = compare_models_baseline_vs_user(model_path, env)
        assert results['user']['episodes'] == results['baseline']['episodes'] == 1
        assert compare_models_baseline_vs_user(model_path, env) == results

class TestRunEpisodes:
    """Test how episodes are summed up."""
    
    @pytest.fixture
    def env(self):
        """Two stations 3 km apart, without trips, for one day."""
        steps = pd.date_range('2023-05-15', '2023-05-16', freq='15min')
        return BikeSharingEnv(
            grouped_trips={ts: [] for ts in steps},
            grouped_bike_counts={ts: {'101': 10, '102': 10} for ts in steps[:-1]},
            station_uids=['101', '102'],
            station_capacity={'101': 20, '102': 20},
            distance_matrix=np.array([[0, 3], [3, 0]])
        )
    
    def test_summary_covers_all_moves(self, env):
        """Totals and averages cover the whole episode, not only the decisions listed in the UI."""
        moves = iter([np.array([i % 2, (i + 1) % 2, 2]) for i in range(96)])
        result = run_episodes(env, lambda obs: next(moves), 'Trained')
        
        assert result['total_relocations'] == 192
        assert result['avg_distance'] == 3
        assert len(result['decisions']) == 10
    
    def test_agent_that_never_moves_bikes(self, env):
        """No moves and no trips give zeros: NaN would break the JSON answer."""
        result = run_episodes(env, lambda obs: np.array([0, 0, 0]), 'Trained')
        
        assert result['total_relocations'] == 0
        assert result['avg_distance'] == 0
        assert result['success_rate'] == 0
        assert not any(np.isnan(value) for value in result.values() if isinstance(value, float))
