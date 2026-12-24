"""Test the benchmark script."""

import sys

import benchmark
from config import APPROACH_PRESETS
from conftest import use_data_dir, write_small_dataset

class TestBenchmark:
    """Test comparing approaches from the command line."""
    
    def test_table(self):
        """The table shows averages, and deviations only where the trainings differ."""
        def test(success, bikes):
            return {'success_rate': success, 'avg_reward': -1.0, 'avg_relocations_per_episode': bikes,
                    'moves_per_episode': 4, 'avg_distance': 2.5}
        
        table = benchmark.format_table({'Rule': [test(70, 10), test(70, 10)], 'Agent': [test(60, 20), test(70, 30)]})
        assert table.splitlines()[2:] == [
            '| Rule | 70.0 | -1.0 | 10 | 4 | 2.5 |',
            '| Agent | 65.0 ± 5.0 | -1.0 | 25 ± 5 | 4 | 2.5 |'
        ]
    
    def test_finished_trainings_are_reused(self, tmp_path, monkeypatch, capsys):
        """Every approach is trained with every seed; an interrupted comparison continues where it stopped."""
        write_small_dataset(tmp_path)
        use_data_dir(monkeypatch, tmp_path)
        monkeypatch.setattr(benchmark, 'DATA_DIR', str(tmp_path))
        for preset in APPROACH_PRESETS.values():
            monkeypatch.setitem(preset['settings'], 'rollout_steps', 128)
            monkeypatch.setitem(preset['settings'], 'batch_size', 64)
        
        def run_benchmark(*seeds):
            monkeypatch.setattr(sys, 'argv', [
                'benchmark.py', '--stations', '3', '--steps', '128', '--device', 'cpu', '--seeds', *seeds,
                '--train', '2023-05-15', '2023-05-16', '--test', '2023-05-17', '2023-05-17'
            ])
            benchmark.main()
            output = [line for line in capsys.readouterr().out.splitlines() if ' - INFO - ' not in line]
            return sum(line.startswith('Training:') for line in output), output
        
        trainings, _ = run_benchmark('1')
        assert trainings == 2
        trainings, output = run_benchmark('1', '2')
        assert trainings == 2
        assert [line.split(' | ')[0] for line in output if line.startswith('| ')][2:] == [
            '| No Moves', '| Baseline (Random)', '| Simple Rule', '| Simple Rule + Forecast',
            '| Agent: Article, 128 steps', '| Agent: Candidate stations, 128 steps'
        ]
        trainings, repeated = run_benchmark('1', '2')
        assert trainings == 0
        assert repeated[-8:] == output[-8:]  # the same table
