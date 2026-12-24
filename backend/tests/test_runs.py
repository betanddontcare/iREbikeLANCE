"""Test the saved trainings."""

import zipfile

from conftest import save_run
from runs import MODEL_FILE, NORMALIZATION_FILE, RESULTS_FILE, SETUP_FILE, TESTS_FILE, find_run, list_runs, pack_run, save_test

class TestRuns:
    """Test listing, finding and packing the trainings saved on the disk."""
    
    def test_newest_first(self, tmp_path):
        """Trainings are ordered by the time they were finished, not by the name of the folder."""
        save_run(tmp_path, 'b', created='2026-01-02T10:00:00')
        save_run(tmp_path, 'a', created='2026-01-01T10:00:00')
        save_run(tmp_path, 'c', created='2026-01-03T10:00:00')
        assert [run['id'] for run in list_runs(tmp_path)] == ['c', 'b', 'a']
    
    def test_no_trainings_yet(self, tmp_path):
        """The folder appears with the first training."""
        assert list_runs(tmp_path / 'trained_models') == []
        assert find_run(tmp_path / 'trained_models', 'a') is None
    
    def test_incomplete_trainings_are_skipped(self, tmp_path):
        """Cancelled trainings and damaged files must not hide the other ones."""
        save_run(tmp_path, 'good')
        (save_run(tmp_path, 'cancelled') / RESULTS_FILE).unlink()
        (save_run(tmp_path, 'damaged') / SETUP_FILE).write_text('{"station_uids": [', encoding='utf-8')
        (tmp_path / 'notes.txt').write_text('not a training', encoding='utf-8')
        assert [run['id'] for run in list_runs(tmp_path)] == ['good']
    
    def test_id_is_not_a_path(self, tmp_path):
        """An id from a request cannot lead outside the folder with the trainings."""
        models = tmp_path / 'trained_models'
        save_run(tmp_path, 'outside')
        save_run(models, 'inside')
        
        assert find_run(models, 'inside')['id'] == 'inside'
        for run_id in ('../outside', str(tmp_path / 'outside'), 'inside/../../outside', '..', '.', '', None, 5):
            assert find_run(models, run_id) is None
    
    def test_tests_are_kept(self, tmp_path):
        """Results of a tested period stay with the training; a new test of the same period replaces the old one."""
        save_run(tmp_path, 'a')
        for period, days in (('May', 1), ('June', 2), ('May', 3)):
            save_test(find_run(tmp_path, 'a'), period, {'days': days})
        assert find_run(tmp_path, 'a')['tests'] == {'May': {'days': 3}, 'June': {'days': 2}}
    
    def test_package_has_everything_to_use_the_agent(self, tmp_path):
        """The model alone is not enough: it needs normalized observations and the same settings."""
        save_run(tmp_path, 'a')
        with zipfile.ZipFile(pack_run(find_run(tmp_path, 'a'))) as package:
            assert set(package.namelist()) == {MODEL_FILE, NORMALIZATION_FILE, SETUP_FILE, RESULTS_FILE}
            assert package.read(MODEL_FILE) == b'model'
        
        save_test(find_run(tmp_path, 'a'), 'May', {'days': 1})
        with zipfile.ZipFile(pack_run(find_run(tmp_path, 'a'))) as package:
            assert TESTS_FILE in package.namelist()
