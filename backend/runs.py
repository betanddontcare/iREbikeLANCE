"""
Saved trainings. Every training keeps its model, settings and results in its own folder, so that different
approaches can be compared and downloaded also after a restart of the backend.
"""

import io
import json
import logging
import os
import zipfile

logger = logging.getLogger(__name__)

MODEL_FILE = 'final_model.zip'
NORMALIZATION_FILE = 'vec_normalize.pkl'  # statistics that scale the observations, needed to use the model
SETUP_FILE = 'training_setup.json'        # stations, period, reward weights and learning approach
RESULTS_FILE = 'results.json'             # results on the training period
TESTS_FILE = 'tests.json'                 # results on the tested periods, together with reference strategies

def save_json(run_dir, filename, data):
    """Save data in the folder of a training."""
    with open(os.path.join(run_dir, filename), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

def load_json(run_dir, filename):
    """Load data from the folder of a training."""
    with open(os.path.join(run_dir, filename), 'r', encoding='utf-8') as f:
        return json.load(f)

def load_run(run_dir):
    """Load a finished training, or None when the folder does not hold a complete one."""
    needed = [MODEL_FILE, NORMALIZATION_FILE, SETUP_FILE, RESULTS_FILE]
    if not all(os.path.exists(os.path.join(run_dir, filename)) for filename in needed):
        return None  # cancelled, failed or saved by an older version
    
    try:
        return {
            'id': os.path.basename(run_dir),
            'path': run_dir,
            'model_path': os.path.join(run_dir, MODEL_FILE),
            'setup': load_json(run_dir, SETUP_FILE),
            'results': load_json(run_dir, RESULTS_FILE),
            'tests': load_json(run_dir, TESTS_FILE) if os.path.exists(os.path.join(run_dir, TESTS_FILE)) else {}
        }
    except (OSError, ValueError) as e:
        logger.warning(f"Skipping the training in {run_dir}: {e}")
        return None

def list_runs(models_dir):
    """All finished trainings, the newest first."""
    if not os.path.isdir(models_dir):
        return []
    runs = [load_run(os.path.join(models_dir, name)) for name in os.listdir(models_dir)]
    return sorted(filter(None, runs), key=lambda run: run['results']['created'], reverse=True)

def find_run(models_dir, run_id):
    """Find a finished training by its id. Only real folder names match, never paths to other places."""
    if not isinstance(run_id, str) or not os.path.isdir(models_dir) or run_id not in os.listdir(models_dir):
        return None
    return load_run(os.path.join(models_dir, run_id))

def save_test(run, period, test):
    """Add the results of a tested period to a training."""
    run['tests'][period] = test
    save_json(run['path'], TESTS_FILE, run['tests'])

def pack_run(run):
    """Pack everything needed to use the trained agent elsewhere into one zip archive."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as package:
        for filename in [MODEL_FILE, NORMALIZATION_FILE, SETUP_FILE, RESULTS_FILE, TESTS_FILE]:
            path = os.path.join(run['path'], filename)
            if os.path.exists(path):
                package.write(path, filename)
    archive.seek(0)
    return archive
