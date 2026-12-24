"""
Agents on disk: each one has a folder with its settings, progress and, when the training is over, the network.

Training runs in its own process, which writes its progress to a file. So it goes on when the page is closed, and
a restarted backend finds it again.

    python -m simulator.agents <folder>      train the agent described in <folder>/agent.json
"""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import replace

import pandas as pd
import psutil

from simulator.files import read_json, write_json
from simulator.learning import TRAINING_DAYS, Training, load_agent, save_agent, train, training_from_dict, training_to_dict
from simulator.system import load_system
from simulator.warsaw import DATA_DIR

logger = logging.getLogger(__name__)

AGENTS_DIR = os.path.join(DATA_DIR, 'agents')
AGENT_NAME = 'agent'  # the weights and settings of the agent
SETTINGS_FILE, WEIGHTS_FILE, PROGRESS_FILE = AGENT_NAME + '.json', AGENT_NAME + '.pt', 'progress.json'
WORKING = ('starting', 'training')
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def folder_of(agent, agents_dir=None):
    """Folder of the agent. Only names of real folders match, never paths to other places."""
    agents_dir = agents_dir or AGENTS_DIR
    if not isinstance(agent, str) or not os.path.isdir(agents_dir) or agent not in os.listdir(agents_dir):
        raise ValueError(f"There is no agent '{agent}'")
    return os.path.join(agents_dir, agent)


def describe(agent, agents_dir=None):
    """Name, settings, status and results of the tests of an agent, or None when the folder is something else."""
    folder = os.path.join(agents_dir or AGENTS_DIR, agent)
    settings = read_json(os.path.join(folder, SETTINGS_FILE))
    if settings is None:
        return None
    progress = read_json(os.path.join(folder, PROGRESS_FILE)) or {'status': 'starting', 'steps': 0, 'tests': []}
    process = progress.pop('process', None)
    if progress['status'] in WORKING and _find_process(process) is None:
        if process or time.time() - os.path.getmtime(os.path.join(folder, SETTINGS_FILE)) > 60:
            progress.update(status='error', error='The training was interrupted')
    return {
        'id': agent, 'name': settings['name'], 'created': settings.get('created'), 'training': settings['training'],
        'usable': os.path.exists(os.path.join(folder, WEIGHTS_FILE)), **progress
    }


def _identify(process):
    """Number and start of a process. The number alone may later belong to another one."""
    return [process.pid, process.create_time()]


def _find_process(identity):
    """The process with the given number and start, if it still works."""
    try:
        process = psutil.Process(identity[0])
        same = abs(process.create_time() - identity[1]) < 1
        return process if same and process.status() != psutil.STATUS_ZOMBIE else None
    except (psutil.Error, TypeError):
        return None


def list_agents(agents_dir=None):
    """All agents, the newest first."""
    agents_dir = agents_dir or AGENTS_DIR
    if not os.path.isdir(agents_dir):
        return []
    agents = [describe(name, agents_dir) for name in sorted(os.listdir(agents_dir))]
    return sorted(filter(None, agents), key=lambda agent: agent['created'] or '', reverse=True)


def default_training(dataset):
    """Days for the training and for the test that suit the data, as plain settings."""
    training = Training()
    first = dataset.local_time(int(dataset.reading_minutes[0])).ceil('D')
    last = dataset.local_time(dataset.end).floor('D') - pd.Timedelta(days=1)  # the last whole day
    test = pd.Timestamp(training.test_start)
    if first <= pd.Timestamp(training.periods[0][0]) and test + pd.Timedelta(days=training.test_days - 1) <= last:
        return training_to_dict(training)
    test_days = min(training.test_days, (last - first).days + 1 - TRAINING_DAYS)
    if test_days < 1:
        return training_to_dict(training)  # too few days for any training; it will be explained when it starts
    test = last - pd.Timedelta(days=test_days - 1)
    days = [moment.strftime('%Y-%m-%d') for moment in (first, test - pd.Timedelta(days=1), test)]
    return training_to_dict(replace(training, periods=((days[0], days[1]),), test_start=days[2], test_days=test_days))


def create(name, training, agents_dir=None):
    """Make a folder for a new agent. Returns its identifier."""
    agents_dir = agents_dir or AGENTS_DIR
    name = str(name).strip() or 'Agent'
    short = re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_') or 'agent'
    os.makedirs(agents_dir, exist_ok=True)
    agent, number = short, 2
    while True:
        try:
            os.mkdir(os.path.join(agents_dir, agent))
            break
        except FileExistsError:
            agent, number = f'{short}_{number}', number + 1
    write_json(os.path.join(agents_dir, agent, SETTINGS_FILE), {
        'name': name, 'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'training': training_to_dict(training)
    })
    return agent


def start(agent, agents_dir=None):
    """Train the agent in a new process, which goes on when the backend stops."""
    folder = folder_of(agent, agents_dir)
    apart = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == 'nt' else {'start_new_session': True}
    with open(os.path.join(folder, 'output.log'), 'w', encoding='utf-8') as output:
        process = subprocess.Popen(
            [sys.executable, '-m', 'simulator.agents', os.path.abspath(folder)], cwd=BACKEND_DIR, stdout=output,
            stderr=subprocess.STDOUT, **apart
        )
    progress = {'status': 'starting', 'steps': 0, 'tests': [], 'process': _identify(psutil.Process(process.pid))}
    try:
        with open(os.path.join(folder, PROGRESS_FILE), 'x', encoding='utf-8') as file:
            json.dump(progress, file)
    except FileExistsError:
        pass  # the training has already written more
    return process


def stop(agent, agents_dir=None):
    """Stop the training of an agent, with its simulations."""
    folder = folder_of(agent, agents_dir)
    progress = read_json(os.path.join(folder, PROGRESS_FILE)) or {}
    process = _find_process(progress.get('process'))
    if progress.get('status') not in WORKING or process is None:
        return False
    family = process.children(recursive=True) + [process]
    for member in family:
        try:
            member.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(family, timeout=5)
    for member in alive:
        member.kill()
    latest = read_json(os.path.join(folder, PROGRESS_FILE)) or progress
    write_json(os.path.join(folder, PROGRESS_FILE), {**latest, 'status': 'cancelled', 'process': None})
    return True


def remove(agent, agents_dir=None):
    stop(agent, agents_dir)
    shutil.rmtree(folder_of(agent, agents_dir))


def load(agent, model, goals=None, agents_dir=None):
    """The trained agent as a strategy for a demand model."""
    return load_agent(os.path.join(check_trained(agent, agents_dir), AGENT_NAME), model, goals)


def check_trained(agent, agents_dir=None):
    """Folder of the agent. ValueError when it cannot be used yet."""
    folder = folder_of(agent, agents_dir)
    if not os.path.exists(os.path.join(folder, WEIGHTS_FILE)):
        raise ValueError(f"The agent '{agent}' has not learned anything yet")
    return folder


def train_in_folder(folder, dataset=None, parts=20):
    """Train the agent described in the folder and write its progress and results there."""
    settings = read_json(os.path.join(folder, SETTINGS_FILE))
    training = training_from_dict(settings['training'])
    progress = {'status': 'training', 'steps': 0, 'total': training.steps, 'seconds': 0, 'tests': [],
                'process': _identify(psutil.Process())}
    write_json(os.path.join(folder, PROGRESS_FILE), progress)
    began = time.time()

    def save(algorithm):
        save_agent(
            algorithm, training, os.path.join(folder, AGENT_NAME), name=settings['name'], created=settings['created'],
            system=dataset.name
        )

    def report(steps, tests, algorithm):
        progress['steps'], progress['seconds'] = int(steps), round(time.time() - began)
        progress['tests'].append({'steps': int(steps), **tests})
        save(algorithm)  # so that a stopped training also leaves an agent
        write_json(os.path.join(folder, PROGRESS_FILE), progress)
        logger.info("%d decisions, people served in the test: %s", steps,
                    ', '.join(f'{name} {share * 100:.2f}%' for name, share in tests.items()))

    try:
        dataset = dataset or load_system()
        save(train(dataset, training, report, parts))
        progress.update(status='done', steps=training.steps, seconds=round(time.time() - began), process=None)
    except Exception as error:
        logger.exception("The training failed")
        progress.update(status='error', error=str(error), process=None)
    write_json(os.path.join(folder, PROGRESS_FILE), progress)
    return progress['status'] == 'done'


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    sys.exit(0 if train_in_folder(sys.argv[1]) else 1)
