"""
Web interface of the simulator: scenarios, replays for the map, reports and training of agents.
"""

import logging
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
from flask import Blueprint, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from simulator import agents
from simulator.own import describe_own
from simulator.report import by_clock, pack_report
from simulator.scenario import STRATEGIES, Laboratory, Scenario, changed, check, default_scenario
from simulator.system import load_system

logger = logging.getLogger(__name__)

blueprint = Blueprint('simulator', __name__, url_prefix='/api/simulator')

MOST_RUNS = 12              # finished runs kept in memory
MOST_DAYS = 2000            # of all scenarios in these runs together; a day takes about half a megabyte
MOST_SCENARIOS = 30         # in one run
MOST_REPEATS = 30
FRAME_MINUTES = 10          # step of the replay
WORKING = ('waiting', 'running')


class Run:
    """Scenarios simulated together in the background."""

    def __init__(self, scenarios, repeats, setting=None, values=None):
        self.id = uuid.uuid4().hex[:12]
        self.created = time.strftime('%Y-%m-%dT%H:%M:%S')
        self.scenarios, self.repeats = scenarios, repeats
        self.setting, self.values = setting, values  # of a sweep
        self.status, self.done, self.total = 'waiting', 0, len(scenarios) * repeats
        self.error, self.answers, self.records, self.stopped = None, None, None, False

    @property
    def days(self):
        return sum(scenario.days for scenario in self.scenarios)

    def execute(self, laboratory):
        def progress(done, total):
            self.done, self.total = done, total
            return not self.stopped

        if self.stopped:
            self.status = 'cancelled'
            return
        self.status = 'running'
        try:
            answers = laboratory.run_all(self.scenarios, self.repeats, progress)
            self.records = laboratory.records_for(self.scenarios)
            self.answers = answers
            self.status = 'done'
        except InterruptedError:
            self.status = 'cancelled'
        except ValueError as error:
            self.status, self.error = 'error', str(error)
        except Exception as error:
            logger.exception("The simulation failed")
            self.status, self.error = 'error', f'{type(error).__name__}: {error}'

    def brief(self):
        """The state of the run and its main result."""
        data = {
            'id': self.id, 'created': self.created, 'status': self.status, 'done': self.done, 'total': self.total,
            'error': self.error, 'names': [scenario.name for scenario in self.scenarios], 'repeats': self.repeats,
            'setting': self.setting, 'values': self.values
        }
        if self.answers:
            data['served_share'] = [answer.table()['served_share'] for answer in self.answers]
        return data

    def full(self):
        """Everything that the page shows, without the replay."""
        data = self.brief()
        if self.answers:
            data['records'] = self.records
            data['answers'] = [describe_answer(answer, self.answers, number) for number, answer in enumerate(self.answers)]
        return data


def describe_answer(answer, answers, number):
    requests, served = by_clock(answer)
    return {
        'scenario': answer.scenario.to_dict(), 'table': answer.table(),
        'against_first': answer.against(answers[0]) if number else None,
        'against_previous': answer.against(answers[number - 1]) if number else None,
        'runs': {name: [summary[name] for summary in answer.summaries] for name in ('served_a_day', 'cost_a_day')},
        'by_clock': {'requests': requests / answer.scenario.days, 'served': served / answer.scenario.days},
        'stations': {name: np.round(values, 3) for name, values in answer.stations().items()}
    }


def plain(value):
    """Numbers of numpy as numbers of JSON; what cannot be written there, such as infinity, becomes null."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind == 'f' and not np.isfinite(value).all():
            return plain(value.tolist())
        return value.tolist()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class Service:
    """Data, laboratory and runs of the running backend."""

    def __init__(self):
        self.runs = OrderedDict()
        self.lock = threading.Lock()        # for the list of runs
        self.loading = threading.Lock()
        self.working = threading.Lock()     # one run at a time, each one uses all processors
        self._laboratory = None

    @property
    def laboratory(self):
        with self.loading:
            if self._laboratory is None:
                self._laboratory = Laboratory(load_system())
            return self._laboratory

    def start(self, run):
        with self.lock:
            self.runs[run.id] = run
            self._forget_old_runs()

        def work():
            with self.working:
                run.execute(self.laboratory)

        threading.Thread(target=work, daemon=True, name=f'simulation-{run.id}').start()

    def _forget_old_runs(self):
        for key, old in list(self.runs.items()):
            if len(self.runs) <= MOST_RUNS and sum(run.days for run in self.runs.values()) <= MOST_DAYS:
                break
            if old.status not in WORKING:
                del self.runs[key]

    def find(self, key):
        with self.lock:
            run = self.runs.get(key)
        if run is None:
            raise LookupError("This simulation is not in the memory any more. Run it again")
        return run


service = Service()


# Answers and errors

def answer(data, status=200):
    return jsonify(plain(data)), status


@blueprint.errorhandler(Exception)
def explain(error):
    if isinstance(error, HTTPException):
        return answer({'error': error.description}, error.code)
    if isinstance(error, LookupError) and not isinstance(error, (KeyError, IndexError)):
        return answer({'error': str(error)}, 404)
    if isinstance(error, ValueError):
        return answer({'error': str(error)}, 400)
    logger.exception("The request failed")
    return answer({'error': f'{type(error).__name__}: {error}'}, 500)


def body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("The request needs a JSON object")
    return data


def whole_number(data, name, default, lowest, highest):
    value = data.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lowest <= value <= highest:
        raise ValueError(f"{name} must be a whole number from {lowest} to {highest}")
    return value


# The system

@blueprint.get('/info')
def info():
    """The system, the default settings and what can be chosen."""
    data = service.laboratory.dataset
    first, last = data.local_time([data.reading_minutes[0], data.end]).strftime('%Y-%m-%d')
    return answer({
        'name': data.name, 'first_day': first, 'last_day': last, 'has_weather': bool(data.weather),
        'has_relocations': bool(data.trip_relocated.any()), 'known_bikes': data.known_bikes,
        'currency': data.notes.get('currency', 'PLN'),
        'stations': [
            {'id': str(uid), 'name': str(name), 'lat': float(lat), 'lon': float(lon), 'racks': int(racks)}
            for uid, name, lat, lon, racks in zip(
                data.station_ids, data.station_names, data.lat, data.lon, data.racks)
        ],
        'scenario': default_scenario(data).to_dict(), 'training': agents.default_training(data)
    })


@blueprint.get('/strategies')
def strategies():
    """Everything that can move bikes. Read again every time, because files of own strategies may change."""
    return answer({
        'built_in': STRATEGIES, 'own': describe_own(), 'agents': agents.list_agents()
    })


# Runs

@blueprint.post('/runs')
def start_run():
    """Simulate {'scenarios': [...], 'repeats': 5} or a sweep {'scenario': {...}, 'setting': ..., 'values': [...]}."""
    data = body()
    repeats = whole_number(data, 'repeats', 5, 1, MOST_REPEATS)
    setting, values = data.get('setting'), None
    if setting is not None:
        base, values = Scenario.from_dict(data.get('scenario')), data.get('values')
        if not isinstance(values, list) or not values:
            raise ValueError("A sweep needs a list of values")
        try:
            scenarios = [changed(base, setting, value) for value in values]
        except TypeError as error:
            raise ValueError(f"Wrong value of {setting}: {error}") from None
    else:
        listed = data.get('scenarios')
        if not isinstance(listed, list) or not listed:
            raise ValueError("There is no scenario to simulate")
        scenarios = [Scenario.from_dict(item) for item in listed]
    if len(scenarios) > MOST_SCENARIOS:
        raise ValueError(f"At most {MOST_SCENARIOS} scenarios can be simulated together")
    run = Run(scenarios, repeats, setting, values)
    if run.days > MOST_DAYS:
        raise ValueError(f"All scenarios together can have at most {MOST_DAYS} days")
    for scenario in scenarios:
        check(service.laboratory.dataset, scenario)
    service.start(run)
    return answer({'id': run.id}, 202)


@blueprint.get('/runs')
def list_runs():
    with service.lock:
        runs = list(service.runs.values())
    return answer({'runs': [run.brief() for run in reversed(runs)]})


@blueprint.get('/runs/<key>')
def get_run(key):
    return answer(service.find(key).full())


@blueprint.delete('/runs/<key>')
def delete_run(key):
    """Stop the run if it is working, otherwise forget it."""
    run = service.find(key)
    run.stopped = True
    if run.status not in WORKING:
        with service.lock:
            service.runs.pop(key, None)
    return answer({'id': key})


@blueprint.get('/runs/<key>/replay')
def replay(key):
    """One day of the first simulation of a scenario, for the map."""
    run = service.find(key)
    number, day = (request.args.get(name, 0, type=int) for name in ('scenario', 'day'))
    if not run.answers or not 0 <= number < len(run.answers) or not 0 <= day < run.scenarios[number].days:
        raise ValueError("There is no such scenario or day")
    return answer(replay_day(run.answers[number].first, day))


def replay_day(result, day):
    """Everything that happened in one day, with times in minutes of this day."""
    simulation, demand = result.simulation, result.simulation.demand
    data, fleet = simulation.dataset, simulation.fleet
    first, last = day * 1440, (day + 1) * 1440

    moments = np.arange(first, last + 1, FRAME_MINUTES)
    rows = np.clip(np.searchsorted(result.log_minutes, moments, side='right') - 1, 0, len(result.log) - 1)
    end = demand.start + demand.duration
    shown = result.served & (demand.start < last) & (end > first)
    lost = result.lost & (demand.start >= first) & (demand.start < last)

    trucks = []
    for truck in range(fleet.trucks):
        stops = result.truck_log[result.truck_log[:, 0] == truck]
        before = np.concatenate([[data.n_stations], stops[:-1, 1]])  # at the start trucks are in the depot
        in_day = (stops[:, 4] > first) & (stops[:, 2] < last)
        places = np.column_stack([before, stops[:, 1]])[in_day].astype(int)
        trucks.append({
            'from': places[:, 0], 'to': places[:, 1], 'departure': np.round(stops[in_day, 2] - first, 1),
            'arrival': np.round(stops[in_day, 3] - first, 1), 'end': np.round(stops[in_day, 4] - first, 1),
            'bikes': stops[in_day, 5].astype(int), 'load': stops[in_day, 6].astype(int)
        })
    moves = result.relocations
    moves = moves[(moves[:, 1] > first) & (moves[:, 0] < last)]
    return {
        'date': data.local_time(simulation.start + first).strftime('%Y-%m-%d'), 'frame_minutes': FRAME_MINUTES,
        'bikes': result.log[rows], 'depot': fleet.depot or (data.lat.mean(), data.lon.mean()), 'trucks': trucks,
        'trips': {'from': result.rented_at[shown], 'to': demand.destination[shown],
                  'start': demand.start[shown] - first, 'end': end[shown] - first},
        'lost': {'station': demand.origin[lost], 'minute': demand.start[lost] - first},
        'relocations': {'start': moves[:, 0] - first, 'end': moves[:, 1] - first, 'from': moves[:, 2], 'to': moves[:, 3],
                        'bikes': moves[:, 4]}
    }


@blueprint.get('/runs/<key>/report')
def report(key):
    """All results as a page and tables, in one archive."""
    run = service.find(key)
    if not run.answers:
        raise ValueError("The simulation has not finished")
    return send_file(pack_report(run.answers, run.repeats, run.records), mimetype='application/zip', as_attachment=True,
                     download_name=f'simulation_{run.created.replace(":", "")}.zip')


# Agents

@blueprint.post('/agents')
def train_agent():
    """Start the training of a new agent: {'name': ..., 'training': {...}}."""
    data = body()
    training = agents.training_from_dict(data.get('training') or {})
    if any(agent['status'] in agents.WORKING for agent in agents.list_agents()):
        return answer({'error': "Another agent is being trained. Wait for it or stop it"}, 409)
    agent = agents.create(data.get('name') or 'Agent', training)
    agents.start(agent)
    return answer({'id': agent}, 202)


@blueprint.post('/agents/<agent>/stop')
def stop_agent(agent):
    return answer({'stopped': agents.stop(agent)})


@blueprint.delete('/agents/<agent>')
def delete_agent(agent):
    agents.remove(agent)
    return answer({'id': agent})
