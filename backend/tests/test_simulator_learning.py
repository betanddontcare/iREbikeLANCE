"""Tests of reinforcement learning for trucks, on the data of Warsaw."""

import json
import os
import time

import numpy as np
import psutil
import pytest
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from simulator import agents, engine
from simulator.dataset import Dataset
from simulator.demand import DemandModel
from simulator.learning import (
    REWARD_SCALE, TOURS, Agent, Observer, Training, TruckEnv, any_fleet, create_algorithm, load_agent, save_agent, train,
    training_from_dict, training_to_dict
)
from simulator.planning import Goals
from simulator.simulation import Fleet, Simulation
from simulator.strategies import Planner
from simulator.warsaw import WARSAW_FILE

DAYS = (('2023-05-15', '2023-05-25'),)


@pytest.fixture(scope='module')
def dataset():
    return Dataset.load(WARSAW_FILE)


@pytest.fixture(scope='module')
def model(dataset):
    return DemandModel(dataset, exclude=(dataset.minute('2023-06-12'), dataset.minute('2023-06-14')))


def make_env(dataset, model, **changes):
    return TruckEnv(dataset, model, **{'fleet': Fleet(trucks=2), 'periods': DAYS, 'days': 1, **changes})


class TestEnvironment:

    @pytest.mark.parametrize('approach', ['tours', 'stations'])
    def test_follows_the_rules_of_gymnasium(self, dataset, model, approach):
        check_env(make_env(dataset, model, approach=approach), skip_render_check=True)

    def test_the_same_seed_gives_the_same_days(self, dataset, model):
        env = make_env(dataset, model, fleet=any_fleet)
        first, _ = env.reset(seed=5)
        start, demand, fleet = env.simulation.start, env.simulation.demand.start, env.simulation.fleet
        other, _ = env.reset(seed=6)
        assert not np.array_equal(first, other)
        again, _ = env.reset(seed=5)
        assert np.array_equal(first, again) and env.simulation.start == start and env.simulation.fleet == fleet
        assert np.array_equal(env.simulation.demand.start, demand)

    def test_reward_counts_lost_trips(self, dataset, model):
        env = make_env(dataset, model, reward='lost')
        env.reset(seed=1)
        lost_before = env.before[1]
        total, done = 0, False
        while not done:
            _, reward, _, done, _ = env.step(TOURS if env.simulation.now % 2 else 0)
            total += reward
        outcome = env.simulation.state.outcome
        lost = ((outcome == engine.NO_BIKE) | (outcome == engine.NO_WORKING_BIKE)).sum()
        assert total == pytest.approx(-(lost - lost_before) * REWARD_SCALE)

    def test_costs_lower_the_reward(self, dataset, model):
        rewards = []
        for goals in (Goals(), Goals(km_cost=0.1, bike_cost=0.01)):
            env = make_env(dataset, model, reward='lost', goals=goals)
            env.reset(seed=1)
            truck, log = env.truck, lambda: env.simulation.state.truck_log[:env.simulation.state.counters[engine.TRUCK_LOG]]
            stops = env.observer.choice.stops(0)
            total = sum(env.step(0)[1] for _ in range(6))
            rewards.append((total, stops, log()[:, 7].sum(), np.maximum(log()[:, 5], 0).sum(), truck))
        assert rewards[1][0] < rewards[0][0]

    def test_a_good_tour_lowers_the_expected_losses(self, dataset, model):
        env = make_env(dataset, model)
        env.reset(seed=3)
        before = env.observer.expected_loss(env.simulation)
        env.simulation.send(env.truck, env.observer.choice.stops(0))
        assert env.observer.expected_loss(env.simulation) < before

    def test_waiting(self, dataset, model):
        env = make_env(dataset, model, approach='stations')
        env.reset(seed=2)
        now, truck = env.simulation.now, env.truck
        env.step([0, 0, 0])  # no bikes to take: the truck waits
        assert env.simulation.trucks.n_stops[truck] == 0
        assert env.simulation.trucks.until[truck] == now + 15 or env.truck == truck

    def test_too_short_periods(self, dataset, model):
        with pytest.raises(ValueError, match='periods of at least 7 days'):
            make_env(dataset, model, days=7, periods=(('2023-05-15', '2023-05-18'),))


class TestSettings:

    def test_there_and_back(self):
        training = Training(approach='stations', fleet=Fleet(trucks=2, depot=(52.2, 21.0)), goals=Goals(km_cost=0.2))
        assert training_from_dict(json.loads(json.dumps(training_to_dict(training)))) == training
        assert training_from_dict({}) == Training()

    @pytest.mark.parametrize('values,reason', [
        ({'approach': 'magic'}, 'approach must be one of: tours, stations'),
        ({'algorithm': 'DQN'}, "DQN works only with tours and the 'mlp' policy"),
        ({'gamma': 1.5}, 'gamma must be'),
        ({'speed': 3}, 'Unknown settings in the training: speed'),
        ({'fleet': {'truck': 1}}, 'Unknown settings in fleet: truck'),
        ({'periods': [['2023-05-15', '2023-09-11']]}, 'must not be used for the training'),
        ({'periods': [['2023-05-15', '2023-05-01']]}, 'ends before it starts'),
        ({'periods': []}, 'at least one period')
    ])
    def test_mistakes_are_explained(self, values, reason):
        with pytest.raises(ValueError, match=reason):
            training_from_dict(values)


class TestAgent:

    def run(self, dataset, model, strategy, days=1):
        start = dataset.minute('2023-06-12')
        demand = model.generate(start, start + days * 1440, seed=1)
        return Simulation(dataset, demand, start, days * 1440, fleet=Fleet(trucks=3)).run(strategy)

    def test_starts_as_the_planner(self, dataset, model):
        env = DummyVecEnv([lambda: make_env(dataset, model)])
        agent = Agent(create_algorithm(Training(), env), 'tours', model)
        mine, planner = self.run(dataset, model, agent), self.run(dataset, model, Planner(model))
        assert np.array_equal(mine.truck_log, planner.truck_log)

    @pytest.mark.parametrize('values', [
        {'approach': 'tours'}, {'approach': 'stations'}, {'approach': 'stations', 'algorithm': 'A2C', 'policy': 'mlp'},
        {'approach': 'tours', 'algorithm': 'DQN', 'policy': 'mlp'}
    ])
    def test_saved_agent_decides_the_same(self, dataset, model, values, tmp_path):
        training = Training(**values)
        env = DummyVecEnv([lambda: make_env(dataset, model, approach=training.approach)])
        algorithm = create_algorithm(training, env)
        save_agent(algorithm, training, tmp_path / 'agent', name='Any')
        results = [
            self.run(dataset, model, strategy).truck_log
            for strategy in (Agent(algorithm, training.approach, model), load_agent(tmp_path / 'agent', model))
        ]
        assert np.array_equal(*results)

    def test_training(self, dataset):
        """Reports come on time, the agent changes, and the training can be stopped."""
        training = Training(
            approach='stations', algorithm='A2C', steps=256, n_envs=2, fleet=Fleet(trucks=3), periods=DAYS,
            test_start='2023-06-12', test_days=1
        )
        reports = []
        algorithm = train(dataset, training, lambda steps, results, _: reports.append((steps, results)), parts=2)
        assert [steps for steps, _ in reports] == [128, 256] and algorithm.num_timesteps == 256
        assert set(reports[0][1]) == {'agent', 'planner', 'rule'}
        assert 0.5 < reports[0][1]['rule'] < reports[0][1]['planner'] < 1

        algorithm = train(dataset, training, lambda *_: False, parts=4)
        assert algorithm.num_timesteps == 64


class TestObserver:

    def test_sees_the_time_and_the_fleet(self, dataset, model):
        env = make_env(dataset, model, fleet=Fleet(trucks=4, capacity=10))
        observation, _ = env.reset(seed=1)
        assert observation[9] == pytest.approx(0.4) and observation[10] == pytest.approx(0.5)
        # Trucks begin to work at five in the morning
        assert np.arctan2(observation[1], observation[2]) * 24 / (2 * np.pi) == pytest.approx(5, abs=0.02)

    def test_numbers_are_of_similar_size(self, dataset, model):
        for approach in ('tours', 'stations'):
            env = make_env(dataset, model, approach=approach)
            env.reset(seed=1)
            seen = [env.step(env.action_space.sample())[0] for _ in range(40)]
            assert np.isfinite(seen).all() and np.abs(seen).max() < 30

    def test_unknown_approach(self, model):
        with pytest.raises(KeyError):
            Observer('magic', model)


class TestAgentsOnDisk:

    SMALL = Training(approach='stations', algorithm='A2C', steps=128, n_envs=2, periods=DAYS, test_start='2023-06-12', test_days=1)

    def wait(self, agent, folder, statuses, seconds=120):
        for _ in range(seconds * 5):
            described = agents.describe(agent, folder)
            if described['status'] in statuses:
                return described
            time.sleep(0.2)
        raise AssertionError(f"Still {described}")

    def test_life_of_an_agent(self, tmp_path):
        """Created, trained in the background, used and removed."""
        folder = str(tmp_path / 'agents')
        assert agents.list_agents(folder) == []
        agent = agents.create('Mój agent: próba 1', self.SMALL, folder)
        assert agent == 'm_j_agent_pr_ba_1' and agents.create('Mój agent: próba 1', self.SMALL, folder) == agent + '_2'
        with pytest.raises(ValueError, match='has not learned anything yet'):
            agents.check_trained(agent, folder)

        agents.start(agent, folder)
        assert agents.describe(agent, folder)['status'] in ('starting', 'training')
        described = self.wait(agent, folder, ('done', 'error'))
        assert described['status'] == 'done', described
        assert described['steps'] == 128 and described['usable'] and 'process' not in described
        assert described['name'] == 'Mój agent: próba 1' and described['tests'][-1]['agent'] > 0
        assert {item['id'] for item in agents.list_agents(folder)} == {agent, agent + '_2'}
        assert agents.stop(agent, folder) is False
        agents.remove(agent, folder)
        assert not os.path.exists(os.path.join(folder, agent))

    def test_stopped(self, tmp_path):
        folder = str(tmp_path)
        agent = agents.create('Long', Training(steps=10_000_000, n_envs=2), folder)
        process = agents.start(agent, folder)
        self.wait(agent, folder, ('training',))
        assert agents.stop(agent, folder)
        assert agents.describe(agent, folder)['status'] == 'cancelled' and not psutil.pid_exists(process.pid)

    @pytest.mark.skipif(os.name == 'nt', reason='the simulations have no own processes there')
    def test_killed(self, tmp_path):
        """Simulations do not outlive a training that was killed."""
        agent = agents.create('Killed', Training(steps=10_000_000, n_envs=2), str(tmp_path))
        process = psutil.Process(agents.start(agent, str(tmp_path)).pid)
        while not (workers := process.children()):
            time.sleep(0.2)
        process.kill()
        assert psutil.wait_procs(workers, timeout=20)[1] == []
        assert agents.describe(agent, str(tmp_path))['status'] == 'error'

    def test_interrupted(self, tmp_path):
        agent = agents.create('Lost', self.SMALL, str(tmp_path))
        # The number of the process belongs now to another one
        progress = {'status': 'training', 'steps': 5, 'tests': [], 'process': [os.getpid(), 1.0]}
        (tmp_path / agent / 'progress.json').write_text(json.dumps(progress))
        described = agents.describe(agent, str(tmp_path))
        assert described['status'] == 'error' and described['error'] == 'The training was interrupted'
        assert agents.stop(agent, str(tmp_path)) is False

    def test_failed(self, tmp_path):
        folder = tmp_path / agents.create('Wrong days', Training(periods=(('2022-01-01', '2022-01-30'),)), str(tmp_path))
        assert agents.train_in_folder(str(folder)) is False
        assert json.loads((folder / 'progress.json').read_text())['status'] == 'error'

    @pytest.mark.parametrize('name', ['..', '../agents', '/etc', '', None, 'nobody'])
    def test_only_agents_can_be_opened(self, tmp_path, name):
        agents.create('One', self.SMALL, str(tmp_path / 'agents'))
        with pytest.raises(ValueError, match='There is no agent'):
            agents.folder_of(name, str(tmp_path / 'agents'))
