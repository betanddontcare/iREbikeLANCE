"""
Reinforcement learning for trucks: environments, policies and training.

Whenever a truck is free, the agent decides what it does next. There are two approaches:

- 'tours': the agent chooses among the best tours of the planner. It starts from a sensible plan and learns when to
  depart from it;
- 'stations': the agent chooses a station with many bikes, a station with few of them and the load. It gets only
  simple facts about the stations and has to learn everything else.
"""

import io
import json
import multiprocessing
import os
import threading
import time
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.dqn.policies import DQNPolicy

from simulator import engine
from simulator.demand import DemandModel
from simulator.files import write_at_once, write_json
from simulator.planning import Goals
from simulator.settings import build
from simulator.simulation import Fleet, Simulation
from simulator.strategies import Planner, SimpleRule, Strategy, planned_changes, stops_of

ALGORITHMS = {'PPO': PPO, 'A2C': A2C, 'DQN': DQN}
WAIT_MINUTES = 15
REWARD_SCALE = 0.2
TRAINING_DAYS = 7                # simulated days in one episode

TOURS = 12                       # tours to choose from in the first approach
TOUR_FEATURES = 13
STATIONS = 12                    # stations of each kind to choose from in the second one
STATION_FEATURES = 9
LOAD_PARTS = (0, 0.25, 0.5, 0.75, 1)
SITUATION_FEATURES = 13


class TourChoice:
    """Actions and observations of the approach with tours."""

    actions = spaces.Discrete(TOURS + 1)  # the last one: wait
    size = SITUATION_FEATURES + TOURS * TOUR_FEATURES

    def look(self, planner, simulation, truck, situation):
        """Remember the tours for the truck and describe them."""
        self.tours = tours = planner.tours(simulation, truck, TOURS)
        described = np.zeros((TOURS, TOUR_FEATURES), dtype=np.float32)
        if len(tours):
            trucks = simulation.trucks
            _, demand, returns, hour = planner.value.at(simulation.now)
            source, destination = tours[:, 4].astype(np.int64), tours[:, 6].astype(np.int64)
            stops = (tours[:, 6::2] >= 0).sum(axis=1)
            final = tours[np.arange(len(tours)), 4 + 2 * stops].astype(np.int64)
            bikes = simulation.state.bikes + planned_changes(simulation)
            full = np.argsort(-(bikes - 0.5 * demand[hour]))[:15]
            described[:len(tours)] = np.column_stack([
                np.ones(len(tours)), tours[:, 0] / max(tours[0, 0], 1e-9), tours[:, 1] / 10, tours[:, 2] / 60,
                tours[:, 3] / 10, tours[:, 5] / simulation.fleet.capacity,
                trucks.drive_minutes[trucks.place[truck], source] / 30, stops / 2, bikes[source] / 20,
                bikes[destination] / 10, demand[hour, destination] / 5, returns[hour, destination] / 5,
                # Driving time from the end of the tour to a station with many bikes
                trucks.drive_minutes[final][:, full].min(axis=1) / 30
            ])
        return np.concatenate([situation, described.ravel()]).astype(np.float32)

    def stops(self, action):
        """Stops for the action, or None to wait."""
        return stops_of(self.tours[action]) if action < len(self.tours) else None


class StationChoice:
    """Actions and observations of the approach with stations."""

    actions = spaces.MultiDiscrete([STATIONS, STATIONS, len(LOAD_PARTS)])
    size = SITUATION_FEATURES + 2 * STATIONS * STATION_FEATURES

    def look(self, planner, simulation, truck, situation):
        trucks = simulation.trucks
        self.simulation = simulation
        _, demand, returns, hour = planner.value.at(simulation.now)
        ahead = slice(hour, hour + 3)
        bikes = simulation.state.bikes + planned_changes(simulation)
        soon = bikes + returns[ahead].sum(axis=0) - demand[ahead].sum(axis=0)
        # Many bikes now and later; few bikes for the number of people who come
        self.sources = np.argsort(-np.minimum(bikes, soon), kind='stable')[:STATIONS]
        self.destinations = np.argsort(np.minimum(bikes, soon) - 5, kind='stable')[:STATIONS]

        def describe(stations, others):
            return np.column_stack([
                bikes[stations] / 20, soon[stations] / 20, demand[hour, stations] / 5, returns[hour, stations] / 5,
                demand[ahead][:, stations].sum(axis=0) / 15, simulation.dataset.racks[stations] / 20,
                trucks.drive_minutes[trucks.place[truck], stations] / 30,
                trucks.drive_minutes[np.ix_(stations, others)].min(axis=1) / 30,
                trucks.drive_minutes[np.ix_(stations, others)].mean(axis=1) / 30
            ])

        return np.concatenate([
            situation, describe(self.sources, self.destinations).ravel(),
            describe(self.destinations, self.sources).ravel()
        ]).astype(np.float32)

    def stops(self, action):
        source, destination = self.sources[action[0]], self.destinations[action[1]]
        possible = min(self.simulation.fleet.capacity, self.simulation.state.bikes[source])
        load = int(possible * LOAD_PARTS[action[2]])
        return [(source, load), (destination, -load)] if load > 0 and source != destination else None


CHOICES = {'tours': TourChoice, 'stations': StationChoice}


class Observer:
    """Prepares what the agent sees in each decision, with numbers of similar size."""

    def __init__(self, approach, model, goals=Goals()):
        self.planner = Planner(model, goals)
        self.choice = CHOICES[approach]()

    def prepare(self, simulation):
        self.planner.prepare(simulation)
        hours = simulation.start + np.arange(simulation.minutes // 60 + 25) * 60
        self.hour, self.is_free = simulation.dataset.hour_and_day_type(hours)
        self.intensity = self.planner.model.predicted_intensity(hours // 60)

    def look(self, simulation, truck):
        fleet, hour = simulation.fleet, simulation.now // 60
        angle = 2 * np.pi * (self.hour[hour] + simulation.now % 60 / 60) / 24
        situation = np.array([
            1, np.sin(angle), np.cos(angle), self.is_free[hour], (fleet.shift[1] - self.hour[hour]) / 24,
            self.intensity[hour], self.intensity[hour + 3], (simulation.state.bikes == 0).mean() * 5,
            (simulation.trucks.status > 0).mean(), fleet.trucks / 10, fleet.capacity / 20, fleet.stop_minutes / 20,
            (simulation.state.bikes < 3).mean() * 2
        ])
        return self.choice.look(self.planner, simulation, truck, situation)

    def expected_loss(self, simulation):
        """What the system is expected to lose from now on, if trucks only finish their present tours."""
        value, _, _, hour = self.planner.value.at(simulation.now)
        bikes = np.clip(simulation.state.bikes + planned_changes(simulation), 0, value.shape[2] - 1)
        return float(value[hour, np.arange(len(bikes)), bikes].sum())


class TruckEnv(gym.Env):
    """A few days of work of a whole fleet. Every step is one decision for one truck.

    Days, demand and the fleet are drawn at random.

    fleet: a Fleet, or a function that draws one from a random generator, to learn to work with any fleet
    periods: pairs of local dates, the first and the last day; days are drawn from them
    reward: 'lost': minus the trips lost since the last decision, and minus the costs;
            'expected': also the change in the losses expected later, so that a good tour is rewarded at once. What
            is best stays the same, but it is much easier to learn
    """

    metadata = {'render_modes': []}

    def __init__(self, dataset, model, fleet, periods, approach='tours', reward='expected', goals=Goals(),
                 days=TRAINING_DAYS, seed=0):
        super().__init__()
        self.dataset, self.model = dataset, model
        self.draw_fleet = fleet if callable(fleet) else lambda generator: fleet
        self.reward, self.goals, self.minutes = reward, goals, days * 1440
        self.first_days = np.concatenate([
            np.arange(dataset.minute(first), dataset.minute(last) + 1440 - self.minutes + 1, 1440)
            for first, last in periods
        ])
        if len(self.first_days) == 0:
            raise ValueError(f"The training needs periods of at least {days} days")
        self.observer = Observer(approach, model, goals)
        self.action_space = self.observer.choice.actions
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.observer.choice.size,), dtype=np.float32)
        self._first_seed = seed

    def reset(self, *, seed=None, options=None):
        if seed is None and self._first_seed is not None:
            seed = self._first_seed
        self._first_seed = None
        super().reset(seed=seed)
        draw = self.np_random
        start = int(draw.choice(self.first_days))
        demand = self.model.generate(start, start + self.minutes, int(draw.integers(2 ** 31)))
        self.simulation = Simulation(
            self.dataset, demand, start, self.minutes, fleet=self.draw_fleet(draw), seed=int(draw.integers(2 ** 31))
        )
        self.observer.prepare(self.simulation)
        self.truck = self.simulation.advance()
        self.before = self._account()
        return self.observer.look(self.simulation, self.truck), {}

    def _account(self):
        """Time, trips lost so far, kilometres and bikes so far, and the losses expected later."""
        state, trucks = self.simulation.state, self.simulation.trucks
        outcome = state.outcome[:state.counters[engine.REQUEST]]
        lost = ((outcome == engine.NO_BIKE) | (outcome == engine.NO_WORKING_BIKE)).sum()
        log = state.truck_log[:state.counters[engine.TRUCK_LOG]]
        expected = self.observer.expected_loss(self.simulation) if self.reward == 'expected' else 0.0
        return self.simulation.now, lost * self.goals.trip_value, (
            log[:, 7].sum() * self.goals.km_cost + np.maximum(log[:, 5], 0).sum() * self.goals.bike_cost
        ), expected

    def step(self, action):
        stops = self.observer.choice.stops(action)
        if stops is None:
            self.simulation.wait(self.truck, WAIT_MINUTES)
        else:
            self.simulation.send(self.truck, stops)
        self.truck = self.simulation.advance()

        then, lost, cost, expected = self.before
        self.before = now, lost_now, cost_now, expected_now = self._account()
        fade = np.exp(-(now - then) / 60 / self.observer.planner.value.memory_hours)
        reward = expected - fade * expected_now - (lost_now - lost) - (cost_now - cost)
        done = self.truck is None
        observation = np.zeros(self.observation_space.shape, np.float32) if done else \
            self.observer.look(self.simulation, self.truck)
        return observation, float(reward) * REWARD_SCALE, False, done, {}


def any_fleet(generator):
    """A random fleet: from one truck to ten, small vans and large ones, fast and slow work."""
    return Fleet(
        trucks=int(generator.integers(1, 11)), capacity=int(generator.choice([10, 15, 20])),
        stop_minutes=float(generator.uniform(2, 22)), shift=(0, 24) if generator.random() < 0.3 else (5, 23)
    )


class Agent(Strategy):
    """A trained agent as a strategy."""

    name = 'Agent'

    def __init__(self, network, approach, model, goals=Goals()):
        self.network = network  # an algorithm of SB3 or its policy
        self.observer = Observer(approach, model, goals)

    def prepare(self, simulation):
        self.observer.prepare(simulation)

    def decide(self, simulation, truck):
        action, _ = self.network.predict(self.observer.look(simulation, truck), deterministic=True)
        return self.observer.choice.stops(action) or WAIT_MINUTES


def _network(inputs, outputs, width, start_at_zero=True):
    layers = torch.nn.Sequential(
        torch.nn.Linear(inputs, width), torch.nn.Tanh(), torch.nn.Linear(width, width), torch.nn.Tanh(),
        torch.nn.Linear(width, outputs)
    )
    if start_at_zero:
        torch.nn.init.zeros_(layers[-1].weight)
        torch.nn.init.zeros_(layers[-1].bias)
    return layers


class Scorer(torch.nn.Module):
    """Small networks that score every tour or station, so what is learned about one works for all of them."""

    def __init__(self, approach, width=64):
        super().__init__()
        self.approach, self.latent_dim_vf = approach, width
        if approach == 'tours':
            self.items, self.features, self.groups = TOURS, TOUR_FEATURES, 1
            self.latent_dim_pi = TOURS + 1
            self.other = _network(SITUATION_FEATURES, 1, width)
            # At the start the agent prefers what the planner prefers
            self.trust = torch.nn.Parameter(torch.tensor(6.0))
        else:
            self.items, self.features, self.groups = STATIONS, STATION_FEATURES, 2
            self.latent_dim_pi = 2 * STATIONS + len(LOAD_PARTS)
            self.other = _network(SITUATION_FEATURES, len(LOAD_PARTS), width)
        self.scores = torch.nn.ModuleList(
            _network(SITUATION_FEATURES + self.features, 1, width) for _ in range(self.groups)
        )
        self.value = torch.nn.ModuleList(
            _network(SITUATION_FEATURES + self.features, width, width, start_at_zero=False) for _ in range(self.groups)
        )

    def split(self, observation):
        situation = observation[:, :SITUATION_FEATURES]
        items = observation[:, SITUATION_FEATURES:].reshape(-1, self.groups, self.items, self.features)
        everywhere = situation[:, None, None].expand(-1, self.groups, self.items, -1)
        return situation, items, torch.cat([everywhere, items], dim=3)

    def forward(self, observation):
        return self.forward_actor(observation), self.forward_critic(observation)

    def forward_actor(self, observation):
        situation, items, described = self.split(observation)
        scores = torch.cat([score(described[:, group]).squeeze(2) for group, score in enumerate(self.scores)], dim=1)
        other = self.other(situation)
        if self.approach == 'tours':
            exists = items[:, 0, :, 0] > 0.5
            scores = (scores + self.trust * items[:, 0, :, 1]).masked_fill(~exists, -1e6)
            other = other + 0.5 * self.trust  # waiting starts like a tour half as good as the best one
        return torch.cat([scores, other], dim=1)

    def forward_critic(self, observation):
        described = self.split(observation)[2]
        return torch.tanh(sum(value(described[:, group]).mean(dim=1) for group, value in enumerate(self.value)))


class ScorerPolicy(ActorCriticPolicy):
    """Actor and critic for PPO and A2C, built on Scorer."""

    def __init__(self, *args, approach='tours', ortho_init=False, **options):
        # The usual start of SB3 (ortho_init) would replace the zeros with which the scores start here
        self.approach = approach
        super().__init__(*args, ortho_init=ortho_init, **options)

    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), 'approach': self.approach}

    def _build_mlp_extractor(self):
        self.mlp_extractor = Scorer(self.approach)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = torch.nn.Identity()  # the scorer already gives one number per action
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


@dataclass(frozen=True)
class Training:
    """Everything that can be chosen for a training."""

    approach: str = 'tours'             # 'tours' or 'stations'
    reward: str = 'expected'            # 'expected' or 'lost'
    algorithm: str = 'PPO'              # 'PPO', 'A2C', or 'DQN' (only with tours)
    policy: str = 'scorer'              # 'scorer' or 'mlp', a plain network
    steps: int = 500_000                # decisions of trucks, in all simulations together
    learning_rate: float = 3e-4         # falls linearly to zero
    gamma: float = 0.98
    n_envs: int = 8
    seed: int = 1
    fleet: Fleet = None                 # None: a random fleet in every episode, so the agent can work with any
    goals: Goals = Goals()
    periods: tuple = (('2023-05-15', '2023-09-10'),)  # first and last days; the training draws its days from them
    test_start: str = '2023-09-11'      # neither the agent nor the demand model sees the days of the test before it
    test_days: int = 7

    def __post_init__(self):
        for name, options in (('approach', CHOICES), ('reward', ('expected', 'lost')), ('algorithm', ALGORITHMS),
                              ('policy', ('scorer', 'mlp'))):
            if getattr(self, name) not in options:
                raise ValueError(f"{name} must be one of: {', '.join(options)}")
        if self.algorithm == 'DQN' and (self.approach != 'tours' or self.policy != 'mlp'):
            raise ValueError("DQN works only with tours and the 'mlp' policy")
        if not 0 < self.gamma <= 1 or self.learning_rate <= 0 or self.steps < 1 or not 1 <= self.n_envs <= 64:
            raise ValueError("gamma must be in (0, 1], the learning rate and steps positive, n_envs from 1 to 64")
        if not self.periods or not 1 <= self.test_days <= 60:
            raise ValueError("The training needs at least one period and a test of 1 to 60 days")
        test = pd.Timestamp(self.test_start), pd.Timestamp(self.test_start) + pd.Timedelta(days=self.test_days - 1)
        for first, last in self.periods:
            if pd.Timestamp(first) > pd.Timestamp(last):
                raise ValueError(f"The period {first} - {last} ends before it starts")
            if pd.Timestamp(first) <= test[1] and test[0] <= pd.Timestamp(last):
                raise ValueError("The days of the test must not be used for the training")


def _network_of(training):
    """Class and options of the network."""
    if training.policy == 'scorer':
        return ScorerPolicy, {'approach': training.approach}
    return DQNPolicy if training.algorithm == 'DQN' else ActorCriticPolicy, {'net_arch': [256, 128]}


def create_algorithm(training, env):
    """The algorithm with settings that suit decisions of trucks."""
    options = dict(
        learning_rate=lambda remaining: training.learning_rate * remaining, gamma=training.gamma, seed=training.seed,
        device='cpu'
    )
    if training.algorithm == 'PPO':
        batches = max(1, training.n_envs // 2)
        options.update(
            n_steps=512, batch_size=512 * training.n_envs // batches, n_epochs=8, gae_lambda=0.9, ent_coef=0.002
        )
    elif training.algorithm == 'A2C':
        options.update(n_steps=32, gae_lambda=0.9, ent_coef=0.002)
    else:
        options.update(buffer_size=200_000, learning_starts=5_000, train_freq=8, exploration_fraction=0.3)
    policy, policy_options = _network_of(training)
    return ALGORITHMS[training.algorithm](policy, env, policy_kwargs=policy_options, **options)


class _Progress(BaseCallback):
    """Checks the agent from time to time. Stops the training when check() returns False."""

    def __init__(self, check, parts):
        super().__init__()
        self.check, self.parts = check, parts

    def _on_training_start(self):
        self.tests, self.total = 0, self.locals['total_timesteps']

    def _on_step(self):
        if self.tests == self.parts or self.num_timesteps < (self.tests + 1) * self.total / self.parts:
            return True
        self.tests += 1
        return self.check(self.num_timesteps, self.model) is not False


def train(dataset, training, report=None, parts=20):
    """Train an agent and return the algorithm.

    report(steps, results, algorithm) is called `parts` times during the training with the share of people served in the
    days of the test by the 'agent', by the 'planner' and by the 'rule', always with the same demand. The training stops
    when it returns False.
    """
    start, minutes = dataset.minute(training.test_start), training.test_days * 1440
    model = DemandModel(dataset, exclude=(start, start + minutes))
    demand = model.generate(start, start + minutes, seed=12345)
    fleet = training.fleet or Fleet(trucks=5)

    def served(strategy):
        return Simulation(dataset, demand, start, minutes, fleet=fleet).run(strategy).summary()['served_share']

    others = {'planner': served(Planner(model, training.goals)), 'rule': served(SimpleRule())}

    def check(steps, algorithm):
        if report is None:
            return True
        results = {'agent': served(Agent(algorithm, training.approach, model, training.goals)), **others}
        return report(steps, results, algorithm)

    def create(number):
        def environment():
            torch.set_num_threads(1)
            if parallel:
                _end_with_parent()
            return Monitor(TruckEnv(
                dataset, model, training.fleet or any_fleet, training.periods, training.approach, training.reward,
                training.goals, seed=training.seed * 1000 + number
            ))
        return environment

    # Processes share the data only where they can be copied; elsewhere the simulations run one after another
    parallel = training.n_envs > 1 and (os.cpu_count() or 1) > 1 and 'fork' in multiprocessing.get_all_start_methods()
    environments = [create(number) for number in range(training.n_envs)]
    env = SubprocVecEnv(environments, start_method='fork') if parallel else DummyVecEnv(environments)
    try:
        algorithm = create_algorithm(training, env)
        algorithm.learn(training.steps, callback=_Progress(check, parts))
    finally:
        env.close()
    return algorithm


def _end_with_parent():
    """End this process soon after the one that started it, also when that one was killed."""
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def save_agent(algorithm, training, path, **details):
    """Write the weights of the network to `path`.pt and the settings with any details to `path`.json.

    Only numbers are saved, no Python objects, so an agent of somebody else is safe to open and does not depend on
    the versions of the libraries.
    """
    weights = io.BytesIO()
    torch.save(algorithm.policy.state_dict(), weights)
    write_at_once(f'{path}.pt', weights.getvalue())
    write_json(f'{path}.json', {**details, 'training': training_to_dict(training)})


def load_agent(path, model, goals=None):
    """The agent saved in `path`.pt as a strategy. By default with the goals from its training."""
    with open(f'{path}.json', encoding='utf-8') as file:
        training = training_from_dict(json.load(file)['training'])
    choice = CHOICES[training.approach]
    network, options = _network_of(training)
    seen = spaces.Box(-np.inf, np.inf, (choice.size,), dtype=np.float32)
    policy = network(seen, choice.actions, lambda _: 0.0, **options)
    policy.load_state_dict(torch.load(f'{path}.pt', map_location='cpu', weights_only=True))
    policy.set_training_mode(False)
    return Agent(policy, training.approach, model, goals or training.goals)


def training_to_dict(training):
    """Plain data for a JSON file; training_from_dict() gives the same settings back."""
    data = asdict(training)
    if data['fleet']:
        data['fleet'] = {name: value for name, value in data['fleet'].items() if value not in (np.inf, None)}
    return json.loads(json.dumps(data))


def training_from_dict(values):
    """Settings of a training from plain data. Unknown names are errors."""
    values = dict(values)
    for name, kind in (('fleet', Fleet), ('goals', Goals)):
        if values.get(name) is not None:
            values[name] = build(kind, values[name], name)
    if values.get('periods') is not None:
        values['periods'] = tuple(tuple(period) for period in values['periods'])
    return build(Training, values, 'the training')
