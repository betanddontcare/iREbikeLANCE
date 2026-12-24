"""
Scenarios: questions such as "what if there were more trucks, a new station or a rainy week", with an answer that
shows how certain it is.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import pandas as pd

from simulator.dataset import distances_km
from simulator.demand import Demand, DemandModel, recorded_demand
from simulator.own import explain, list_own, load_own
from simulator.planning import Goals
from simulator.settings import build
from simulator.simulation import NO_FLEET, Fleet, Simulation, Walking
from simulator.strategies import Planner, RandomMoves, SimpleRule

STRATEGIES = ('none', 'operator', 'random', 'rule', 'planner', 'agent')
LONGEST_DAYS = 200
FARTHEST_KM = 10    # from a new station to the nearest existing one


@dataclass(frozen=True)
class NewStation:
    """A station that does not exist yet.

    Its demand follows from the neighbours: people who live between two stations divide between them, and `demand`
    scales the result when you expect more or fewer of them.
    """
    lat: float
    lon: float
    name: str = 'New station'
    racks: int = 12
    bikes: int = 5
    demand: float = 1.0


@dataclass(frozen=True)
class Event:
    """Many people come to one station by bike before the event and leave after it."""
    station: str            # name or identifier
    start: str              # local time, e.g. '2023-06-24 20:00'
    end: str
    visitors: int = 200


@dataclass(frozen=True)
class Weather:
    """Weather other than recorded: like on another day, or warmer, colder and more rainy."""
    like: str = None            # local date whose weather repeats every day
    temperature: float = 0.0    # added to every hour, degrees Celsius
    rain: float = 0.0           # added to every hour, mm


@dataclass(frozen=True)
class Scenario:
    """Everything that can be changed in a simulated system."""
    name: str = 'Scenario'
    start: str = '2023-06-12'               # local date
    days: int = 14
    demand: str = 'generated'               # 'generated': random days with all demand; 'recorded': recorded trips only
    demand_scale: float = 1.0
    weather: Weather = None
    closed: tuple = ()                      # names or identifiers of stations
    added: tuple = ()                       # NewStation
    events: tuple = ()                      # Event
    bikes_scale: float = 1.0                # number of bikes in the system
    rack_limit: float = None                # see simulation.Simulation
    walking: Walking = Walking()
    strategy: str = 'planner'               # one of STRATEGIES or the name of a file in own_strategies
    agent: str = None                       # name of the trained agent for the strategy 'agent'
    fleet: Fleet = Fleet(trucks=5)
    goals: Goals = Goals()                  # for the planner and own strategies

    def __post_init__(self):
        if self.demand not in ('generated', 'recorded'):
            raise ValueError("demand must be 'generated' or 'recorded'")
        if self.strategy not in STRATEGIES and self.strategy not in (own := list_own()):
            raise ValueError(f"strategy must be one of: {', '.join((*STRATEGIES, *own))}")
        if self.strategy == 'agent' and not self.agent:
            raise ValueError("The strategy 'agent' needs the name of a trained agent")
        if not 1 <= self.days <= LONGEST_DAYS:
            raise ValueError(f"days must be from 1 to {LONGEST_DAYS}")
        if not 0 <= self.demand_scale <= 10 or not 0.1 <= self.bikes_scale <= 10:
            raise ValueError("demand_scale must be from 0 to 10 and bikes_scale from 0.1 to 10")
        if self.demand == 'recorded' and (self.demand_scale != 1 or self.weather or self.added or self.events):
            raise ValueError("Recorded trips cannot change with the demand, the weather, new stations or events; "
                             "use demand 'generated'")
        fleet = self.fleet
        if not 0 <= fleet.trucks <= 100 or not 1 <= fleet.capacity <= 100 or fleet.speed_kmh <= 0:
            raise ValueError("A fleet has 0-100 trucks for 1-100 bikes each and a speed above zero")
        if min(fleet.stop_minutes, fleet.bike_minutes) < 0 or not all(0 <= hour <= 24 for hour in fleet.shift):
            raise ValueError("Working times must not be negative and the shift must be given in hours from 0 to 24")

    @classmethod
    def from_dict(cls, values):
        """Build a scenario from plain data, for example from a JSON file. Unknown names are errors."""
        parts = {'weather': Weather, 'walking': Walking, 'fleet': Fleet, 'goals': Goals}
        lists = {'added': NewStation, 'events': Event}

        values = dict(values) if isinstance(values, dict) else values
        for name, kind in parts.items():
            if isinstance(values, dict) and values.get(name) is not None:
                values[name] = build(kind, values[name], name)
        for name, kind in lists.items():
            if isinstance(values, dict) and name in values:
                values[name] = tuple(build(kind, item, name) for item in values[name])
        return build(cls, values, 'the scenario')

    def to_dict(self):
        """Plain data for a JSON file; from_dict() gives the same scenario back."""
        data = asdict(self)
        for name in ('max_km', 'max_hours'):
            if np.isinf(data['fleet'][name]):
                del data['fleet'][name]
        return json.loads(json.dumps(data))


def period_of(dataset, scenario):
    """First minute and number of minutes of the scenario. ValueError when there are no data for them."""
    start, minutes = dataset.minute(scenario.start), scenario.days * 1440
    if start < dataset.reading_minutes[0] or start + minutes > dataset.end:
        first, last = dataset.local_time([dataset.reading_minutes[0], dataset.end]).strftime('%Y-%m-%d')
        raise ValueError(f"The data cover {first} - {last}")
    return start, minutes


def station_number(dataset, name):
    """Number of the station with the given name or identifier."""
    for values in (dataset.station_names, dataset.station_ids.astype(str)):
        found = np.nonzero(values == str(name))[0]
        if len(found):
            return int(found[0])
    raise ValueError(f"There is no station '{name}'")


def check(dataset, scenario):
    """Explain, as ValueError, why the scenario cannot be simulated with these data. Quick."""
    start, minutes = period_of(dataset, scenario)
    if len({station_number(dataset, name) for name in scenario.closed}) >= dataset.n_stations:
        raise ValueError("At least one station must stay open")
    for station in scenario.added:
        away = distances_km(np.append(dataset.lat, station.lat), np.append(dataset.lon, station.lon))[-1, :-1].min()
        if not away < FARTHEST_KM:
            raise ValueError(f"'{station.name}' would be {away:.0f} km from the nearest station; "
                             f"the demand can be estimated only up to {FARTHEST_KM} km")
        if not 0 <= station.bikes <= 1000 or not 0 <= station.racks <= 1000 or not 0 <= station.demand <= 100:
            raise ValueError("A new station has 0-1000 bikes and racks and the demand of 0-100 usual ones")
    for event in scenario.events:
        station_number(dataset, event.station)
        first, last = dataset.minute(event.start), dataset.minute(event.end)
        if not start <= first <= last <= start + minutes:
            raise ValueError(f"The event at '{event.station}' must start and end in the simulated days")
        if not 0 <= event.visitors <= 100_000:
            raise ValueError("An event has 0-100,000 visitors")
    if (scenario.weather or scenario.goals.weather_factors) and not dataset.weather:
        raise ValueError("These data have no weather")
    if scenario.weather:
        if scenario.weather.like:
            hour = dataset.minute(scenario.weather.like) // 60
            if hour < 0 or hour + 24 > len(dataset.weather['temperature']):
                raise ValueError(f"There is no weather for {scenario.weather.like}")
    if scenario.strategy == 'agent':
        from simulator.agents import check_trained
        check_trained(scenario.agent)


def default_scenario(dataset, name='My scenario'):
    """A scenario that suits the data: two weeks, where there are so many days."""
    racks_only = {'rack_limit': 1.0} if dataset.notes.get('bikes_only_in_racks') else {}
    scenario = Scenario(name=name, **racks_only)
    try:
        period_of(dataset, scenario)
        return scenario
    except ValueError:
        pass
    # Other data than from Warsaw: from the Monday closest to the middle
    first_day = dataset.local_time(int(dataset.reading_minutes[0])).ceil('D')
    whole_days = (dataset.local_time(dataset.end) - first_day).days
    if whole_days < 1:
        raise ValueError("The data have no whole day")
    days = min(scenario.days, whole_days)
    middle = first_day + pd.Timedelta(days=(whole_days - days) // 2)
    monday = middle - pd.Timedelta(days=middle.dayofweek)
    start = monday if monday >= first_day else middle
    return replace(scenario, start=start.strftime('%Y-%m-%d'), days=days)


class ChangedModel:
    """A demand model for a system with other stations or weather, with everything that strategies need."""

    def __init__(self, model, dataset, rate, returns, recorded_rate):
        self.model, self.dataset = model, dataset
        self.rate, self.returns, self.recorded_rate = rate, returns, recorded_rate
        self.usable, self.cell = model.usable, model.cell

    def predicted_intensity(self, hours, weather_dataset=None):
        return self.model.predicted_intensity(hours, self.dataset)


class World:
    """A system changed by a scenario, ready to be simulated many times with random demand."""

    def __init__(self, dataset, model, scenario):
        self.scenario, self.original, self.model = scenario, dataset, model
        check(dataset, scenario)
        self.start, self.minutes = period_of(dataset, scenario)
        self.hours = np.arange(self.start // 60, (self.start + self.minutes - 1) // 60 + 1)
        self.closed = np.array([station_number(dataset, name) for name in scenario.closed], dtype=np.int64)
        self.dataset = self._change_dataset()
        self._change_demand()
        self.bikes = self._initial_bikes()

    def _change_dataset(self):
        data, added = self.original, self.scenario.added
        changes = {'weather': self._weather()} if self.scenario.weather else {}
        if added:
            def extend(values, new):
                return np.concatenate([values, np.array(new).astype(values.dtype)])

            n_new = len(added)
            changes.update(
                station_ids=extend(data.station_ids, data.station_ids.max() + 1 + np.arange(n_new)),
                station_names=np.concatenate([data.station_names, [station.name for station in added]]),
                lat=extend(data.lat, [station.lat for station in added]),
                lon=extend(data.lon, [station.lon for station in added]),
                racks=extend(data.racks, [station.racks for station in added]),
                reading_bikes=np.pad(data.reading_bikes, ((0, 0), (0, n_new))),
                features={name: np.concatenate([values, np.full(n_new, np.nan, values.dtype)])
                          for name, values in data.features.items()}
            )
        if not changes:
            return data
        changed = replace(data, **changes)
        changed.__dict__['other_changes'] = data.other_changes  # does not depend on new stations
        return changed

    def _weather(self):
        data, change = self.original, self.scenario.weather
        weather = {name: values.copy() for name, values in data.weather.items()}
        if change.like:
            hour_of_day = (self.hours - self.hours[0]) % 24
            source = data.minute(change.like) // 60 + hour_of_day
            for values in weather.values():
                values[self.hours] = values[source]
        weather['condition'] = weather['condition'].astype('U60')
        weather['temperature'][self.hours] += change.temperature
        weather['rain'][self.hours] += change.rain
        if change.rain > 0:
            weather['condition'][self.hours] = 'Moderate rain' if change.rain < 4 else 'Heavy rain'
        return weather

    def _change_demand(self):
        """How the demand divides between old and new stations, and how strong it is in every hour."""
        model, scenario, data = self.model, self.scenario, self.original
        n_old, added = data.n_stations, scenario.added
        # moves[k, i]: share of the users of station i who choose the new station k
        self.moves = np.zeros((len(added), n_old))
        self.new_demand = np.zeros((len(added), n_old))
        for number, station in enumerate(added):
            points = distances_km(np.append(data.lat, station.lat), np.append(data.lon, station.lon))[-1, :-1]
            near = np.exp(-points / Walking().scale_km)
            self.moves[number] = 0.5 * near * station.demand
            # Where no station is near, some people start to use bikes: as many as at an average neighbour
            weights = np.exp(-points / 1.0)
            uncovered = max(0.0, 1 - near.max())
            self.new_demand[number] = weights / weights.sum() * uncovered * station.demand
        overload = np.maximum(self.moves.sum(axis=0), 1e-9)
        self.moves *= np.minimum(1, 0.8 / overload)

        def spread(rate):
            stay = rate * (1 - self.moves.sum(axis=0))
            new = rate @ (self.moves + self.new_demand).T
            changed = np.hstack([stay, new]) * scenario.demand_scale
            changed[:, self.closed] = 0
            return changed

        self.changed_model = ChangedModel(
            model, self.dataset, spread(model.rate), spread(model.returns), spread(model.recorded_rate)
        )
        self.intensity = model.intensity[self.hours]
        if scenario.weather:
            usual = model.predicted_intensity(self.hours)
            self.intensity = self.intensity * model.predicted_intensity(self.hours, self.dataset) / usual

    def _initial_bikes(self):
        data, scenario = self.dataset, self.scenario
        bikes = data.bikes_at(self.start)
        for number, station in enumerate(scenario.added):
            bikes[self.original.n_stations + number] = station.bikes
        # Bikes from closed stations go to the nearest open ones
        open_ = np.ones(len(bikes), dtype=bool)
        open_[self.closed] = False
        self.instead = np.arange(len(bikes))
        for station in self.closed:
            self.instead[station] = np.argmin(np.where(open_, data.distance_km[station], np.inf))
            bikes[self.instead[station]] += bikes[station]
            bikes[station] = 0
        if scenario.bikes_scale != 1:
            draw = np.random.default_rng(0)
            total = int(round(bikes.sum() * scenario.bikes_scale))
            if total < bikes.sum():
                bikes = draw.multivariate_hypergeometric(bikes, total)
            else:  # additional bikes go where people need them
                weights = self.changed_model.rate.mean(axis=0) * open_
                bikes = bikes + draw.multinomial(total - bikes.sum(), weights / weights.sum())
        return bikes

    def draw_demand(self, seed):
        """Requests for one run of the scenario."""
        scenario, end = self.scenario, self.start + self.minutes
        if scenario.demand == 'recorded':
            return recorded_demand(self.original, self.start, end)
        demand = self.model.generate(self.start, end, seed, scale=scenario.demand_scale, intensity=self.intensity)
        draw = np.random.default_rng([seed, 1])
        n_old = self.original.n_stations
        parts = [np.column_stack([demand.origin, demand.destination, demand.start, demand.duration])]
        for number in range(len(scenario.added)):
            new = n_old + number
            # Some users of the neighbours start or finish at the new station, and some new people come
            for column in (0, 1):
                old = parts[0][:, column] < n_old
                share = np.where(old, self.moves[number][np.minimum(parts[0][:, column], n_old - 1)], 0)
                parts[0][draw.random(len(share)) < share, column] = new
            for column in (0, 1):
                share = self.new_demand[number][np.minimum(parts[0][:, column], n_old - 1)]
                share = np.where(parts[0][:, column] < n_old, share, 0)
                copies = np.repeat(parts[0], (share + draw.random(len(share))).astype(np.int64), axis=0)
                copies[:, column] = new
                parts.append(copies)
        parts += [self._visitors(event, draw) for event in scenario.events]
        rows = np.concatenate(parts)
        rows = rows[np.argsort(rows[:, 2], kind='stable')]
        return Demand(*rows.T, usable=demand.usable, source='generated')

    def _visitors(self, event, draw):
        """People who ride to an event and back. Their other stations come from recorded trips."""
        data, station = self.original, station_number(self.original, event.station)
        start, end = data.minute(event.start) - self.start, data.minute(event.end) - self.start
        rows = []
        for column, moments in (
            (1, start - draw.integers(10, 121, event.visitors)), (0, end + draw.integers(0, 61, event.visitors))
        ):
            known = np.nonzero((data.trip_to if column else data.trip_from) == station)[0]
            known = known[~data.trip_relocated[known]]
            if len(known) == 0:
                continue
            trips = draw.choice(known, event.visitors)
            rows.append(np.column_stack([
                data.trip_from[trips], data.trip_to[trips], moments, np.minimum(data.trip_end - data.trip_start, 90)[trips]
            ]))
        rows = np.concatenate(rows) if rows else np.zeros((0, 4), dtype=np.int64)
        return rows[(rows[:, 2] >= 0) & (rows[:, 2] < self.minutes)]

    def simulation(self, seed):
        """One run of the scenario, before its start."""
        scenario = self.scenario
        working = scenario.strategy not in ('none', 'operator')
        simulation = Simulation(
            self.dataset, self.draw_demand(seed), self.start, self.minutes, operator=scenario.strategy == 'operator',
            fleet=scenario.fleet if working else NO_FLEET,
            walking=scenario.walking if scenario.demand == 'generated' else None,
            rack_limit=scenario.rack_limit, bikes=self.bikes, seed=seed
        )
        if len(self.closed):
            simulation.world.most_bikes[self.closed] = 0
            for column, records in ((1, simulation.background.back), (3, simulation.background.moves)):
                records[:, column] = self.instead[records[:, column]]
        return simulation

    def strategy(self, seed):
        """The strategy of the scenario."""
        scenario = self.scenario
        if scenario.strategy in ('none', 'operator'):
            return None
        if scenario.strategy == 'random':
            return RandomMoves(seed)
        if scenario.strategy == 'rule':
            return SimpleRule()
        if scenario.strategy == 'planner':
            return Planner(self.changed_model, scenario.goals)
        if scenario.strategy == 'agent':
            from simulator.agents import load  # only when needed, because it takes a few seconds
            return load(scenario.agent, self.changed_model)  # with the goals from its training
        return load_own(scenario.strategy, self.changed_model, scenario.goals, seed)

    def run(self, seed=0):
        strategy = self.strategy(seed)
        try:
            return self.simulation(seed).run(strategy)
        except Exception as error:
            if self.scenario.strategy in STRATEGIES:
                raise
            raise ValueError(explain(self.scenario.strategy, error)) from error


# Quantiles of Student's t distribution for 95% confidence intervals, by the number of runs minus one
T_95 = (np.nan, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13)


def mean_and_margin(values):
    """Mean of several runs and the half-width of its 95% confidence interval (None for a single run)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), None
    quantile = T_95[len(values) - 1] if len(values) <= len(T_95) else 1.96
    return float(values.mean()), float(quantile * values.std(ddof=1) / np.sqrt(len(values)))


def costs_a_day(scenario, summary):
    """What the trucks cost: drivers are paid for the whole shift, whether they work or wait."""
    fleet = scenario.fleet
    if scenario.strategy in ('none', 'operator'):
        return 0.0
    first, last = fleet.shift
    hours = ((last - first) % 24 or 24) if fleet.trucks else 0
    return fleet.trucks * hours * fleet.hour_cost + summary['truck_km_a_day'] * fleet.km_cost


class Laboratory:
    """Runs scenarios on one data set and compares them.

    Every scenario is simulated several times with random demand. The demand depends only on the number of the run, so
    two scenarios meet the same people and even small differences between them can be measured.
    """

    def __init__(self, dataset, workers=None):
        self.dataset = dataset
        self.workers = workers or max(1, min(4, (os.cpu_count() or 2)))
        self._models = {}
        self._lock = threading.Lock()

    def model(self, start, days):
        """The demand model that has not seen the simulated days."""
        first = self.dataset.minute(start)
        period = (first, first + days * 1440)
        with self._lock:
            if period not in self._models:
                if len(self._models) >= 4:
                    self._models.pop(next(iter(self._models)))
                self._models[period] = DemandModel(self.dataset, exclude=period)
            return self._models[period]

    def world(self, scenario):
        return World(self.dataset, self.model(scenario.start, scenario.days), scenario)

    def run(self, scenario, repeats=5, progress=None):
        """Simulate a scenario `repeats` times. Returns an Answer."""
        return self.run_all([scenario], repeats, progress)[0]

    def run_all(self, scenarios, repeats=5, progress=None):
        """Simulate several scenarios, each `repeats` times. progress(done, all) is called after every run."""
        worlds = [self.world(scenario) for scenario in scenarios]
        # Recorded trips are always the same, so only strategies with luck need more runs
        runs = [1 if world.scenario.demand == 'recorded' and world.scenario.strategy != 'random' else repeats
                for world in worlds]
        done, total = 0, sum(runs)
        with ThreadPoolExecutor(self.workers) as pool:
            jobs = [[pool.submit(_simulate, world, seed) for seed in range(number)]
                    for world, number in zip(worlds, runs)]
            answers = []
            for world, group in zip(worlds, jobs):
                finished = []
                for job in group:
                    finished.append(job.result())
                    done += 1
                    if progress is not None and progress(done, total) is False:
                        for waiting in sum(jobs, []):
                            waiting.cancel()
                        raise InterruptedError("The simulations were stopped")
                answers.append(Answer(world, finished))
        return answers

    def records_for(self, scenarios):
        """What really happened in the days of the scenarios, or None when there is nothing to compare."""
        periods = {(scenario.start, scenario.days, scenario.demand) for scenario in scenarios}
        if len(periods) > 1 or scenarios[0].demand == 'recorded' or not self.dataset.known_bikes:
            return None
        return self.records(scenarios[0].start, scenarios[0].days)

    def records(self, start, days):
        """What really happened in these days: rentals, relocations and the estimated share of people served."""
        first = self.dataset.minute(start)
        hours = np.arange(first // 60, (first + days * 1440) // 60)
        wanted, rented = self.model(start, days).demand_and_rentals(hours)
        trips = slice(*np.searchsorted(self.dataset.trip_start, [first, first + days * 1440]))
        moved = self.dataset.trip_relocated[trips].sum()
        readings = slice(*np.searchsorted(self.dataset.reading_minutes, [first, first + days * 1440]))
        bikes = self.dataset.reading_bikes[readings]
        return {
            'served_share': float(rented.sum() / wanted.sum()),
            'rentals_a_day': float((~self.dataset.trip_relocated[trips]).sum() / days),
            'relocated_a_day': float(moved / days), 'empty_share': float((bikes == 0).sum() / (bikes >= 0).sum())
        }


def _simulate(world, seed):
    """One simulation: its summary, what happened at stations and, for the first one only, the whole result."""
    result, days = world.run(seed), world.scenario.days
    summary = result.summary()
    summary['served_a_day'] = float(result.served.sum() / days)
    summary['cost_a_day'] = costs_a_day(world.scenario, summary)
    origin, n_stations = result.simulation.demand.origin, world.dataset.n_stations
    stations = {
        'requests_a_day': np.bincount(origin, minlength=n_stations) / days,
        'served_a_day': np.bincount(origin, result.served, minlength=n_stations) / days,
        'empty_share': (result.log == 0).mean(axis=0), 'mean_bikes': result.log.mean(axis=0)
    }
    return summary, stations, result.shrink() if seed == 0 else None


class Answer:
    """Results of one scenario: several simulations and what follows from all of them.

    summaries: main results of every simulation; first: the whole result of the first one
    """

    def __init__(self, world, runs):
        self.world, self.scenario = world, world.scenario
        self.summaries = [summary for summary, _, _ in runs]
        self._stations = {name: np.mean([stations[name] for _, stations, _ in runs], axis=0) for name in runs[0][1]}
        self.first = runs[0][2]

    def table(self):
        """Mean and margin of every result: {name: (mean, margin)}."""
        return {name: mean_and_margin([summary[name] for summary in self.summaries]) for name in self.summaries[0]}

    def against(self, other):
        """Differences to another scenario, run by run, because both met the same people."""
        pairs = list(zip(self.summaries, other.summaries))
        difference = {
            name: mean_and_margin([mine[name] - theirs[name] for mine, theirs in pairs]) for name in self.summaries[0]
        }
        saved, _ = difference['served_a_day']
        cost, _ = difference['cost_a_day']
        difference['cost_of_a_trip'] = (cost / saved if saved > 0 else None, None)
        return difference

    def stations(self):
        """Requests, served requests and time without bikes at each station, on average in all simulations."""
        return self._stations

    def by_hour(self):
        """Requests, served requests and mean number of empty stations in every hour of the first simulation."""
        result = self.first
        hours = self.scenario.days * 24
        hour = result.simulation.demand.start // 60
        requests = np.bincount(hour, minlength=hours)
        served = np.bincount(hour, result.served, minlength=hours)
        log_hour = result.log_minutes // 60
        empty = np.bincount(log_hour, (result.log == 0).sum(axis=1), minlength=hours)
        return {
            'requests': requests, 'served': served, 'empty_stations': empty / np.bincount(log_hour, minlength=hours)
        }


def sweep(laboratory, scenario, name, values, repeats=3, progress=None):
    """The same scenario with different values of one setting, e.g. 'fleet.trucks' or 'bikes_scale'."""
    return laboratory.run_all([changed(scenario, name, value) for value in values], repeats, progress)


def changed(scenario, name, value):
    """A copy of the scenario with one setting changed; `fleet.trucks` means a setting inside `fleet`."""
    outer, _, inner = name.partition('.')
    names = {item.name for item in fields(Scenario)}
    if outer not in names or (inner and inner not in {item.name for item in fields(type(getattr(scenario, outer)))}):
        raise ValueError(f"There is no setting '{name}'")
    if inner:
        value = replace(getattr(scenario, outer), **{inner: value})
    return replace(scenario, name=f"{scenario.name}: {name} = {value if not inner else getattr(value, inner)}", **{outer: value})
