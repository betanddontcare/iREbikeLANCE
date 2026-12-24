"""
Simulation of a bike-sharing system in a chosen period: users, the recorded operator and a fleet of trucks.
"""

from dataclasses import dataclass, replace

import numpy as np

from simulator import engine
from simulator.dataset import distances_km

WALKING_KMH = 5.0
STREET_FACTOR = 1.25  # streets are longer than straight lines


@dataclass(frozen=True)
class Walking:
    """How far people walk when they cannot rent a bike at their station.

    share * exp(-distance / scale_km) of them go to the nearest station with bikes. The default values come from
    the Warsaw data: when a station is empty, its neighbours have more rentals than usual (see docs/VALIDATION.md).
    """
    share: float = 0.30
    scale_km: float = 0.5


@dataclass(frozen=True)
class Fleet:
    """Trucks that move bikes. The default values are assumptions, not data of the operator."""
    trucks: int = 1
    capacity: int = 20                  # bikes
    speed_kmh: float = 25.0
    street_factor: float = STREET_FACTOR
    stop_minutes: float = 2.0           # to park and leave
    bike_minutes: float = 0.75          # to load or unload one bike
    shift: tuple = (5, 23)              # local hours in which new work may start
    max_km: float = np.inf              # a day, for each truck
    max_hours: float = np.inf
    depot: tuple = None                 # (lat, lon); None: trucks start and finish at stations
    hour_cost: float = 70.0             # driver and truck, PLN
    km_cost: float = 1.2


NO_FLEET = Fleet(trucks=0)


@dataclass
class Result:
    """What happened: every request, the bikes at stations over time and every stop of the trucks."""

    simulation: 'Simulation'
    outcome: np.ndarray        # one of the codes in simulator.engine for each request
    rented_at: np.ndarray      # station where each user got a bike
    redirected: np.ndarray     # how many times a user had to look for a free rack
    log_minutes: np.ndarray
    log: np.ndarray            # bikes in [moment, station]
    truck_log: np.ndarray      # one row per stop, columns as in engine.TRUCK_LOG_COLUMNS
    relocated: int             # bikes moved by the recorded operator
    other_lost: int            # other recorded changes that were not possible, for lack of bikes
    relocations: np.ndarray = None  # of the recorded operator: start, end, from, to, bikes; only after shrink()

    @property
    def served(self):
        return (self.outcome == engine.SERVED) | (self.outcome == engine.SERVED_NEARBY)

    @property
    def lost(self):
        return ~self.served

    def shrink(self):
        """Free the memory that only the engine needed. The simulation cannot go on, but its results stay."""
        simulation, demand = self.simulation, self.simulation.demand
        self.rented_at, self.truck_log = self.rented_at.astype(np.int16), self.truck_log.astype(np.float32)
        self.redirected, self.log = np.minimum(self.redirected, 100).astype(np.int8), self.log.copy()
        self.relocations = np.column_stack([simulation.background.moves[:, :4], simulation.state.loaded])
        self.relocations = self.relocations[(self.relocations[:, 2] >= 0) & (self.relocations[:, 4] > 0)]
        simulation.demand = replace(
            demand, origin=demand.origin.astype(np.int16), destination=demand.destination.astype(np.int16),
            start=demand.start.astype(np.int32), duration=demand.duration.astype(np.int32)
        )
        simulation.requests = simulation.state = simulation.background = simulation.world = None
        return self

    def summary(self):
        """Main results as plain numbers."""
        simulation, demand = self.simulation, self.simulation.demand
        requests = max(len(demand), 1)
        days = simulation.minutes / 1440
        stops = self.truck_log
        loaded = np.maximum(stops[:, 5], 0).sum()
        truck_minutes = (stops[:, 4] - stops[:, 2]).sum()
        return {
            'days': days,
            'requests': len(demand),
            'served_share': float(self.served.sum() / requests),
            'served_nearby_share': float((self.outcome == engine.SERVED_NEARBY).sum() / requests),
            'lost': int(self.lost.sum()),
            'lost_no_bike_share': float((self.outcome == engine.NO_BIKE).sum() / requests),
            'lost_no_working_bike_share': float((self.outcome == engine.NO_WORKING_BIKE).sum() / requests),
            'no_rack_share': float((self.redirected > 0).sum() / requests),
            'empty_share': float((self.log == 0).mean()) if self.log.size else 0.0,
            'above_racks': float(np.maximum(self.log - simulation.dataset.racks, 0).sum(axis=1).mean())
            if self.log.size else 0.0,
            'relocated_a_day': float((self.relocated + loaded) / days),
            'truck_km_a_day': float(stops[:, 7].sum() / days),
            'truck_hours_a_day': float(truck_minutes / 60 / days),
            'truck_stops_a_day': len(stops) / days
        }


class Simulation:
    """One simulated period. Create it, optionally run it with a strategy, and read the result.

    start, minutes      the period, in minutes of the data set
    demand              requests of users, from simulator.demand
    operator            whether the recorded relocations of the real operator are repeated
    fleet               trucks for a strategy
    walking             None: users never go to another station
    rack_limit          None: bikes may stand next to the racks, as in Warsaw; 1.0: only in the racks; 1.05: 5% more
    bikes               bikes at stations at the start (default: as recorded)
    log_minutes         when to record the state (default: every five minutes)
    """

    def __init__(self, dataset, demand, start, minutes, operator=False, fleet=NO_FLEET, walking=Walking(),
                 rack_limit=None, bikes=None, log_minutes=None, seed=0):
        self.dataset, self.demand, self.fleet = dataset, demand, fleet
        self.start, self.minutes = int(start), int(minutes)
        n_stations = dataset.n_stations

        if bikes is None:
            bikes = dataset.bikes_at(self.start)
        if log_minutes is None:
            log_minutes = np.arange(0, self.minutes, 5)
        most_bikes = np.full(n_stations, engine.NO_LIMIT, dtype=np.int64)
        if rack_limit is not None:
            most_bikes[:] = np.floor(dataset.racks * rack_limit)

        nearby = np.argsort(dataset.distance_km + np.diag(np.full(n_stations, np.inf)), axis=1, kind='stable')
        nearby = nearby[:, :min(engine.NEARBY_STATIONS, n_stations - 1)]
        nearby_km = np.take_along_axis(dataset.distance_km, nearby, axis=1)
        nearby_share = np.zeros_like(nearby_km)
        if walking is not None:
            nearby_share = walking.share * np.exp(-nearby_km / walking.scale_km)
        self.world = engine.World(
            horizon=self.minutes, most_bikes=most_bikes, usable=np.asarray(demand.usable, dtype=np.float64),
            nearby=nearby, nearby_minutes=np.round(nearby_km * STREET_FACTOR / WALKING_KMH * 60).astype(np.int64),
            nearby_share=nearby_share, log_minutes=np.asarray(log_minutes, dtype=np.int64)
        )
        self.requests = engine.Requests(
            *(np.asarray(values, dtype=np.int64)
              for values in (demand.origin, demand.destination, demand.start, demand.duration)),
            luck=np.random.default_rng(seed).random((len(demand), 3))
        )
        self.background = self._background(operator)
        self.trucks = self._trucks()
        self.state = self._initial_state(bikes)

    # Preparation

    def _background(self, operator):
        """Everything recorded that does not depend on users: relocations and changes without a trip."""
        data, start, end = self.dataset, self.start, self.start + self.minutes
        # Bikes on the road at the start arrive when they did
        first, last = np.searchsorted(data.trip_start, [start, end])
        on_road = np.nonzero(data.trip_end[:first] > start)[0]
        moves = [np.column_stack([
            np.full(len(on_road), -1), data.trip_end[on_road] - start, np.full(len(on_road), -1), data.trip_to[on_road]
        ])]
        if operator:
            repeated = first + np.nonzero(data.trip_relocated[first:last])[0]
            moves.append(np.column_stack([
                data.trip_start[repeated] - start, data.trip_end[repeated] - start, data.trip_from[repeated],
                data.trip_to[repeated]
            ]))
        moves, bikes = np.unique(np.vstack(moves).astype(np.int64), axis=0, return_counts=True)
        moves = np.column_stack([moves, bikes]).astype(np.int64)

        period = slice(*np.searchsorted(data.other_changes[0], [start, end]))
        minutes, stations, changes = (values[period] for values in data.other_changes)
        back, away = (minutes > start) & (changes > 0), changes < 0
        return engine.Background(
            back=np.column_stack([minutes[back] - start, stations[back], changes[back]]),
            away=np.column_stack([minutes[away] - start, stations[away], -changes[away]]),
            moves=moves, moves_by_end=np.argsort(moves[:, 1], kind='stable')
        )

    def _trucks(self):
        fleet, data = self.fleet, self.dataset
        n, n_stations = fleet.trucks, data.n_stations
        lat, lon = fleet.depot or (data.lat.mean(), data.lon.mean())
        km = distances_km(np.append(data.lat, lat), np.append(data.lon, lon)) * fleet.street_factor

        hours = np.arange(self.minutes // 60 + 2) * 60 + self.start
        local_hour, _ = data.hour_and_day_type(hours)
        first, last = fleet.shift
        on_shift = (local_hour >= first) & (local_hour < last) if first < last else \
            (local_hour >= first) | (local_hour < last)
        return engine.Trucks(
            place=np.full(n, n_stations), load=np.zeros(n, np.int64), status=np.zeros(n, np.int64),
            until=np.zeros(n), stops=np.zeros((n, engine.MAX_STOPS), np.int64),
            stop_bikes=np.zeros((n, engine.MAX_STOPS), np.int64), n_stops=np.zeros(n, np.int64),
            unloading=np.zeros(n, np.int64), departure=np.zeros(n), arrival=np.zeros(n), km=np.zeros(n),
            minutes=np.zeros(n), capacity=int(fleet.capacity), stop_minutes=float(fleet.stop_minutes),
            bike_minutes=float(fleet.bike_minutes), drive_km=km, drive_minutes=km / fleet.speed_kmh * 60,
            on_shift=np.tile(on_shift, (n, 1)), max_km=float(fleet.max_km), max_minutes=float(fleet.max_hours * 60),
            returns_home=fleet.depot is not None
        )

    def _initial_state(self, bikes):
        n_requests, background = len(self.demand), self.background
        counters = np.zeros(engine.N_COUNTERS, dtype=np.int64)
        # The street has at least as many bikes as come back from it later
        changes = np.vstack([background.back[:, [0, 2]], background.away[:, [0, 2]] * [1, -1]])
        changes = changes[np.lexsort((-changes[:, 1], changes[:, 0]))]
        counters[engine.STREET] = max(0, np.cumsum(changes[:, 1]).max(initial=0))
        loaded = np.where(background.moves[:, 2] < 0, background.moves[:, 4], 0)
        return engine.State(
            bikes=np.array(bikes, dtype=np.int64), outcome=np.zeros(n_requests, np.int8),
            rented_at=np.full(n_requests, -1, np.int64), heading=np.zeros(n_requests, np.int64),
            redirected=np.zeros(n_requests, np.int64), ride_list=np.full(self.minutes, -1, np.int64),
            walk_list=np.full(self.minutes, -1, np.int64), next_in_list=np.full(n_requests, -1, np.int64),
            loaded=loaded, log=np.zeros((len(self.world.log_minutes), self.dataset.n_stations), np.int16),
            truck_log=np.zeros((1024, len(engine.TRUCK_LOG_COLUMNS))), counters=counters
        )

    # Running

    @property
    def now(self):
        """Minutes since the start of the simulation."""
        return int(self.state.counters[engine.NOW])

    def advance(self):
        """Simulate until a truck needs a decision. Returns its number, or None at the end of the period."""
        while True:
            truck = engine._advance(self.world, self.requests, self.background, self.trucks, self.state)
            if truck != engine.LOG_FULL:
                return None if truck == engine.FINISHED else truck
            log = self.state.truck_log
            self.state = self.state._replace(truck_log=np.vstack([log, np.zeros_like(log)]))

    def send(self, truck, stops):
        """Give a waiting truck its next stops: pairs (station, bikes), where bikes > 0 are taken and < 0 left."""
        if not 0 < len(stops) <= engine.MAX_STOPS:
            raise ValueError(f"A truck needs from 1 to {engine.MAX_STOPS} stops")
        for number, (station, bikes) in enumerate(stops):
            if not 0 <= station < self.dataset.n_stations:
                raise ValueError(f"There is no station number {station}")
            self.trucks.stops[truck, number] = station
            self.trucks.stop_bikes[truck, number] = bikes
        self.trucks.n_stops[truck] = len(stops)
        engine._start_next_stop(self.trucks, truck)

    def wait(self, truck, minutes):
        """Leave a truck without work for some time."""
        self.trucks.until[truck] = self.now + max(1, minutes)

    def run(self, strategy=None):
        """Simulate the whole period. The strategy decides what trucks do; without it they stand still."""
        if strategy is not None:
            strategy.prepare(self)
        while (truck := self.advance()) is not None:
            stops = strategy.decide(self, truck) if strategy is not None else None
            if isinstance(stops, (int, float)):
                self.wait(truck, stops)
            elif stops:
                self.send(truck, stops)
            else:
                self.wait(truck, 15 if strategy is not None else self.minutes)
        return self.result()

    def result(self):
        state = self.state
        recorded = self.background.moves[:, 2] >= 0
        return Result(
            simulation=self, outcome=state.outcome, rented_at=state.rented_at, redirected=state.redirected,
            log_minutes=self.world.log_minutes[:state.counters[engine.LOG]], log=state.log[:state.counters[engine.LOG]],
            truck_log=state.truck_log[:state.counters[engine.TRUCK_LOG]],
            relocated=int(state.loaded[recorded].sum()), other_lost=int(state.counters[engine.OTHER_LOST])
        )
