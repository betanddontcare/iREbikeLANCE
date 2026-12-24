"""
Strategies: what trucks do. Each one gets the simulation whenever a truck is free and answers with its next stops.
"""

import numpy as np
from numba import njit

from simulator.planning import MOST_BIKES, BikeValue, Goals, weather_factors

SHORTLIST = 25   # stations of each kind considered in one decision
LOOK_AHEAD = 4   # hours for which the values of bikes are prepared
NEXT_TOUR_MINUTES = 20  # every tour also takes the time to reach the next one; favours larger loads a little


class Strategy:
    """Base class. A strategy needs only `decide`.

    prepare(simulation)         is called once, before the start
    decide(simulation, truck)   returns the next stops of the truck as pairs (station, bikes), where bikes > 0 are
                                taken and bikes < 0 are left; or a number of minutes to wait
    """

    name = 'Strategy'

    def prepare(self, simulation):
        pass

    def decide(self, simulation, truck):
        raise NotImplementedError


def planned_changes(simulation):
    """Bikes that trucks are going to bring to (+) and take from (-) each station."""
    trucks = simulation.trucks
    change = np.zeros(simulation.dataset.n_stations, dtype=np.int64)
    for truck in np.nonzero(trucks.n_stops)[0]:
        for stop in range(trucks.n_stops[truck]):
            station, bikes = trucks.stops[truck, stop], trucks.stop_bikes[truck, stop]
            if stop == 0 and trucks.status[truck] == 2 and bikes > 0:
                continue  # already taken
            if station < len(change):
                change[station] -= bikes
    return change


class RandomMoves(Strategy):
    """Random loads between random stations."""

    name = 'Random'

    def __init__(self, seed=0):
        self.generator = np.random.default_rng(seed)

    def decide(self, simulation, truck):
        bikes = simulation.state.bikes
        sources = np.nonzero(bikes > 0)[0]
        if len(sources) == 0:
            return 15
        source = self.generator.choice(sources)
        load = int(self.generator.integers(1, min(simulation.fleet.capacity, bikes[source]) + 1))
        return [(source, load), (self.generator.integers(len(bikes)), -load)]


class SimpleRule(Strategy):
    """From the station with the most bikes above its target to the one with the fewest, counted in bikes."""

    name = 'Simple rule'

    def __init__(self, target=0.5, smallest_load=3):
        self.target, self.smallest_load = target, smallest_load

    def prepare(self, simulation):
        self.goal = np.round(simulation.dataset.racks * self.target).astype(np.int64)

    def decide(self, simulation, truck):
        excess = simulation.state.bikes + planned_changes(simulation) - self.goal
        source, destination = int(np.argmax(excess)), int(np.argmin(excess))
        load = min(simulation.fleet.capacity, excess[source], -excess[destination], simulation.state.bikes[source])
        if load < self.smallest_load:
            return 15
        return [(source, load), (destination, -load)]


@njit(cache=True, nogil=True)
def _expected(bikes, planned, demand, returns, usable, minutes):
    """Bikes expected at each station after the given time."""
    result = np.empty(len(bikes))
    for station in range(len(bikes)):
        works = usable[min(max(int(bikes[station]), 0), len(usable) - 1)]
        change = (returns[station] - demand[station] * works) * minutes / 60
        result[station] = max(0.0, bikes[station] + change + planned[station])
    return result


@njit(cache=True, nogil=True)
def _between(values, bikes):
    """Value for a number of bikes that need not be whole."""
    bikes = min(max(bikes, 0.0), float(MOST_BIKES))
    low = min(int(bikes), MOST_BIKES - 1)
    return values[low] + (values[low + 1] - values[low]) * (bikes - low)


@njit(cache=True, nogil=True)
def _effects(value, hour, stock, capacity):
    """Trips lost when 0, 1, 2... bikes leave a station, and trips saved when they come in this or a later hour."""
    stations = len(stock)
    losses = np.zeros((stations, capacity + 1))
    gains = np.zeros((LOOK_AHEAD, stations, capacity + 1))
    for station in range(stations):
        now = _between(value[hour, station], stock[station])
        for load in range(1, capacity + 1):
            losses[station, load] = _between(value[hour, station], stock[station] - load) - now
        for ahead in range(LOOK_AHEAD):
            later = value[min(hour + ahead, len(value) - 1), station]
            for load in range(1, capacity + 1):
                gains[ahead, station, load] = _between(later, stock[station]) - _between(later, stock[station] + load)
    return losses, gains


@njit(cache=True, nogil=True)
def best_tours(losses, gains, stock, position, drive_minutes, drive_km, capacity, stop_minutes, bike_minutes,
               km_cost, bike_cost, most_destinations, count):
    """The best tours for a truck: bikes from one station to one or more others.

    A tour is a row (score, gain, minutes, km, source, load, destination, load, destination, load, ...) with -1 where
    there are no more destinations. The gain is the loss that the tour prevents (by default the number of trips), and
    the score is the gain minus the costs, per hour of work. The tours are found by adding destinations to the best
    single ones as long as the score grows.
    """
    stations = len(stock)
    reference = min(8, capacity)
    spare = np.where(stock >= 3, losses[:, reference], 1e9)
    sources = np.argsort(spare)[:SHORTLIST]
    destinations = np.argsort(-gains[0, :, reference])[:SHORTLIST]

    def score_of(saved, load, minutes, km):
        return (saved - km * km_cost - load * bike_cost) / (minutes + NEXT_TOUR_MINUTES) * 60

    width = 6 + 2 * most_destinations
    singles = np.full((len(sources) * len(destinations), width), -1.0)
    found = 0
    for source in sources:
        available = min(capacity, int(stock[source]))
        for destination in destinations:
            if source == destination:
                continue
            drive = drive_minutes[position, source] + drive_minutes[source, destination] + 2 * stop_minutes
            km = drive_km[position, source] + drive_km[source, destination]
            ahead = min(LOOK_AHEAD - 1, int(drive / 60))
            best = 0.0
            for load in range(1, available + 1):
                saved = gains[ahead, destination, load] - losses[source, load]
                minutes = drive + 2 * bike_minutes * load
                score = score_of(saved, load, minutes, km)
                if score > best:
                    best = score
                    tour = singles[found]
                    tour[0], tour[1], tour[2], tour[3] = score, saved, minutes, km
                    tour[4], tour[5], tour[6], tour[7] = source, load, destination, load
            if best > 0:
                found += 1

    singles = singles[:found]
    order = np.argsort(-singles[:, 0])
    tours = np.full((count, width), -1.0)
    chosen = 0
    times_used = np.zeros(stations, dtype=np.int64)
    for number in order:
        tour = singles[number].copy()
        source, first = int(tour[4]), int(tour[6])
        # At most two tours start with the same destination, so that there is a real choice
        if times_used[first] == 2:
            continue
        times_used[first] += 1
        for place in range(1, most_destinations):
            load, last = int(tour[5]), int(tour[4 + 2 * place])
            best, added, extra = tour[0], -1, 0
            new_saved = new_minutes = new_km = 0.0
            for destination in destinations:
                visited = destination == source
                for earlier in range(place):
                    visited = visited or tour[6 + 2 * earlier] == destination
                if visited:
                    continue
                drive = drive_minutes[last, destination] + stop_minutes
                ahead = min(LOOK_AHEAD - 1, int((tour[2] + drive) / 60))
                for more in range(1, min(capacity, int(stock[source])) - load + 1):
                    saved = tour[1] + gains[ahead, destination, more] - losses[source, load + more] + losses[source, load]
                    minutes = tour[2] + drive + 2 * bike_minutes * more
                    km = tour[3] + drive_km[last, destination]
                    score = score_of(saved, load + more, minutes, km)
                    if score > best:
                        best, added, extra, new_saved, new_minutes, new_km = score, destination, more, saved, minutes, km
            if added < 0:
                break
            tour[0], tour[1], tour[2], tour[3], tour[5] = best, new_saved, new_minutes, new_km, load + extra
            tour[6 + 2 * place], tour[7 + 2 * place] = added, extra
        tours[chosen] = tour
        chosen += 1
        if chosen == count:
            break
    tours = tours[:chosen]
    return tours[np.argsort(-tours[:, 0])]


def memory_for(simulation):
    """Hours in which the fleet can serve about a fifth of all stations.

    Found by trying: this memory gave the best results for fleets from one truck to fourteen, small and large, fast
    and slow (docs/STRATEGIES.md).
    """
    fleet, trucks = simulation.fleet, simulation.trucks
    first, last = fleet.shift
    hours = fleet.trucks * ((last - first) % 24 or 24)
    tour_minutes = (2 * (fleet.stop_minutes + fleet.bike_minutes * 0.6 * fleet.capacity)
                    + trucks.drive_minutes[:-1, :-1].mean())
    tours_a_day = max(hours * 60 / max(tour_minutes, 1), 1)
    return float(np.clip(4.5 * simulation.dataset.n_stations / tours_a_day, 3, 36))


class Planner(Strategy):
    """Chooses the tour that saves the most trips for an hour of work.

    It knows what each bike is worth at every station and hour (see planning.py). In every decision it compares tours
    from the stations that can spare bikes to those that need them, with one or more destinations.

    goals: what counts besides the number of trips. Tours that cost more than they bring are not made.
    memory_hours: how long the effect of a tour lasts (see planning.py). By default it follows from the size of the
    fleet: a large one comes back to a station soon, so it need not think far ahead.
    """

    name = 'Planner'

    def __init__(self, model, goals=Goals(), memory_hours=None, destinations=4):
        self.model, self.goals = model, goals
        self.memory_hours, self.destinations = memory_hours, destinations

    def prepare(self, simulation):
        self.value = BikeValue(
            self.model, simulation.start, simulation.minutes, self.goals, self.memory_hours or memory_for(simulation),
            recorded=simulation.demand.source == 'recorded'
        )
        self.km_factor = np.ones(simulation.minutes // 60 + 1)
        if self.goals.weather_factors:
            hours = simulation.start // 60 + np.arange(len(self.km_factor))
            self.km_factor = weather_factors(self.model.dataset.weather, hours)[1]

    def tours(self, simulation, truck, count):
        """The best tours for the truck, in the form of best_tours()."""
        trucks, fleet = simulation.trucks, simulation.fleet
        value, demand, returns, hour = self.value.at(simulation.now)
        stock = _expected(
            simulation.state.bikes, planned_changes(simulation), demand[hour], returns[hour], self.value.usable, 20.0
        )
        losses, gains = _effects(value, hour, stock, fleet.capacity)
        km_cost = float(self.goals.km_cost * self.km_factor[simulation.now // 60])
        return best_tours(
            losses, gains, stock, trucks.place[truck], trucks.drive_minutes, trucks.drive_km, fleet.capacity,
            trucks.stop_minutes, trucks.bike_minutes, km_cost, float(self.goals.bike_cost), self.destinations, count
        )

    def decide(self, simulation, truck):
        tours = self.tours(simulation, truck, 1 if self.destinations == 1 else 8)
        return stops_of(tours[0]) if len(tours) else 15


def stops_of(tour):
    """Stops of a truck for a tour found by best_tours()."""
    stops = [(int(tour[4]), int(tour[5]))]
    for place in range(6, len(tour), 2):
        if tour[place] < 0:
            break
        stops.append((int(tour[place]), -int(tour[place + 1])))
    return stops
