"""
Demand: recorded trips, demand hidden by empty stations and random days drawn from both.

Records show only rentals that succeeded. The model estimates how many people want a bike at each station and
hour, including those who found none, and draws new days from it.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from numba import njit

LEVELS = 6                 # 0, 1, 2, 3, 4 and at least 5 bikes at the station
CELLS = 48                 # 24 hours of a working day and 24 hours of a free one
LONGEST_GAP = 15           # minutes between readings that still describe the same state
PRIOR_HOURS = 6.0          # weight of the city-wide profile when a station has little data
# Numbers of people who want a bike at one station between two readings, for which rentals are calculated
PEOPLE_GRID = np.geomspace(1e-3, 30, 80)
MIN_DONORS = 10            # trips to choose from before looking at neighbouring hours


@dataclass
class Demand:
    """Requests for bikes, sorted by time. Minutes are counted from the start of the simulation."""

    origin: np.ndarray
    destination: np.ndarray
    start: np.ndarray
    duration: np.ndarray
    usable: np.ndarray      # chance to rent when there are 0, 1, 2... bikes at the station
    source: str

    def __len__(self):
        return len(self.start)


def recorded_demand(dataset, start, end):
    """Trips of users that started in the given minutes, exactly as recorded.

    Each of them found a working bike, so one bike at the station is enough to repeat it.
    """
    chosen = np.arange(*np.searchsorted(dataset.trip_start, [start, end]))
    chosen = chosen[~dataset.trip_relocated[chosen]]
    return Demand(
        origin=dataset.trip_from[chosen], destination=dataset.trip_to[chosen],
        start=dataset.trip_start[chosen] - start, duration=(dataset.trip_end - dataset.trip_start)[chosen],
        usable=np.array([0.0, 1.0]), source='recorded'
    )


@njit(cache=True, nogil=True)
def _time_at_levels(minutes, bikes, hours):
    """Hours that each station spent at each level, by hour since the start."""
    exposure = np.zeros((hours, bikes.shape[1], LEVELS), dtype=np.float32)
    for reading in range(len(minutes) - 1):
        gap = minutes[reading + 1] - minutes[reading]
        if gap > LONGEST_GAP:
            continue
        hour = minutes[reading] // 60
        for station in range(bikes.shape[1]):
            level = bikes[reading, station]
            if level >= 0:
                exposure[hour, station, min(level, LEVELS - 1)] += gap / 60
    return exposure


def expected_rentals(usable, people):
    """Mean number of rentals between two readings, for each level of bikes at the first of them.

    `people` want a bike in this time on average. Every rental leaves fewer bikes for the next person, so a station
    with one bike cannot have two rentals. Returns an array [level, people]; at the top level bikes do not run out.
    """
    steps = 40
    people = np.asarray(people, dtype=float)
    share = np.zeros((LEVELS, LEVELS - 1, len(people)))  # chance to have so many bikes left, for each first level
    share[np.arange(LEVELS - 1), np.arange(LEVELS - 1)] = 1
    rentals = np.zeros((LEVELS, len(people)))
    for _ in range(steps):
        # In each short step at most one person comes
        rent = share * (1 - np.exp(-usable[:LEVELS - 1, None] * people / steps))
        rentals += rent.sum(axis=1)
        share -= rent
        share[:, :-1] += rent[:, 1:]
    rentals[-1] = people
    return rentals


@njit(cache=True, nogil=True)
def _time_to_rent(exposure, people_per_hour, gap_hours, possible, counted):
    """Hours of each station weighted by the chance to rent, and rentals expected at each level.

    possible[level, grid] is the share of people who get a bike, for the numbers of people in PEOPLE_GRID.
    """
    hours, stations, levels = exposure.shape
    open_hours = np.zeros((hours, stations))
    rentals = np.zeros(levels)
    first, step = np.log(PEOPLE_GRID[0]), np.log(PEOPLE_GRID[1] / PEOPLE_GRID[0])
    for hour in range(hours):
        for station in range(stations):
            rate = people_per_hour[hour, station]
            place = (np.log(max(rate * gap_hours, PEOPLE_GRID[0])) - first) / step
            place = min(place, len(PEOPLE_GRID) - 1.000001)
            low = int(place)
            for level in range(1, levels):
                time = exposure[hour, station, level]
                if time > 0:
                    share = possible[level, low] + (possible[level, low + 1] - possible[level, low]) * (place - low)
                    open_hours[hour, station] += time * share
                    if counted[hour]:
                        rentals[level] += time * share * rate
    return open_hours, rentals


class DemandHistory:
    """Rentals and returns of users counted by hour and station, with the number of bikes that were there."""

    def __init__(self, dataset):
        users = ~dataset.trip_relocated
        hours = dataset.end // 60 + 1
        self.dataset = dataset
        self.trip = np.nonzero(users)[0]
        start, origin = dataset.trip_start[users], dataset.trip_from[users]
        if dataset.known_bikes:
            self.reading_gap = float(np.median(np.diff(dataset.reading_minutes)))
            self.exposure = _time_at_levels(dataset.reading_minutes, dataset.reading_bikes, hours)
            reading = np.searchsorted(dataset.reading_minutes, start, side='right') - 1
            level = np.clip(dataset.reading_bikes[reading, origin], 0, LEVELS - 1)
            counted = np.diff(dataset.reading_minutes, append=np.iinfo(np.int64).max)[reading] <= LONGEST_GAP
        else:  # without readings every station is taken for one that always had many bikes
            self.reading_gap = 0.0
            self.exposure = np.zeros((hours, dataset.n_stations, LEVELS), dtype=np.float32)
            self.exposure[:, :, LEVELS - 1] = 1
            level, counted = np.full(len(start), LEVELS - 1), np.ones(len(start), dtype=bool)
        self.rentals = np.zeros((hours, dataset.n_stations, LEVELS), dtype=np.float32)
        np.add.at(self.rentals, (start[counted] // 60, origin[counted], level[counted]), 1)
        self.returns = np.zeros((hours, dataset.n_stations), dtype=np.float32)
        np.add.at(self.returns, (dataset.trip_end[users] // 60, dataset.trip_to[users]), 1)

        hour, is_free = dataset.hour_and_day_type(np.arange(hours) * 60)
        self.cell = hour + 24 * is_free
        self.covered = self.exposure.sum(axis=(1, 2)) > 0.5 * dataset.n_stations  # hours with readings


@lru_cache(maxsize=2)
def _history_of(dataset_key):
    return DemandHistory(dataset_key.dataset)


class _ByIdentity:
    """Lets the counts of a data set be calculated once, although data sets are not hashable."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __hash__(self):
        return id(self.dataset)

    def __eq__(self, other):
        return self.dataset is other.dataset


def weather_terms(dataset, hours):
    """Weather, season and type of the day as regression terms for the given hours."""
    weather = dataset.weather
    index = np.minimum(hours, len(weather['temperature']) - 1)
    temperature = weather['temperature'][index].astype(float)
    rain, rain_before = weather['rain'][index], weather['rain'][np.maximum(index - 1, 0)]
    wind = weather['wind'][index].astype(float)
    _, is_free = dataset.hour_and_day_type(np.asarray(hours) * 60)
    return np.column_stack([
        np.ones(len(hours)),
        (temperature - 15) / 10, np.maximum(temperature - 22, 0) / 10, np.maximum(5 - temperature, 0) / 10,
        rain > 0.05, np.log1p(rain), np.log1p(rain_before), np.maximum(wind - 15, 0) / 10,
        is_free * (temperature - 15) / 10, is_free * np.log1p(rain),
        hours / 2400  # demand falls slowly from spring to autumn, whatever the weather
    ]).astype(float)


def fit_poisson(terms, counts, expected, steps=30, ridge=1e-3):
    """Coefficients of counts ~ Poisson(expected * exp(terms @ coefficients)), by Newton's method."""
    coefficients = np.zeros(terms.shape[1])
    penalty = ridge * np.eye(terms.shape[1])
    for _ in range(steps):
        rate = expected * np.exp(np.clip(terms @ coefficients, -5, 5))
        change = np.linalg.solve(
            (terms * rate[:, None]).T @ terms + penalty, terms.T @ (counts - rate) - penalty @ coefficients
        )
        coefficients += change
        if np.abs(change).max() < 1e-8:
            break
    return coefficients


class DemandModel:
    """Demand for bikes at each station and hour, estimated from the records.

    rate[cell, station]     people per hour who want a bike there (cell: 0-23 working day, 24-47 free day)
    recorded_rate, returns  recorded rentals and returns per hour, in the same form
    usable[bikes]           chance that a person can rent when there are 0, 1, 2... bikes; the last bikes at
                            a station are often broken, so it is far below 1 for a single bike
    intensity[hour]         how busy the whole city was in each recorded hour (1: as usual)
    """

    def __init__(self, dataset, exclude=None, iterations=12):
        """exclude=(start, end): minutes left out of the estimation, so that they can be used for a fair test."""
        self.dataset = dataset
        history = self.history = _history_of(_ByIdentity(dataset))
        self.cell = history.cell
        used = history.covered.copy()
        if exclude is not None:
            used[exclude[0] // 60:(exclude[1] - 1) // 60 + 1] = False
        self.used = used

        rentals = history.rentals.sum(axis=2)
        by_cell = [np.nonzero(used & (self.cell == cell))[0] for cell in range(CELLS)]
        rentals_in_cell = np.stack([rentals[hours].sum(axis=0) for hours in by_cell]).astype(float)
        rentals_at_level = history.rentals[used].sum(axis=(0, 1)).astype(float)

        usable = np.array([0, 0.5, 0.8, 1, 1, 1] if dataset.known_bikes else [0, 1, 1, 1, 1, 1], dtype=float)
        intensity = np.ones(len(used))
        rate = self._shrink(rentals_in_cell, np.stack([history.exposure[hours].sum(axis=(0, 2)) for hours in by_cell]))
        for _ in range(iterations):
            # Time at each level counts as much as the rentals that were possible in it
            open_hours, rentals_expected = _time_to_rent(
                history.exposure, rate[self.cell] * intensity[:, None], history.reading_gap / 60,
                expected_rentals(usable, PEOPLE_GRID) / PEOPLE_GRID, used
            )
            weighted = np.stack([intensity[hours] @ open_hours[hours] for hours in by_cell])
            rate = self._shrink(rentals_in_cell, weighted)
            expected = np.einsum('hs,hs->h', rate[self.cell], open_hours)
            intensity = np.divide(rentals.sum(axis=1), expected, out=np.ones(len(used)), where=expected > 0)
            for hours in by_cell:
                if expected[hours].sum() > 0:  # there may be hours in which nobody ever rides
                    intensity[hours] /= max(np.average(intensity[hours], weights=expected[hours]), 1e-9)
            found = np.divide(rentals_at_level, rentals_expected, out=np.zeros(LEVELS), where=rentals_expected > 0)
            if dataset.known_bikes:
                usable[1:-1] = np.clip(usable[1:-1] * found[1:-1] / found[-1], 0.01, 1)

        self.rate, self.usable = rate, usable
        self.open_hours = open_hours  # [hour, station], weighted by the chance to rent
        # Without any correction for empty stations: rentals and returns per hour as recorded
        hours_in_cell = np.maximum([intensity[hours].sum() for hours in by_cell], 1e-9)[:, None]
        self.recorded_rate = rentals_in_cell / hours_in_cell
        self.returns = np.stack([history.returns[hours].sum(axis=0) for hours in by_cell]) / hours_in_cell

        self.weather_effect = None
        if dataset.weather:
            hours = np.nonzero(used)[0]
            self.weather_effect = fit_poisson(
                weather_terms(dataset, hours), rentals[hours].sum(axis=1), expected[hours]
            )
        # Quiet hours have few rentals, so their intensity leans towards what the weather suggests
        predicted = self.predicted_intensity(np.arange(len(used)))
        self.intensity = (rentals.sum(axis=1) + 100 * predicted) / (expected + 100)

    @staticmethod
    def _shrink(rentals, hours):
        """Rentals per hour, pulled towards the profile of the city where a station has little data."""
        rate = np.empty_like(rentals)
        for cells in (slice(0, 24), slice(24, 48)):
            station = rentals[cells].sum(axis=0) / np.maximum(hours[cells].sum(axis=0), 1e-9)
            city = rentals[cells].sum(axis=1) / np.maximum((hours[cells] * station).sum(axis=1), 1e-9)
            typical = city[:, None] * station
            rate[cells] = (rentals[cells] + PRIOR_HOURS * typical) / (hours[cells] + PRIOR_HOURS)
        return rate

    def predicted_intensity(self, hours, weather_dataset=None):
        """How busy the city should be in the given hours, judging by the weather and the season."""
        if self.weather_effect is None:
            return np.ones(len(hours))
        return np.exp(weather_terms(weather_dataset or self.dataset, np.asarray(hours)) @ self.weather_effect)

    def demand_and_rentals(self, hours=None):
        """People who wanted a bike and those who got one: arrays [hour, station] for the given recorded hours."""
        hours = np.nonzero(self.history.covered)[0] if hours is None else np.asarray(hours)
        exposure = self.history.exposure[hours]
        wanted = self.rate[self.cell[hours]] * self.intensity[hours][:, None] * exposure.sum(axis=2)
        return wanted, self.history.rentals[hours].sum(axis=2)

    # Random days

    @cached_property
    def _donors(self):
        """Recorded trips grouped by station and hour, to draw destinations and durations from."""
        dataset, history = self.dataset, self.history
        trip = history.trip[self.used[dataset.trip_start[history.trip] // 60]]
        key = dataset.trip_from[trip] * CELLS + self.cell[dataset.trip_start[trip] // 60]
        order = np.argsort(key, kind='stable')
        offsets = np.searchsorted(key[order], np.arange(dataset.n_stations * CELLS + 1))
        return trip[order], offsets

    def generate(self, start, end, seed, scale=1.0, intensity=None, rate_factor=None):
        """Draw random requests for the given minutes.

        intensity: one number per hour (default: as recorded in those hours); scale and rate_factor (one number
        per station) multiply the demand. Destinations and durations come from recorded trips that started at the
        same station at a similar time.
        """
        dataset = self.dataset
        generator = np.random.default_rng(seed)
        hours = np.arange(start // 60, (end - 1) // 60 + 1)
        if intensity is None:
            intensity = self.intensity[hours]
        # Hours that are only partly in the period
        share = (np.minimum(end, (hours + 1) * 60) - np.maximum(start, hours * 60)) / 60
        expected = self.rate[self.cell[hours]] * (np.asarray(intensity) * share * scale)[:, None]
        if rate_factor is not None:
            expected = expected * rate_factor
        number = generator.poisson(expected)

        hour, origin = np.nonzero(number)
        repeats = number[hour, origin]
        hour, origin = np.repeat(hour, repeats), np.repeat(origin, repeats)
        first = np.maximum(start, hours[hour] * 60)
        last = np.minimum(end, (hours[hour] + 1) * 60)
        minute = first + (generator.random(len(hour)) * (last - first)).astype(np.int64)

        donors, offsets = self._donors
        donor = _draw_donors(origin, self.cell[hours[hour]], offsets, generator.random(len(hour)))
        found = donor >= 0
        trip = donors[donor[found]]
        # Times are known to one reading, which makes recorded trips longer than real ones
        gap = np.median(np.diff(dataset.reading_minutes)) if len(dataset.reading_minutes) > 1 else 0
        duration = (dataset.trip_end - dataset.trip_start)[trip] - generator.random((2, len(trip))).sum(axis=0) * gap
        order = np.argsort(minute[found], kind='stable')
        return Demand(
            origin=origin[found][order], destination=dataset.trip_to[trip][order], start=(minute[found] - start)[order],
            duration=np.maximum(2, np.round(duration)).astype(np.int64)[order], usable=self.usable, source='generated'
        )


@njit(cache=True, nogil=True)
def _draw_donors(origin, cell, offsets, luck):
    """Choose a recorded trip from the same station and a similar hour of the same type of day."""
    donor = np.full(len(origin), -1, dtype=np.int64)
    for request in range(len(origin)):
        first_cell = origin[request] * CELLS + cell[request] // 24 * 24
        hour = cell[request] % 24
        for width in range(24):
            low = offsets[first_cell + max(0, hour - width)]
            high = offsets[first_cell + min(23, hour + width) + 1]
            if high - low >= MIN_DONORS:
                break
        if high > low:
            donor[request] = low + int(luck[request] * (high - low))
    return donor
