"""
What a bike is worth at a station: the basis of planning the work of trucks.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

MOST_BIKES = 40          # more bikes than this at one station do not change its future
PEOPLE_IN_STEP = 0.4     # an hour is divided so finely that hardly ever two things happen in one step
CHUNK_DAYS = 7           # the values are calculated for a week at a time...
MARGIN_DAYS = 3          # ...with some days added at the end, because the future counts too


@dataclass(frozen=True)
class Goals:
    """What counts, and how much. By default only the number of trips served.

    The prices may be in any currency. A driver is paid for the whole shift, so the hours are a cost of the fleet
    (see simulation.Fleet) and not of a single tour.
    """
    trip_value: float = 1.0         # one more trip served
    km_cost: float = 0.0            # one kilometre of a truck
    bike_cost: float = 0.0          # moving one bike
    crowding_cost: float = 0.0      # one hour of one bike that stands next to full racks
    weather_factors: bool = False   # see weather_factors()


# Suitability of the weather for cycling, from 0 to 1. The conditions are matched in this order
CONDITIONS = (
    ('thunder', 0.2), ('blizzard', 0.05), ('heavy snow', 0.05), ('blowing snow', 0.05), ('freezing', 0.05),
    ('moderate snow', 0.1), ('snow', 0.3), ('sleet', 0.3), ('heavy rain', 0.3), ('moderate rain', 0.5),
    ('moderate or heavy rain', 0.3), ('rain', 0.7), ('drizzle', 0.7), ('fog', 0.6), ('mist', 0.6),
    ('overcast', 0.9), ('partly cloudy', 0.95), ('cloudy', 0.9)
)


def weather_factors(weather, hours):
    """Factors alpha and beta for the given hours of the weather record.

    In bad weather a lost trip counts less (alpha, down to 0.5) and a kilometre costs more (beta, up to 1.3).
    """
    hours = np.minimum(hours, len(weather['temperature']) - 1)
    temperature, wind = weather['temperature'][hours], weather['wind'][hours]
    names = np.char.lower(np.asarray(weather['condition'], dtype=str)[hours])
    suitability = np.ones(len(hours))
    matched = np.zeros(len(hours), dtype=bool)
    for name, value in CONDITIONS:
        here = ~matched & (np.char.find(names, name) >= 0)
        suitability[here] = value
        matched |= here
    suitability *= np.select([temperature < 0, temperature < 5, temperature > 30], [0.5, 0.7, 0.8], 1.0)
    suitability *= np.select([wind > 30, wind > 20], [0.5, 0.7], 1.0)
    return 1 - 0.5 * (1 - suitability), 1 + 0.3 * (1 - suitability)


@njit(cache=True, nogil=True)
def _expected_loss(demand, returns, usable, memory_hours, trip_value, racks, crowding_cost):
    """Expected loss for each hour, station and number of bikes there: trips not served and crowded racks.

    Backward recursion: in a short step one person comes with some chance and one bike comes back with some chance.
    What happens later counts less: 1/e after `memory_hours`.
    """
    hours, stations = demand.shape
    levels = len(usable)  # from this number of bikes on, everybody who comes gets one
    value = np.zeros((hours + 1, stations, MOST_BIKES + 1), dtype=np.float32)
    crowded = np.zeros(MOST_BIKES + 1)
    for station in range(stations):
        now, later = np.zeros(MOST_BIKES + 1), np.zeros(MOST_BIKES + 1)
        for hour in range(hours - 1, -1, -1):
            people, back = demand[hour, station], returns[hour, station]
            steps = int(min(max(np.ceil((people + back) / PEOPLE_IN_STEP), 2), 60))
            keep = np.exp(-1 / (memory_hours * steps))
            length = memory_hours * (1 - keep)  # of a step, in hours, with the later moments counting less
            loss = people * length * trip_value[hour]
            people, comes_back = min(people / steps, 1.0), min(back / steps, 1.0)
            down, up = keep * people * (1 - comes_back), keep * (1 - people) * comes_back
            for bikes in range(MOST_BIKES + 1):
                crowded[bikes] = max(0, bikes - racks[station]) * crowding_cost * length
            for _ in range(steps):
                for bikes in range(levels):
                    works = usable[bikes]
                    some = people * works
                    now[bikes] = crowded[bikes] + loss * (1 - works) + keep * (
                        some * (1 - comes_back) * later[max(bikes - 1, 0)]
                        + (1 - some) * comes_back * later[bikes + 1]
                        + (1 - some * (1 - comes_back) - (1 - some) * comes_back) * later[bikes]
                    )
                for bikes in range(levels, MOST_BIKES):
                    now[bikes] = (crowded[bikes] + down * later[bikes - 1] + up * later[bikes + 1]
                                  + (keep - down - up) * later[bikes])
                now[MOST_BIKES] = crowded[MOST_BIKES] + down * later[MOST_BIKES - 1] + (keep - down) * later[MOST_BIKES]
                now, later = later, now
            value[hour, station] = later
    return value


class BikeValue:
    """Expected loss at each station, depending on how many bikes it has now. By default a loss is a lost trip.

    memory_hours: how fast the influence of the present state fades, because other trucks will change it anyway.
    recorded: count only the trips that were recorded, not all people who want a bike. Recorded trips can be repeated
    with any bike, so the last one counts as much as the others.
    """

    def __init__(self, model, start, minutes, goals=Goals(), memory_hours=10.0, intensity=None, recorded=False):
        self.model, self.start, self.goals = model, start, goals
        self.hours = minutes // 60 + 1
        self.rate = model.recorded_rate if recorded else model.rate
        self.usable = np.array([0.0] + [1.0] * 5) if recorded else model.usable
        self.memory_hours = memory_hours
        self.intensity = intensity  # by hour of the simulation; None: expected from the weather and the season
        self._chunks = {}

    def rates(self, first, hours):
        """People who want a bike and bikes that come back, [hour, station], from the given hour of the simulation."""
        moments = self.start + (first + np.arange(hours)) * 60
        hour, is_free = self.model.dataset.hour_and_day_type(moments)
        if self.intensity is None:
            intensity = self.model.predicted_intensity(moments // 60)
        else:
            intensity = self.intensity[np.minimum(first + np.arange(hours), len(self.intensity) - 1)]
        cell = hour + 24 * is_free
        return self.rate[cell] * intensity[:, None], self.model.returns[cell] * intensity[:, None]

    def _chunk(self, number):
        if number not in self._chunks:
            hours = (CHUNK_DAYS + MARGIN_DAYS) * 24
            first = number * CHUNK_DAYS * 24
            demand, returns = self.rates(first, hours)
            price = np.full(hours, float(self.goals.trip_value))
            if self.goals.weather_factors:
                price *= weather_factors(self.model.dataset.weather, self.start // 60 + first + np.arange(hours))[0]
            value = _expected_loss(
                demand, returns, self.usable, self.memory_hours, price, self.model.dataset.racks,
                float(self.goals.crowding_cost)
            )
            # Only the last two are needed: time goes forward
            self._chunks = {key: self._chunks[key] for key in self._chunks if key >= number - 1}
            self._chunks[number] = (value, demand, returns)
        return self._chunks[number]

    def at(self, minute):
        """Loss [hour, station, bikes], demand and returns [hour, station], and the row of the given minute."""
        number, hour = divmod(min(int(minute) // 60, self.hours), CHUNK_DAYS * 24)
        return *self._chunk(number), hour
