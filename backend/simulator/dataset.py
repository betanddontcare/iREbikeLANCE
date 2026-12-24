"""
Data of one bike-sharing system in a single compact file: stations, their readings, trips and weather.

Every time is a whole number of minutes since `start`, in UTC. The local clock is only used to tell the hour
and the type of the day, so clock changes do not break the time axis.
"""

import json
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

UNKNOWN = -1  # a reading without this station
EARTH_RADIUS_KM = 6371.0


@dataclass
class Dataset:
    """Stations 0..N-1, readings of their bikes, trips between them and hourly weather."""

    name: str
    timezone: str
    start: pd.Timestamp                 # minute 0, in UTC
    station_ids: np.ndarray             # identifiers used by the operator
    station_names: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    racks: np.ndarray
    reading_minutes: np.ndarray         # time of each reading
    reading_bikes: np.ndarray           # bikes in [reading, station], UNKNOWN when missing
    trip_from: np.ndarray
    trip_to: np.ndarray
    trip_start: np.ndarray              # last reading with the bike at the first station
    trip_end: np.ndarray                # first reading with the bike at the other station
    trip_relocated: np.ndarray          # True when the operator moved the bike, not a user
    weather: dict = field(default_factory=dict)   # hourly arrays: temperature, rain, wind, condition
    features: dict = field(default_factory=dict)  # one array per station attribute
    holidays: tuple = ()                # local dates that are not working days
    known_bikes: bool = True            # False: only trips are known, and the single reading has usual numbers of bikes
    notes: dict = field(default_factory=dict)     # how the data were prepared

    def __post_init__(self):
        # Trips are always sorted by time
        if np.any(np.diff(self.trip_start) < 0):
            order = np.lexsort((self.trip_end, self.trip_start))
            for name in ('trip_from', 'trip_to', 'trip_start', 'trip_end', 'trip_relocated'):
                setattr(self, name, getattr(self, name)[order])

    @property
    def n_stations(self):
        return len(self.station_ids)

    @cached_property
    def end(self):
        """The minute of the last record: a reading or the end of a trip."""
        return int(max(self.reading_minutes.max(initial=0), self.trip_end.max(initial=0)))

    # Time

    @cached_property
    def _utc_offset(self):
        """Minutes to add to get the local clock, for every hour since the start (with a margin)."""
        hours = pd.date_range(self.start, periods=self.end // 60 + 24 * 60, freq='h', tz='UTC')
        local = hours.tz_convert(self.timezone).tz_localize(None)
        return ((local - hours.tz_localize(None)) / pd.Timedelta(minutes=1)).to_numpy().astype(np.int64)

    def local_minutes(self, minutes):
        """The same moments on the local clock, still in minutes since `start`."""
        minutes = np.asarray(minutes, dtype=np.int64)
        return minutes + self._utc_offset[minutes // 60]

    def local_time(self, minutes):
        """Local dates and times."""
        return self.start + pd.to_timedelta(self.local_minutes(minutes), unit='min')

    def minute(self, local_time):
        """Minute of a local date and time, e.g. minute('2023-06-01 05:00')."""
        moment = pd.Timestamp(local_time).tz_localize(self.timezone, ambiguous=True, nonexistent='shift_forward')
        return int((moment.tz_convert('UTC').tz_localize(None) - self.start) / pd.Timedelta(minutes=1))

    def hour_and_day_type(self, minutes):
        """Local hour (0-23) and whether it is a weekend or a holiday."""
        local = self.local_minutes(minutes) + self._midnight_offset
        day = local // 1440
        is_free = ((day + self.start.dayofweek) % 7 >= 5) | np.isin(day, self._holiday_numbers)
        return local % 1440 // 60, is_free

    @cached_property
    def _midnight_offset(self):
        return self.start.hour * 60 + self.start.minute

    @cached_property
    def _holiday_numbers(self):
        first_day = self.start.normalize()
        return np.array([(pd.Timestamp(date) - first_day).days for date in self.holidays], dtype=np.int64)

    # Space

    @cached_property
    def distance_km(self):
        """Straight-line distances between stations."""
        return distances_km(self.lat, self.lon)

    # State of the system

    def bikes_at(self, minute):
        """Bikes at stations at the given minute, before anybody takes a bike in this minute."""
        if not self.known_bikes:
            return self.reading_bikes[0].astype(np.int64)
        last = np.searchsorted(self.reading_minutes, minute, side='right') - 1
        if last < 0:
            raise ValueError("There are no readings before this moment")
        bikes = self.reading_bikes[last].astype(np.int64)
        for reading in range(last - 1, -1, -1):
            missing = bikes == UNKNOWN
            if not missing.any():
                break
            bikes[missing] = self.reading_bikes[reading][missing]
        bikes = np.maximum(bikes, 0)

        # Bikes that left between the reading and this minute
        left = slice(*np.searchsorted(self.trip_start, [self.reading_minutes[last], minute]))
        np.subtract.at(bikes, self.trip_from[left], 1)
        minutes, stations, changes = self.other_changes
        left = slice(*np.searchsorted(minutes, [self.reading_minutes[last], minute]))
        np.add.at(bikes, stations[left], np.minimum(changes[left], 0))
        return np.maximum(bikes, 0)

    @cached_property
    def other_changes(self):
        """Changes in the readings that no trip explains: (minutes, stations, changes).

        These are bikes rented and brought back to the same station, left on the street and picked up there, or
        taken to the workshop. Bikes disappear right after a reading and appear right before one, like in the
        trips, so replaying the trips together with these changes gives exactly the recorded readings.
        """
        if not self.known_bikes:
            return tuple(np.zeros(0, dtype=np.int64) for _ in range(3))
        return changes_without_trips(
            self.reading_minutes, self.reading_bikes, self.trip_from, self.trip_to, self.trip_start, self.trip_end
        )

    # Files

    def save(self, path):
        """Write everything to one compressed file."""
        info = {
            'name': self.name, 'timezone': self.timezone, 'start': str(self.start),
            'holidays': [str(date) for date in self.holidays], 'known_bikes': self.known_bikes, 'notes': self.notes,
            'features': list(self.features), 'weather': list(self.weather)
        }
        readings = np.vstack([self.reading_bikes[:1], np.diff(self.reading_bikes, axis=0)])
        np.savez_compressed(
            path,
            info=np.array(json.dumps(info, ensure_ascii=False)),
            station_ids=self.station_ids, station_names=self.station_names, lat=self.lat, lon=self.lon,
            racks=self.racks.astype(np.int16),
            # Differences between neighbouring values compress several times better than the values
            reading_steps=np.diff(self.reading_minutes, prepend=0).astype(np.int32),
            reading_changes=readings.T.astype(np.int16),
            trip_from=self.trip_from.astype(np.uint16), trip_to=self.trip_to.astype(np.uint16),
            trip_steps=np.diff(self.trip_start, prepend=0).astype(np.int32),
            trip_minutes=(self.trip_end - self.trip_start).astype(np.int32),
            trip_relocated=np.packbits(self.trip_relocated),
            **{f'weather_{name}': values for name, values in self.weather.items()},
            **{f'feature_{name}': values for name, values in self.features.items()}
        )

    @classmethod
    def load(cls, path):
        """Read a file written by save()."""
        with np.load(path) as data:
            info = json.loads(str(data['info']))
            trip_start = np.cumsum(data['trip_steps'], dtype=np.int64)
            return cls(
                name=info['name'], timezone=info['timezone'], start=pd.Timestamp(info['start']),
                station_ids=data['station_ids'], station_names=data['station_names'],
                lat=data['lat'], lon=data['lon'], racks=data['racks'].astype(np.int64),
                reading_minutes=np.cumsum(data['reading_steps'], dtype=np.int64),
                reading_bikes=np.cumsum(data['reading_changes'], axis=1, dtype=np.int16).T,
                trip_from=data['trip_from'].astype(np.int64), trip_to=data['trip_to'].astype(np.int64),
                trip_start=trip_start, trip_end=trip_start + data['trip_minutes'],
                trip_relocated=np.unpackbits(data['trip_relocated'], count=len(trip_start)).astype(bool),
                weather={name: data[f'weather_{name}'] for name in info['weather']},
                features={name: data[f'feature_{name}'] for name in info['features']},
                holidays=tuple(info['holidays']), known_bikes=info.get('known_bikes', True), notes=info['notes']
            )


def distances_km(lat, lon):
    """Straight-line distances between all points (haversine)."""
    lat, lon = np.radians(lat), np.radians(lon)
    half_chord = (np.sin((lat[:, None] - lat) / 2) ** 2
                  + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))


def changes_without_trips(reading_minutes, reading_bikes, trip_from, trip_to, trip_start, trip_end):
    """Compare the readings with the trips. See Dataset.other_changes."""
    n_readings, n_stations = reading_bikes.shape
    if n_readings < 2:
        return tuple(np.zeros(0, dtype=np.int64) for _ in range(3))

    # Bikes that trips bring to (+) and take from (-) each station before a given reading
    flow = np.zeros((n_readings + 1, n_stations), dtype=np.int32)
    leaves_before = np.searchsorted(reading_minutes, trip_start, side='right')
    arrives_before = np.searchsorted(reading_minutes, trip_end, side='left')
    np.add.at(flow, (leaves_before, trip_from), -1)
    np.add.at(flow, (np.minimum(arrives_before, n_readings), trip_to), 1)
    balance = np.cumsum(flow[:n_readings], axis=0)

    minutes, stations, changes = [], [], []
    for station in range(n_stations):
        known = np.nonzero(reading_bikes[:, station] != UNKNOWN)[0]
        change = np.diff(reading_bikes[known, station].astype(np.int64)) - np.diff(balance[known, station])
        before, after = reading_minutes[known[:-1]], reading_minutes[known[1:]]
        # When the station is missing from some readings, trips may need the bikes that came in the meantime
        gap = np.diff(known) > 1
        for sign, moment in ((-1, np.where(gap, after - 1, before)), (1, np.where(gap, before + 1, after))):
            chosen = np.sign(change) == sign
            minutes.append(moment[chosen])
            stations.append(np.full(chosen.sum(), station))
            changes.append(change[chosen])

    minutes, stations, changes = (np.concatenate(parts).astype(np.int64) for parts in (minutes, stations, changes))
    order = np.lexsort((stations, minutes))
    return minutes[order], stations[order], changes[order]
