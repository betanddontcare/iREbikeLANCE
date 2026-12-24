"""
Build the data set of the Warsaw system (Veturilo, 6 May - 29 November 2023) from the raw archives in `data`.

    python -m simulator.warsaw

The result is already in the repository, so this is only needed after a change in the cleaning.
"""

import json
import logging
import os
import zipfile

import numpy as np
import pandas as pd

from simulator.cleaning import (
    find_frozen_readings, group_trips, possible_trips, rebuild_trips, relocation_probability
)
from simulator.dataset import UNKNOWN, Dataset, distances_km

logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
WARSAW_FILE = os.path.join(DATA_DIR, 'warsaw_2023.npz')

TIMEZONE = 'Europe/Warsaw'
# Public holidays that fall in the period
HOLIDAYS = ('2023-06-08', '2023-08-15', '2023-11-01', '2023-11-11')


def open_archive(name):
    """Open the only file of a raw archive."""
    archive = zipfile.ZipFile(os.path.join(DATA_DIR, name))
    return archive.open(archive.namelist()[0])


def read_trips():
    """Raw trips: bike, stations and times. The file is too large for json.load, but each value has its own line."""
    columns = {'bike': [], 'from': [], 'to': [], 'departure_time': [], 'arrival_time': []}
    bike = None
    with open_archive('trips.zip') as lines:
        for line in lines:
            parts = line.split(b'"')
            if len(parts) == 5:
                name = parts[1].decode()
                columns[name].append(parts[3])
                if name == 'arrival_time':
                    columns['bike'].append(bike)
            elif len(parts) == 3:
                bike = int(parts[1])
    trips = pd.DataFrame({name: np.array(columns[name], dtype=np.int64) for name in ('bike', 'from', 'to')})
    for name, column in (('start', 'departure_time'), ('end', 'arrival_time')):
        trips[name] = np.array(columns[column]).astype('datetime64[m]')
    return trips


def read_readings():
    """Raw readings: times, station identifiers and the table of bikes [reading, station]."""
    times, stations, rows, places, bikes = [], {}, [], [], []
    with open_archive('stations.zip') as lines:
        for line in lines:
            parts = line.split(b'"')
            if len(parts) != 3:
                continue
            if b'{' in parts[2]:
                times.append(parts[1])
            else:
                rows.append(len(times) - 1)
                places.append(stations.setdefault(int(parts[1]), len(stations)))
                bikes.append(int(parts[2].strip(b' :,\n\r')))
    table = np.full((len(times), len(stations)), UNKNOWN, dtype=np.int16)
    table[rows, places] = bikes
    times = np.array([time.decode().replace(' ', 'T') for time in times], dtype='datetime64[m]')
    order = np.argsort(times)
    return times[order], np.array(list(stations)), table[order]


def read_weather(start, hours):
    """Mean weather of the city for every hour since `start` (UTC). The raw file uses the local clock."""
    with open_archive('weather.zip') as lines:
        table = pd.read_csv(
            lines, header=None, names=['time', 'lat', 'lon', 'temperature', 'condition', 'rain', 'wind'],
            parse_dates=['time']
        )
    hourly = table.groupby('time')[['temperature', 'rain', 'wind']].mean()
    hourly['condition'] = table.groupby('time')['condition'].agg(lambda names: names.mode().iloc[0])
    local = pd.date_range(start, periods=hours, freq='h', tz='UTC').tz_convert(TIMEZONE).tz_localize(None)
    hourly = hourly.reindex(local, method='nearest')
    weather = {name: hourly[name].to_numpy(np.float32).round(2) for name in ('temperature', 'rain', 'wind')}
    weather['condition'] = hourly['condition'].to_numpy(str)
    return weather


def read_stations(station_ids):
    """Names, places, racks and attributes of the stations."""
    with open_archive('output_1.zip') as file:
        places = {int(place['uid']): place for place in json.load(file)['stations_data']}
    with open_archive('bikeRacks.zip') as file:
        racks = {int(place['uid']): place['bikeRacks'] for place in json.load(file)}
    with open_archive('attributes.zip') as file:
        attributes = pd.DataFrame([place['properties'] for place in json.load(file)['features']]).set_index('uid')
    attributes = attributes.drop(columns=['lat', 'lon']).reindex(station_ids)
    return {
        'station_names': np.array([places[uid]['name'].strip() for uid in station_ids]),
        'lat': np.array([places[uid]['geoCoords']['lat'] for uid in station_ids]),
        'lon': np.array([places[uid]['geoCoords']['lng'] for uid in station_ids]),
        'racks': np.array([racks[uid] for uid in station_ids]),
        'features': {name: attributes[name].to_numpy(np.float32) for name in attributes}
    }


def describe_groups(origin, destination, start, end, group, readings, bikes, distance_km):
    """Traits of groups of bikes, as used by relocation_probability. Times are numbers of readings."""
    first = np.unique(group, return_index=True)[1]
    size = np.bincount(group)
    days = (readings[-1] - readings[0]) / 1440
    n_stations = distance_km.shape[0]

    # Everyday popularity of the route, without large groups
    route = origin * n_stations + destination
    popularity = np.bincount(route[size[group] < 4], minlength=n_stations ** 2) / days

    def companions(station, reading):
        together = station[first] * len(readings) + reading[first]
        _, load = np.unique(together, return_inverse=True)
        in_groups = np.where(size >= 2, size, 0)
        return np.bincount(load, in_groups)[load] - in_groups

    return {
        'bikes': size,
        'distance_km': distance_km[origin[first], destination[first]],
        'minutes': readings[end[first]] - readings[start[first]],
        'bikes_left': bikes[start[first], origin[first]],
        'bikes_found': bikes[np.maximum(end[first] - 1, 0), destination[first]],
        'popularity': popularity[route[first]],
        'companions': np.maximum(companions(origin, start), companions(destination, end))
    }


def build():
    """Read the raw archives, clean them and return the data set."""
    times, station_ids, bikes = read_readings()
    logger.info("Read %d readings of %d stations", len(times), len(station_ids))
    raw = read_trips()
    logger.info("Read %d trips", len(raw))

    # Frozen readings of the source
    local = pd.DatetimeIndex(times).tz_localize('UTC').tz_convert(TIMEZONE)
    period = local.month * 1000 + (local.dayofweek >= 5) * 100 + local.hour * 2 + local.minute // 30
    frozen = find_frozen_readings(bikes, np.asarray(period))
    logger.info("Frozen readings: %d", frozen.sum())
    raw_day = pd.DatetimeIndex(raw['start']).tz_localize('UTC').tz_convert(TIMEZONE).strftime('%Y-%m-%d')
    raw_trips_a_day = raw_day.value_counts()
    affected_days = pd.Series(local[frozen].strftime('%Y-%m-%d')).value_counts().sort_index()

    # Trips from the good readings only
    raw = raw.sort_values(['bike', 'start'])
    number = pd.Series(np.arange(len(station_ids)), index=station_ids)
    rebuilt = rebuild_trips(
        raw['bike'].to_numpy(), number[raw['from']].to_numpy(), number[raw['to']].to_numpy(),
        np.searchsorted(times, raw['start'].to_numpy('datetime64[m]')),
        np.searchsorted(times, raw['end'].to_numpy('datetime64[m]')), ~frozen
    )
    position = np.cumsum(~frozen) - 1  # numbers of the good readings
    times, bikes = times[~frozen], bikes[~frozen]
    for station, reading in ((0, 2), (1, 3)):
        rebuilt = rebuilt[possible_trips(rebuilt[:, station], position[rebuilt[:, reading]], bikes)]
    origin, destination = rebuilt[:, 0], rebuilt[:, 1]
    start, end = position[rebuilt[:, 2]], position[rebuilt[:, 3]]
    logger.info("Trips after rebuilding: %d", len(start))

    first_minute = pd.Timestamp(times[0]).normalize()
    readings = ((times - first_minute.to_datetime64()) / np.timedelta64(1, 'm')).astype(np.int64)
    stations = read_stations(station_ids)
    distance_km = distances_km(stations['lat'], stations['lon'])

    group = group_trips(origin, destination, readings[start], readings[end])
    probability = relocation_probability(
        describe_groups(origin, destination, start, end, group, readings, bikes, distance_km)
    )
    relocated = probability[group] > 0.5
    logger.info("Bikes moved by the operator: %d", relocated.sum())

    return Dataset(
        name='Warsaw, Veturilo 2023', timezone=TIMEZONE, start=first_minute, station_ids=station_ids, **stations,
        reading_minutes=readings, reading_bikes=bikes,
        trip_from=origin, trip_to=destination, trip_start=readings[start], trip_end=readings[end],
        trip_relocated=relocated, weather=read_weather(first_minute, int(readings[-1]) // 60 + 1), holidays=HOLIDAYS,
        notes={
            'raw_readings': int(len(frozen)), 'frozen_readings': int(frozen.sum()),
            'raw_trips': int(len(raw)), 'trips': int(len(start)), 'relocated_bikes': int(relocated.sum()),
            'relocations': int((probability > 0.5).sum()),
            'days_with_frozen_readings': {
                day: {'frozen_readings': int(count), 'raw_trips': int(raw_trips_a_day[day])}
                for day, count in affected_days.items()
            }
        }
    )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    dataset = build()
    dataset.save(WARSAW_FILE)
    logger.info("Saved %s (%.1f MB)", WARSAW_FILE, os.path.getsize(WARSAW_FILE) / 1e6)
