"""
Data of other cities.

    python -m simulator.convert folder city.npz

makes one data set from the files in the folder: trips, stations and, if they are known, bikes at stations and the
weather. Trips may be in the form published by many cities. docs/DATA.md describes the files.
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

from simulator.dataset import UNKNOWN, Dataset

logger = logging.getLogger(__name__)

# Names of columns in published files, after changing them to small letters with underscores
TRIPS = {
    'from': ('from', 'start_station_id', 'from_station_id', 'start_station_number', 'start_station_code', 'start_terminal'),
    'to': ('to', 'end_station_id', 'to_station_id', 'end_station_number', 'end_station_code', 'end_terminal'),
    'start': ('start', 'started_at', 'starttime', 'start_time', 'start_date'),
    'end': ('end', 'ended_at', 'stoptime', 'stop_time', 'end_time', 'end_date'),
    'from_name': ('from_name', 'start_station_name', 'from_station_name', 'start_station'),
    'to_name': ('to_name', 'end_station_name', 'to_station_name', 'end_station'),
    'from_lat': ('from_lat', 'start_lat', 'start_station_latitude'),
    'from_lon': ('from_lon', 'start_lng', 'start_station_longitude'),
    'to_lat': ('to_lat', 'end_lat', 'end_station_latitude'),
    'to_lon': ('to_lon', 'end_lng', 'end_station_longitude'),
    'relocated': ('relocated',)
}
STATIONS = {
    'id': ('id', 'station_id', 'uid', 'number'), 'name': ('name', 'station_name'), 'lat': ('lat', 'latitude'),
    'lon': ('lon', 'lng', 'longitude'), 'racks': ('racks', 'capacity', 'docks', 'dock_count', 'total_docks'),
    'bikes': ('bikes',)
}
READINGS = {
    'time': ('time', 'timestamp', 'last_reported', 'date'), 'station': ('station', 'station_id', 'id'),
    'bikes': ('bikes', 'num_bikes_available', 'num_vehicles_available', 'available_bikes')
}
WEATHER = {
    'time': ('time', 'timestamp', 'date'), 'temperature': ('temperature', 'temperature_2m', 'temp', 'temp_c'),
    'rain': ('rain', 'precipitation', 'precip_mm', 'prcp'), 'wind': ('wind', 'wind_speed', 'wind_speed_10m', 'wind_kph', 'wspd'),
    'condition': ('condition',)
}

LONGEST_TRIP = 24 * 60       # minutes; longer ones are lost bikes and mistakes
USUAL_RACKS = 20             # when nobody knows the number
MOST_UNKNOWN = 0.2           # share of trips that may refer to stations without a description
LONGEST_GAP = 15             # minutes between readings, see simulator/demand.py
SMALLEST_LOAD = 3            # so many bikes that appear or disappear at once were moved by the operator
LONGEST_HAUL = 12 * 60       # minutes that a bike may spend in a truck


def read_table(paths, columns, needed, what):
    """Rows of all files, with the columns renamed to the names used here."""
    tables = []
    for path in paths:
        with open(path, encoding='utf-8-sig') as file:
            head = [next(file, '') for _ in range(20)]
        # Some files, for example the weather from Open-Meteo, have a few other lines before the table
        starts = columns[needed[0]]
        header = next((number for number, line in enumerate(head) if clean_name(line.split(',')[0]) in starts), 0)
        table = pd.read_csv(path, dtype=str, encoding='utf-8-sig', skiprows=header, skip_blank_lines=False)
        table.columns = [clean_name(name) for name in table.columns]
        found = {}
        for name, options in columns.items():
            present = [option for option in options if option in table.columns]
            if present:
                found[name] = table[present[0]].str.strip()
        missing = [name for name in needed if name not in found]
        if missing:
            raise ValueError(f"{os.path.basename(path)} has no column for: {', '.join(missing)}. It has: {', '.join(table.columns)}")
        tables.append(pd.DataFrame(found))
    if not tables:
        raise ValueError(f"There is no file with {what}")
    return pd.concat(tables, ignore_index=True)


def clean_name(name):
    """'Start Time (UTC)' -> 'start_time'"""
    return str(name).split('(')[0].strip().strip('"').lower().replace(' ', '_').strip('_')


def to_utc(times, timezone):
    """Moments in UTC. Times without a zone are on the local clock."""
    first = times.dropna().iloc[0] if times.notna().any() else ''
    has_zone = str(first).strip().endswith('Z') or pd.Timestamp(first).tzinfo is not None
    if has_zone:
        return pd.to_datetime(times, utc=True, errors='coerce', format='ISO8601').dt.tz_localize(None)
    parsed = pd.to_datetime(times, errors='coerce', format='mixed')
    local = parsed.dt.tz_localize(timezone, ambiguous=np.ones(len(parsed), dtype=bool), nonexistent='shift_forward')
    return local.dt.tz_convert('UTC').dt.tz_localize(None)


def read_stations(folder, trips):
    """Stations from stations.csv, from station_information.json of GBFS, or only from the trips."""
    path, gbfs = os.path.join(folder, 'stations.csv'), os.path.join(folder, 'station_information.json')
    if os.path.exists(path):
        stations = read_table([path], STATIONS, ('id', 'lat', 'lon'), 'stations')
    elif os.path.exists(gbfs):
        with open(gbfs, encoding='utf-8') as file:
            stations = gbfs_stations(json.load(file), set(trips['from'].dropna()))
    else:
        stations = stations_of_trips(trips)
    for name in ('lat', 'lon', 'racks', 'bikes'):
        if name in stations:
            stations[name] = pd.to_numeric(stations[name], errors='coerce')
    stations = stations.dropna(subset=['id', 'lat', 'lon']).drop_duplicates('id')
    if 'name' not in stations:
        stations['name'] = stations['id']
    stations['name'] = stations['name'].fillna(stations['id'])
    return stations.reset_index(drop=True)


def text_of(value):
    """A text of GBFS: plain in version 2, a list of translations in version 3."""
    if isinstance(value, list):
        return value[0]['text'] if value else ''
    return value


def gbfs_stations(content, wanted):
    """Stations of a GBFS file. Trips may use other identifiers than GBFS, so the best matching field is chosen."""
    rows = pd.DataFrame([{
        'station_id': str(station['station_id']), 'short_name': str(text_of(station.get('short_name')) or ''),
        'name': text_of(station.get('name')), 'lat': station['lat'], 'lon': station['lon'], 'racks': station.get('capacity')
    } for station in content['data']['stations']])
    best = max(('station_id', 'short_name', 'name'), key=lambda field: rows[field].isin(wanted).sum())
    return rows.assign(id=rows[best])[['id', 'name', 'lat', 'lon', 'racks']]


def stations_of_trips(trips):
    """Stations known only from trips: the most frequent name and the middle of all recorded places."""
    needed = ('from_lat', 'from_lon', 'to_lat', 'to_lon')
    if not all(name in trips for name in needed):
        raise ValueError("Without stations.csv the trips need coordinates of stations")
    ends = [trips[[f'{side}{suffix}' for suffix in ('', '_name', '_lat', '_lon') if f'{side}{suffix}' in trips]] for side in ('from', 'to')]
    places = pd.concat([part.rename(columns=lambda name: name.split('_')[-1] if '_' in name else 'id') for part in ends])
    places['lat'], places['lon'] = (pd.to_numeric(places[name], errors='coerce') for name in ('lat', 'lon'))
    groups = places.dropna(subset=['id']).groupby('id')
    stations = groups[['lat', 'lon']].median()
    if 'name' in places:
        stations['name'] = groups['name'].agg(lambda names: names.mode().iloc[0] if names.notna().any() else None)
    return stations.reset_index()


def read_readings(folder, start, number, timezone):
    """Minutes and a table of bikes from readings*.csv, or None when there are none."""
    paths = sorted(glob.glob(os.path.join(folder, 'readings*.csv')))
    if not paths:
        return None
    rows = read_table(paths, READINGS, ('time', 'station', 'bikes'), 'readings')
    minute = ((to_utc(rows['time'], timezone) - start) / pd.Timedelta(minutes=1)).round()
    station, bikes = rows['station'].map(number), pd.to_numeric(rows['bikes'], errors='coerce')
    good = minute.notna() & station.notna() & bikes.notna() & (minute >= 0)
    minutes, place = np.unique(minute[good].astype(np.int64), return_inverse=True)
    if len(minutes) < 2 or np.median(np.diff(minutes)) > LONGEST_GAP:
        raise ValueError(f"Bikes at stations must be known at least every {LONGEST_GAP} minutes")
    table = np.full((len(minutes), len(number)), UNKNOWN, dtype=np.int16)
    table[place, station[good].astype(np.int64)] = bikes[good].astype(np.int64)
    if (table[0] == UNKNOWN).any():  # the first known number of bikes
        for column in np.nonzero(table[0] == UNKNOWN)[0]:
            known = np.nonzero(table[:, column] != UNKNOWN)[0]
            table[0, column] = table[known[0], column] if len(known) else 0
    return minutes, table


def read_weather(folder, start, hours, timezone):
    """Hourly weather from weather.csv, or nothing."""
    path = os.path.join(folder, 'weather.csv')
    if not os.path.exists(path):
        return {}
    rows = read_table([path], WEATHER, ('time', 'temperature', 'rain', 'wind'), 'weather')
    rows.index = to_utc(rows['time'], timezone)
    numbers = rows[['temperature', 'rain', 'wind']].apply(pd.to_numeric, errors='coerce')
    clock = pd.date_range(start, periods=hours, freq='h')
    hourly = numbers[numbers.index.notna()].groupby(level=0).mean().dropna().reindex(clock, method='nearest')
    if hourly.isna().any(axis=None):
        raise ValueError("weather.csv has no numbers")
    weather = {name: hourly[name].to_numpy(np.float32) for name in hourly}
    condition = pd.Series('', index=clock)
    if 'condition' in rows:
        named = rows.loc[rows.index.notna(), 'condition'].groupby(level=0).first()
        condition = named.reindex(clock, method='nearest').fillna('')
    weather['condition'] = condition.to_numpy('U60')
    return weather


def find_relocations(dataset):
    """Bikes moved by the operator, as trips: (from, to, start, end).

    Many bikes that disappear at once from one station and later appear at another were in a truck. The bikes that
    were taken first are also left first. What does not fit stays among the other changes of the data set.
    """
    minutes, stations, changes = dataset.other_changes
    moved, waiting = [], []
    for minute, station, change in zip(minutes.tolist(), stations.tolist(), changes.tolist()):
        if change <= -SMALLEST_LOAD:
            waiting.append([minute, station, -change])
        elif change >= SMALLEST_LOAD:
            waiting = [load for load in waiting if load[2] > 0 and minute - load[0] <= LONGEST_HAUL]
            for load in waiting:
                bikes = min(change, load[2]) if load[1] != station else 0
                moved += [(load[1], station, load[0], max(minute, load[0] + 1))] * bikes
                change, load[2] = change - bikes, load[2] - bikes
    return np.array(moved, dtype=np.int64).reshape(-1, 4)


def convert(folder):
    """Read the files in the folder and return the data set."""
    with open(os.path.join(folder, 'system.json'), encoding='utf-8') as file:
        system = json.load(file)
    timezone = system['timezone']
    trips = read_table(sorted(glob.glob(os.path.join(folder, 'trips*.csv'))), TRIPS, ('from', 'to', 'start', 'end'), 'trips')
    logger.info("Trips in the files: %d", len(trips))
    stations = read_stations(folder, trips)
    number = pd.Series(np.arange(len(stations)), index=stations['id'])

    begins, ends = to_utc(trips['start'], timezone), to_utc(trips['end'], timezone)
    origin, destination = trips['from'].map(number), trips['to'].map(number)
    complete = trips[['from', 'to']].notna().all(axis=1) & begins.notna() & ends.notna()
    unknown = complete & (origin.isna() | destination.isna())
    if complete.sum() == 0:
        raise ValueError("No trip has both stations and both times")
    if unknown.sum() > MOST_UNKNOWN * complete.sum():
        example = trips.loc[unknown, 'from'].iloc[0]
        raise ValueError(f"{unknown.sum() / complete.sum():.0%} of trips refer to unknown stations, for example '{example}'. "
                         f"Stations have identifiers such as '{stations['id'].iloc[0]}'")
    minutes = (ends - begins) / pd.Timedelta(minutes=1)
    good = complete & ~unknown & (minutes >= 1) & (minutes <= LONGEST_TRIP)
    start = begins[good].min().normalize()

    def minute_of(times):
        return ((times[good] - start) / pd.Timedelta(minutes=1)).to_numpy()

    trip_start, trip_end = np.floor(minute_of(begins)).astype(np.int64), np.ceil(minute_of(ends)).astype(np.int64)
    trip_from, trip_to = origin[good].to_numpy(np.int64), destination[good].to_numpy(np.int64)
    relocated = np.zeros(len(trip_start), dtype=bool)
    if 'relocated' in trips:
        relocated = trips.loc[good, 'relocated'].fillna('0').str.lower().isin(['1', 'true', 'yes']).to_numpy()

    readings = read_readings(folder, start, number, timezone)
    racks = stations['racks'] if 'racks' in stations else pd.Series(np.nan, index=stations.index)
    no_racks = int(racks.isna().sum())
    if readings is None:
        racks = racks.fillna(USUAL_RACKS).to_numpy(np.int64)
        usual = stations['bikes'].to_numpy() if 'bikes' in stations else np.full(len(stations), np.nan)
        readings = np.array([0]), np.where(np.isnan(usual), racks // 2, np.nan_to_num(usual)).astype(np.int16)[None]
        inside = np.ones(len(trip_start), dtype=bool)
    else:
        racks = racks.fillna(pd.Series(np.maximum(readings[1].max(axis=0), 5))).to_numpy(np.int64)
        inside = (trip_start >= readings[0][0]) & (trip_end <= readings[0][-1])
    last = int(max(readings[0][-1], trip_end[inside].max()))

    dataset = Dataset(
        name=system['name'], timezone=timezone, start=start, station_ids=stations['id'].to_numpy(str),
        station_names=stations['name'].to_numpy(str), lat=stations['lat'].to_numpy(float), lon=stations['lon'].to_numpy(float),
        racks=racks, reading_minutes=readings[0], reading_bikes=readings[1], trip_from=trip_from[inside], trip_to=trip_to[inside],
        trip_start=trip_start[inside], trip_end=trip_end[inside], trip_relocated=relocated[inside],
        weather=read_weather(folder, start, last // 60 + 1, timezone), holidays=tuple(system.get('holidays', ())),
        known_bikes=len(readings[0]) > 1,
        notes={
            'trips_in_files': len(trips), 'trips': int(inside.sum()), 'trips_with_unknown_stations': int(unknown.sum()),
            'stations_without_racks': no_racks, 'bikes_only_in_racks': bool(system.get('bikes_only_in_racks', False)),
            'currency': system.get('currency', 'EUR')
        }
    )
    if dataset.known_bikes and not relocated.any():
        dataset = with_relocations(dataset)
    return dataset


def with_relocations(dataset):
    """The same data with the work of the operator found in the readings."""
    moved = find_relocations(dataset)
    logger.info("Bikes moved by the operator: %d", len(moved))
    joined = {name: np.concatenate([getattr(dataset, f'trip_{name}'), column])
              for name, column in zip(('from', 'to', 'start', 'end'), moved.T)}
    return Dataset(**{
        **{name: value for name, value in dataset.__dict__.items() if name in Dataset.__dataclass_fields__},
        **{f'trip_{name}': values for name, values in joined.items()},
        'trip_relocated': np.concatenate([dataset.trip_relocated, np.ones(len(moved), dtype=bool)]),
        'notes': {**dataset.notes, 'relocated_bikes': len(moved)}
    })


def describe(dataset):
    """What is in the data, in a few lines."""
    first, last = dataset.local_time([int(dataset.reading_minutes[0]), dataset.end]).strftime('%Y-%m-%d')
    users = int((~dataset.trip_relocated).sum())
    lines = [
        f"{dataset.name}: {dataset.n_stations} stations, {first} - {last}",
        f"Trips of users: {users:,} (in the files: {dataset.notes['trips_in_files']:,})",
        f"Bikes moved by the operator: {int(dataset.trip_relocated.sum()):,}" if dataset.known_bikes
        else "Bikes at stations are not known: the demand is only the recorded trips, and the work of the operator is unknown",
        "Hourly weather: " + ("yes" if dataset.weather else "no")
    ]
    if dataset.notes['stations_without_racks']:
        lines.append(f"Stations without a known number of racks: {dataset.notes['stations_without_racks']}")
    return '\n'.join(lines)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog='python -m simulator.convert', description='Make a data set of another city.')
    parser.add_argument('folder', help='folder with system.json, trips*.csv and other files (docs/DATA.md)')
    parser.add_argument('target', help='the data set to write, for example data/oslo.npz')
    options = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        dataset = convert(options.folder)
    except (OSError, KeyError, ValueError) as error:
        reason = f"system.json has no '{error.args[0]}'" if isinstance(error, KeyError) else error
        print(f'Error: {reason}', file=sys.stderr)
        return 1
    dataset.save(options.target)
    print(describe(dataset))
    return 0


if __name__ == '__main__':
    sys.exit(main())
