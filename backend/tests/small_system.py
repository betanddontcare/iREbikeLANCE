"""Small artificial bike-sharing systems for tests of the simulator."""

import numpy as np
import pandas as pd

from simulator.dataset import Dataset
from simulator.demand import Demand


def make_dataset(bikes, trips=(), relocated=None, spacing_km=1.0, racks=10, step=5, start='2023-06-05 00:00', **changes):
    """Stations in one line, with readings every `step` minutes.

    bikes: rows of readings (one number per station); trips: (from, to, start, end) in minutes.
    """
    bikes = np.atleast_2d(np.array(bikes, dtype=np.int16))
    n_readings, n_stations = bikes.shape
    trips = np.array(trips, dtype=np.int64).reshape(-1, 4)
    values = dict(
        name='Test', timezone='Europe/Warsaw', start=pd.Timestamp(start),
        station_ids=np.arange(n_stations) + 100, station_names=np.array([f'Station {i}' for i in range(n_stations)]),
        lat=np.full(n_stations, 52.0) + np.arange(n_stations) * spacing_km / 111.195, lon=np.full(n_stations, 21.0),
        racks=np.full(n_stations, racks), reading_minutes=np.arange(n_readings) * step, reading_bikes=bikes,
        trip_from=trips[:, 0], trip_to=trips[:, 1], trip_start=trips[:, 2], trip_end=trips[:, 3],
        trip_relocated=np.zeros(len(trips), dtype=bool) if relocated is None else np.array(relocated, dtype=bool)
    )
    values.update(changes)
    return Dataset(**values)


def make_demand(requests, usable=(0, 1)):
    """Requests given as (from, to, start, duration)."""
    requests = np.array(sorted(requests, key=lambda request: request[2]), dtype=np.int64).reshape(-1, 4)
    return Demand(*requests.T, usable=np.array(usable, dtype=float), source='test')
