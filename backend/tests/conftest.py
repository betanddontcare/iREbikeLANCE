"""Shared test fixtures and configuration."""

import pytest
import numpy as np
import pandas as pd
import json
import os
import tempfile
import shutil
from unittest.mock import Mock

import evaluation
import runs

@pytest.fixture(scope="session")
def sample_reward_weights():
    """Sample reward weights for testing."""
    return {
        'step_penalty': -0.01,
        'dist_error_coef': -0.1,
        'move_cost_coef': -0.005,
        'empty_station_penalty': -0.2,
        'full_station_penalty': -0.2,
        'trip_failure_penalty': -1.0,
        'diversity_bonus': 0.05,
        'successful_trip_bonus': 0.01,
        'proactive_bonus': 0.02,
        'distance_cost_factor': -0.001
    }

@pytest.fixture
def temp_dir():
    """Create temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_bike_counts_data():
    """Sample bike counts data."""
    return {
        "2023-05-15 10:00:00": {
            "101": 5,
            "102": 8,
            "103": 3
        },
        "2023-05-15 10:15:00": {
            "101": 4,
            "102": 9,
            "103": 2
        }
    }

@pytest.fixture
def sample_station_info_data():
    """Sample station info data."""
    return {
        "stations_data": [
            {
                "uid": 101,
                "availabilityStatus": {"bikeRacks": 20},
                "geoCoords": {"lat": 52.2297, "lng": 21.0122}
            },
            {
                "uid": 102,
                "availabilityStatus": {"bikeRacks": 25},
                "geoCoords": {"lat": 52.2397, "lng": 21.0222}
            },
            {
                "uid": 103,
                "availabilityStatus": {"bikeRacks": 15},
                "geoCoords": {"lat": 52.2197, "lng": 21.0022}
            }
        ]
    }

def write_small_dataset(directory):
    """Write data files for four stations and three days (15-17 May 2023), in the format of the real ones.

    The busiest stations have the highest IDs: 900 and 800, then 200, then 100.
    """
    stations = {'100': 10, '200': 12, '800': 14, '900': 16}  # ID -> capacity
    days = ['2023-05-15', '2023-05-16', '2023-05-17']
    
    trips = {'bike1': [], 'bike2': []}
    for day in days:
        for hour in range(24):
            trips['bike1'].append({'from': '900', 'to': '800', 'departure_time': f'{day}T{hour:02d}:20:00'})
            trips['bike1'].append({'from': '800', 'to': '900', 'departure_time': f'{day}T{hour:02d}:40:00'})
        trips['bike2'].append({'from': '200', 'to': '900', 'departure_time': f'{day}T08:20:00'})
        trips['bike2'].append({'from': '900', 'to': '200', 'departure_time': f'{day}T17:20:00'})
        trips['bike2'].append({'from': '100', 'to': '200', 'departure_time': f'{day}T12:20:00'})
    
    bike_counts = {
        f'{day} {hour:02d}:{minute:02d}:00': {uid: 5 + i for i, uid in enumerate(stations)}
        for day in days for hour in range(24) for minute in (2, 17, 32, 47)
    }
    
    files = {
        'trips.json': trips,
        'stations.json': bike_counts,
        'output_1.json': {'stations_data': [
            {'uid': uid, 'name': f'Plac {uid}', 'availabilityStatus': {'bikeRacks': racks},
             'geoCoords': {'lat': 52.2 + i / 100, 'lng': 21.0}}
            for i, (uid, racks) in enumerate(stations.items())
        ]},
        'attributes.geojson': {'features': [
            {'properties': {'uid': int(uid), 'lat': 52.2, 'lon': 21.0, 'd_city_cen': 1000.0 * i, 'pop_2023': 100.0}}
            for i, uid in enumerate(stations)
        ]}
    }
    for name, content in files.items():
        (directory / name).write_text(json.dumps(content), encoding='utf-8')
    
    # The temperature is the hour of the day, plus 100 on the last day
    (directory / 'weather.csv').write_text(''.join(
        f'{day} {hour:02d}:00,52.2,21.0,{hour + 100 * (day == days[-1])},Cloudy,0.5,12.0\n'
        for day in days for hour in range(24)
    ), encoding='utf-8')
    
    return {name.split('.')[0]: str(directory / name) for name in [*files, 'weather.csv']}

@pytest.fixture
def small_dataset(tmp_path):
    """Paths of the small data files, by name."""
    return write_small_dataset(tmp_path)

def use_data_dir(monkeypatch, directory):
    """Make the application read its data files from the given directory."""
    for module in ('app', 'evaluation', 'benchmark'):
        monkeypatch.setattr(f'{module}.get_data_file_path',
                            lambda name, sub_dir='': os.path.join(directory, sub_dir, name))
    evaluation._load_test_data.cache_clear()

def save_run(models_dir, run_id, created='2026-01-01T10:00:00', **setup):
    """Save a finished training without training anything."""
    run_dir = models_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / runs.MODEL_FILE).write_bytes(b'model')
    (run_dir / runs.NORMALIZATION_FILE).write_bytes(b'statistics')
    runs.save_json(run_dir, runs.SETUP_FILE, {
        'station_uids': ['800', '900'], 'max_bikes_users': None, 'reward_weights': {'step_penalty': -0.003},
        'approach': {'algorithm': 'PPO'}, 'start_date': '2023-05-15', 'end_date': '2023-05-16',
        'total_timesteps': 2048, 'seed': 42, **setup
    })
    runs.save_json(run_dir, runs.RESULTS_FILE, {
        'created': created, 'success_rate_eval': 70.5, 'mean_reward': -3.5, 'avg_bikes_moved': 12.0,
        'training_duration': 61.0
    })
    return run_dir
