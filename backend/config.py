"""
Configuration and constants for bike sharing RL application.
"""

import os

# Saved with every training: the results of different versions should not be compared (see CHANGELOG.md)
VERSION = '2.0.0-dev'

# Optimal reward weights from research paper (Table 5)
OPTIMAL_REWARD_WEIGHTS = {
    'step_penalty': -0.003,
    'dist_error_coef': -0.12,
    'move_cost_coef': -0.003,
    'empty_station_penalty': -0.25,
    'full_station_penalty': -0.25,
    'trip_failure_penalty': -1.5,
    'diversity_bonus': 0.03,
    'successful_trip_bonus': 0.02,
    'proactive_bonus': 0.01,
    'distance_cost_factor': -0.002
}

# Training configuration
TRAINING_CONFIG = {
    'optimal_training_period': {
        'start': '2023-05-15',
        'end': '2023-11-15'
    },
    'test_period': {
        'start': '2023-11-16', 
        'end': '2023-11-22'
    },
    'default_stations': 100,
    'default_timesteps': 100000,
    'time_step_minutes': 15,
    'max_episode_length': 96,
    'max_bikes_per_station': 50
}

# How the agent learns. The first set is the method described in the SoftwareX article; the settings can also
# be combined freely (see "Learning approaches" in README.md).
APPROACH_PRESETS = {
    'article': {
        'name': 'Article',
        'description': 'The method from the SoftwareX article: the agent chooses any pair of stations.',
        'steps': 100000,
        'settings': {
            'action_space': 'all',        # 'all': any pair of stations, 'candidates': the most promising ones
            'n_candidates': 10,           # candidates: how many sources and how many destinations
            'reward_mode': 'configured',  # 'configured': as weighted, 'gain': over the same day without moves
            'algorithm': 'PPO',           # 'PPO' or 'A2C'
            'learning_rate': 0.0003,
            'gamma': 0.99,                # discount factor: how much the later effects of a move count
            'n_envs': 1,                  # simulations run side by side
            'rollout_steps': 2048,        # steps collected, in all simulations together, before each update
            'batch_size': 64,             # only PPO
            'use_weather': True,          # what the agent sees besides stations, bikes and time
            'use_forecast': True
        }
    },
    'candidates': {
        'name': 'Candidate stations',
        'description': ('The agent chooses among the largest expected surpluses and shortages and is rewarded '
                        'for the gain over a day without moves.'),
        'steps': 500000,
        'settings': {
            'action_space': 'candidates',
            'n_candidates': 10,
            'reward_mode': 'gain',
            'algorithm': 'PPO',
            'learning_rate': 0.0003,
            'gamma': 0.9,
            'n_envs': 8,
            'rollout_steps': 8192,
            'batch_size': 512,
            'use_weather': True,
            'use_forecast': True
        }
    }
}

# File paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'data'))
SNAPSHOTS_JSON_SUBDIR = 'snapshots_json_data'
TRAINED_MODELS_SUBDIR = 'trained_models'

# Weather condition mapping
WEATHER_MAPPING = {
    'Clear': 0, 'Sunny': 1, 'Partly cloudy': 2, 'Cloudy': 3, 'Overcast': 4,
    'Patchy rain possible': 5, 'Moderate rain at times': 6, 'Heavy rain at times': 7,
    'Moderate or heavy rain shower': 8
}

# How far ahead the agent sees the expected demand. Two hours gave the best results on the training period
# for a simple rule: move bikes from the station with the largest expected surplus to the largest shortage.
DEMAND_FORECAST_HOURS = 2

# weather.csv has no header row: hourly records for a grid of points over the city
WEATHER_COLUMNS = ['timestamp', 'lat', 'lng', 'temperature', 'condition', 'precipitation', 'wind_speed']

# Required data files
REQUIRED_FILES = {
    "trips": ('trips.json', 'Trip data'),
    "bike_counts": ('stations.json', 'Station bike counts'),
    "station_info": ('output_1.json', 'Station information'),
    "attributes": ('attributes.geojson', 'Station attributes'),
    "weather": ('weather.csv', 'Weather data')
}

# API configuration
API_CONFIG = {
    # Only this computer; '0.0.0.0' would open the API to the whole local network (a container needs it)
    'host': os.environ.get('IREBIKE_HOST', '127.0.0.1'),
    'port': int(os.environ.get('IREBIKE_PORT', 5000)),
    'debug': False,  # True enables a debugger that can run code on this computer: never use it with '0.0.0.0'
    'threaded': True
}

# Pages allowed to call the API: the frontend opened on this computer, on any port
CORS_ORIGINS = [r'^https?://(localhost|127\.0\.0\.1)(:\d+)?$']

# Logging configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(levelname)s - %(processName)s - %(threadName)s - %(message)s',
    'log_file': 'app.log'
}