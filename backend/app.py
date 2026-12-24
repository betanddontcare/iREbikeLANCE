"""
Main Flask application for bike sharing RL system.
"""

import os
import sys
import json
import time
import threading
import multiprocessing
import functools
import tempfile
import logging
from datetime import datetime, timedelta
from queue import Empty

import pandas as pd
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# Import our modules
from config import (
    OPTIMAL_REWARD_WEIGHTS, TRAINING_CONFIG, DATA_DIR, 
    SNAPSHOTS_JSON_SUBDIR, TRAINED_MODELS_SUBDIR, REQUIRED_FILES,
    API_CONFIG, CORS_ORIGINS, LOGGING_CONFIG
)
from utils import (
    setup_logging, get_data_file_path, find_closest_timestamp,
    validate_date_range, convert_max_bikes_param, build_distance_matrix
)
from data_processing import (
    build_station_capacity_mapping, count_trips,
    load_and_process_data_with_date_range, load_weather_data
)
from training import (
    train_with_distance_awareness_with_debug, compare_models_baseline_vs_user,
    load_training_setup
)
from environment import BikeSharingEnv

# Initialize Flask app
app = Flask(__name__)
CORS(app, origins=CORS_ORIGINS, expose_headers=['Content-Disposition'])

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

startup_time = time.time()
logger.info(f"Flask app initialized. Working directory: {os.getcwd()}")
logger.info(f"Data directory: {DATA_DIR}")

# Global state variables
training_state = {
    'is_training': False,
    'status': 'idle',  # idle, training, completed, failed or cancelled
    'error': None,
    'progress': 0,
    'results': None,
    'log_messages': [],
    'metrics': {},
    'training_metrics': {}
}

real_data = {
    'stations': {}, 'weather': pd.DataFrame(), 'trips_count': 0, 'bike_racks': {},
    'available_snapshot_timestamps': [], 'loaded_attributes': False,
    'loading_in_progress': False, 'load_errors': []
}

# Training runs in a fresh process, never in a copy of this multi-threaded server
mp_context = multiprocessing.get_context('spawn')

# The current training run; training_lock guards it together with training_state
current_job = None
training_lock = threading.Lock()

def check_static_data_loaded(func):
    """Decorator to check if static data is loaded before processing requests."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not real_data['loaded_attributes']:
            if real_data['loading_in_progress']:
                return jsonify({
                    'message': 'Core application data is currently loading. Please try again in a moment.'
                }), 503
            else:
                return jsonify({
                    'error': 'Core application data not loaded or loading failed.',
                    'load_errors': real_data.get('load_errors', ['Core data loading not initiated or failed.'])
                }), 503
        return func(*args, **kwargs)
    return wrapper

def _load_static_data_blocking():
    """Load static data from files (runs in background thread)."""
    global real_data
    logger.info("Starting to load static real data from files...")
    real_data['load_errors'] = []
    
    # The repository keeps the data packed, so on a fresh copy these files are missing
    data_files = ['bikeRacks.json'] + [filename for filename, _ in REQUIRED_FILES.values()]
    missing_files = [filename for filename in data_files if not os.path.exists(get_data_file_path(filename))]
    if missing_files:
        error_msg = (f"Missing data files: {', '.join(missing_files)}. Unpack the archives in backend/data "
                     f"(see README.md) and restart the backend.")
        logger.error(error_msg)
        real_data['load_errors'].append(error_msg)

    # Load bikeRacks (station capacities)
    bike_racks_path = get_data_file_path('bikeRacks.json')
    if os.path.exists(bike_racks_path):
        try:
            with open(bike_racks_path, 'r', encoding='utf-8') as f:
                bike_racks_data = json.load(f)
            for rack in bike_racks_data:
                station_id = str(rack.get('uid'))
                bike_racks_value = rack.get('bikeRacks')
                if station_id and bike_racks_value is not None:
                    real_data['bike_racks'][station_id] = bike_racks_value
            logger.info(f"Loaded {len(real_data['bike_racks'])} station capacities")
        except Exception as e:
            error_msg = f"Error loading bike racks capacity: {e}"
            logger.error(error_msg)
            real_data['load_errors'].append(error_msg)
    else:
        logger.warning(f"Missing bike racks capacity file: {bike_racks_path}")

    # Load valid station IDs from snapshots
    snapshots_dir_full_path = get_data_file_path(SNAPSHOTS_JSON_SUBDIR)
    valid_snapshot_station_ids = set()
    
    if os.path.exists(snapshots_dir_full_path) and os.path.isdir(snapshots_dir_full_path):
        logger.info("Scanning snapshots to identify valid station IDs...")
        snapshot_files = [f for f in os.listdir(snapshots_dir_full_path) if f.endswith('.json')]
        
        for filename in snapshot_files[:5]:
            try:
                snapshot_path = os.path.join(snapshots_dir_full_path, filename)
                with open(snapshot_path, 'r', encoding='utf-8') as f:
                    snapshot_data = json.load(f)
                
                for station_id in snapshot_data.keys():
                    valid_snapshot_station_ids.add(str(station_id))
                    
            except Exception as e:
                logger.warning(f"Error reading snapshot {filename}: {e}")
                continue
        
        logger.info(f"Found {len(valid_snapshot_station_ids)} valid station IDs from snapshots")

    # Load station attributes with filtering
    attributes_path = get_data_file_path('attributes.geojson')
    if os.path.exists(attributes_path):
        try:
            with open(attributes_path, 'r', encoding='utf-8') as f:
                stations_geojson = json.load(f)
            features = stations_geojson.get('features', [])
            
            stations_loaded = 0
            stations_skipped = 0
            
            for feature in features:
                props = feature.get('properties', {})
                station_id = str(props.get('uid'))
                if not station_id: 
                    continue

                station_exists_in_bikeracks = station_id in real_data['bike_racks']
                station_exists_in_snapshots = station_id in valid_snapshot_station_ids
                
                if not (station_exists_in_bikeracks or station_exists_in_snapshots):
                    stations_skipped += 1
                    continue

                capacity = real_data['bike_racks'].get(station_id)
                if capacity is None:
                    if station_exists_in_snapshots:
                        capacity = 20
                        logger.warning(f"Station {station_id} missing in bikeRacks - using default capacity 20")
                    else:
                        continue

                real_data['stations'][station_id] = {
                    'id': station_id,
                    'lat': props.get('lat', 0.0),
                    'lng': props.get('lon', 0.0),
                    'name': props.get('name', f"Station-{station_id}"),
                    'capacity': capacity,
                    'poi_distances': {
                        'metro': props.get('d_metro_st', props.get('d_metro', 0)) / 1000,
                        'bus_tram': props.get('d_bus_tram', 0) / 1000,
                        'railway': props.get('d_railway', 0) / 1000,
                        'university': props.get('d_academy', props.get('d_university', 0)) / 1000,
                        'mall': props.get('d_shop_cen', props.get('d_mall', 0)) / 1000,
                        'city_center': props.get('d_city_cen', 0) / 1000
                    },
                    'population': props.get('pop_2023')
                }
                stations_loaded += 1
                
            logger.info(f"Loaded {stations_loaded} valid station attributes")
            logger.info(f"Skipped {stations_skipped} stations not found in bikeRacks or snapshots")
            
        except Exception as e:
            error_msg = f"Error loading station attributes: {e}"
            logger.error(error_msg)
            real_data['load_errors'].append(error_msg)

    # Load weather data
    weather_path = get_data_file_path('weather.csv')
    if os.path.exists(weather_path):
        try:
            real_data['weather'] = load_weather_data(weather_path)
        except Exception as e:
            error_msg = f"Error loading weather data: {e}"
            logger.error(error_msg)
            real_data['load_errors'].append(error_msg)

    # Count trips. The server only reports their number; the training process loads them itself
    trips_path = get_data_file_path('trips.json')
    if os.path.exists(trips_path):
        try:
            real_data['trips_count'] = count_trips(trips_path)
            logger.info(f"Found {real_data['trips_count']} trips")
        except Exception as e:
            error_msg = f"Error reading trip data: {e}"
            logger.error(error_msg)
            real_data['load_errors'].append(error_msg)

    # Scan available snapshot files
    real_data['available_snapshot_timestamps'] = []
    if os.path.exists(snapshots_dir_full_path) and os.path.isdir(snapshots_dir_full_path):
        for filename in os.listdir(snapshots_dir_full_path):
            if filename.endswith(".json"):
                try:
                    base_name = filename.replace(".json", "")
                    date_part, time_part_dashed = base_name.split("_")
                    time_part_colonned = time_part_dashed.replace("-", ":", 2) 
                    timestamp_str_original_format = f"{date_part} {time_part_colonned}"
                    datetime.strptime(timestamp_str_original_format, '%Y-%m-%d %H:%M:%S')
                    real_data['available_snapshot_timestamps'].append(timestamp_str_original_format)
                except ValueError:
                    logger.warning(f"Could not parse timestamp from snapshot filename: '{filename}'")
        real_data['available_snapshot_timestamps'].sort()
        logger.info(f"Found {len(real_data['available_snapshot_timestamps'])} snapshot files")
    
    if not real_data['available_snapshot_timestamps']:
        error_msg = (f"No station snapshots found. Unpack the archive in backend/data/{SNAPSHOTS_JSON_SUBDIR} "
                     f"(see README.md) and restart the backend.")
        logger.error(error_msg)
        real_data['load_errors'].append(error_msg)

    # Without stations or their snapshots there is nothing to show or to train on
    if real_data['stations'] and real_data['available_snapshot_timestamps']:
        real_data['loaded_attributes'] = True
        logger.info("Static real data considered loaded.")
    else:
        logger.error(f"Static real data loading failed. Errors: {real_data['load_errors']}")
    
    real_data['loading_in_progress'] = False
    logger.info("Static data loading process finished.")

def load_real_data_async():
    """Start background loading of static data."""
    global real_data
    if real_data['loading_in_progress'] or real_data['loaded_attributes']:
        logger.info("Static data loading already in progress or completed.")
        return

    real_data['loading_in_progress'] = True
    real_data['loaded_attributes'] = False
    real_data['stations'].clear()
    real_data['weather'] = pd.DataFrame()
    real_data['trips_count'] = 0
    real_data['bike_racks'].clear()
    real_data['available_snapshot_timestamps'] = []
    real_data['load_errors'] = []

    logger.info("Starting background static data loading thread...")
    thread = threading.Thread(target=_load_static_data_blocking, name="StaticDataLoadingThread")
    thread.daemon = True
    thread.start()

def run_rl_training_process(config_from_frontend, status_queue):
    """Modified training process with reward weights configuration."""
    try:
        training_start_time = time.time()
        process_name = multiprocessing.current_process().name
        logger.info(f"[{process_name}] Starting training process with custom reward weights")
        
        status_queue.put({
            'status': 'initializing', 
            'progress': 1, 
            'message': 'Initializing training system with custom reward weights...'
        })

        # File paths
        file_paths = {}
        missing_files = []
        
        for key, (filename, description) in REQUIRED_FILES.items():
            path = get_data_file_path(filename)
            file_paths[key] = path
            if not os.path.exists(path):
                missing_files.append(f"{description} ({filename})")
                logger.error(f"[{process_name}] Missing file: {path}")
            else:
                file_size = os.path.getsize(path) / (1024*1024)  # MB
                logger.info(f"[{process_name}] Found {description}: {path} ({file_size:.1f} MB)")
        
        if missing_files:
            msg = f"Missing required data files: {', '.join(missing_files)}"
            logger.error(f"[{process_name}] {msg}")
            status_queue.put({'status': 'error', 'message': msg})
            return

        status_queue.put({
            'status': 'data_preparation', 
            'progress': 1, 
            'message': 'All required files found. Preparing custom reward weights...'
        })

        # Prepare custom reward weights from frontend config
        custom_reward_weights = {}
        reward_weights_config = config_from_frontend.get('rewardWeights', {})
        
        weight_mapping = {
            'stepPenalty': 'step_penalty',
            'distErrorCoef': 'dist_error_coef',
            'moveCostCoef': 'move_cost_coef',
            'emptyStationPenalty': 'empty_station_penalty',
            'fullStationPenalty': 'full_station_penalty',
            'tripFailurePenalty': 'trip_failure_penalty',
            'diversityBonus': 'diversity_bonus',
            'successfulTripBonus': 'successful_trip_bonus',
            'proactiveBonus': 'proactive_bonus',
            'distanceCostFactor': 'distance_cost_factor'
        }
        
        for frontend_key, backend_key in weight_mapping.items():
            if frontend_key in reward_weights_config:
                custom_reward_weights[backend_key] = float(reward_weights_config[frontend_key])
            else:
                custom_reward_weights[backend_key] = OPTIMAL_REWARD_WEIGHTS[backend_key]
        
        logger.info(f"[{process_name}] Using custom reward weights: {custom_reward_weights}")

        # Convert max bikes parameter
        max_bikes_users_param = convert_max_bikes_param(config_from_frontend.get('maxBikes', 'all'))

        training_params = {
            'json_trips_path': file_paths['trips'],
            'json_bike_counts_path': file_paths['bike_counts'],
            'station_info_json': file_paths['station_info'],
            'station_attributes_path': file_paths['attributes'],
            'weather_csv_path': file_paths['weather'],
            'output_dir': get_data_file_path(f"training_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}", 
                                           sub_dir=TRAINED_MODELS_SUBDIR),
            'n_stations': int(config_from_frontend['numStations']),
            'start_date': config_from_frontend['trainingDateRange']['start'],
            'end_date': config_from_frontend['trainingDateRange']['end'],
            'total_timesteps': int(config_from_frontend['steps']),
            'seed': int(config_from_frontend.get('seed', 42)),
            'device': config_from_frontend.get('device', 'auto'),
            'status_queue': status_queue,
            'max_bikes_users': max_bikes_users_param,
            'reward_weights': custom_reward_weights
        }

        os.makedirs(training_params['output_dir'], exist_ok=True)
        logger.info(f"[{process_name}] Training output directory: {training_params['output_dir']}")
        
        status_queue.put({
            'status': 'data_preparation', 
            'progress': 2, 
            'message': f'Calling training function with {training_params["n_stations"]} stations...'
        })
        
        # Call main training function
        logger.info(f"[{process_name}] Starting train_with_distance_awareness function...")
        trained_model, metrics_from_trainer = train_with_distance_awareness_with_debug(**training_params)
        logger.info(f"[{process_name}] Training function completed successfully")

        # Process results
        training_duration = time.time() - training_start_time
        logger.info(f"[{process_name}] Training completed in {training_duration:.1f} seconds")
        
        # Find saved model
        model_path_final = None
        potential_model_paths = [
            os.path.join(training_params['output_dir'], 'final_model.zip'),
            os.path.join(training_params['output_dir'], 'best_model.zip'),
        ]
        
        for path in potential_model_paths:
            if os.path.exists(path):
                model_path_final = path
                file_size = os.path.getsize(path) / (1024*1024)  # MB
                logger.info(f"[{process_name}] Found trained model: {model_path_final} ({file_size:.1f} MB)")
                break
        
        if not model_path_final and hasattr(trained_model, 'save'):
            model_path_final = os.path.join(training_params['output_dir'], 'final_model.zip')
            trained_model.save(model_path_final)
            logger.info(f"[{process_name}] Saved model to: {model_path_final}")

        # Prepare results for frontend
        results_for_frontend = {
            'model_path': model_path_final,
            'training_time_seconds': round(training_duration, 2),
            'algorithm_used': config_from_frontend.get('algorithm', 'PPO'),
            'total_timesteps_run': training_params['total_timesteps'],
            'avg_evaluation_reward': metrics_from_trainer.get('mean_reward', "N/A"),
            'std_evaluation_reward': metrics_from_trainer.get('std_reward', "N/A"),
            'num_eval_episodes': metrics_from_trainer.get('eval_episodes', "N/A"),
            # All values below come from the simulation; None when not measured (no placeholders)
            'success_rate_eval': metrics_from_trainer.get('success_rate_eval'),
            # Success rate of the final model (shown as the primary metric in the UI)
            'success_rate': metrics_from_trainer.get('success_rate_eval'),
            'improvement': None,
            'avg_reloc_distance': None,
            'avg_station_utilization': None,
            # Bikes relocated per evaluated day
            'total_relocations': metrics_from_trainer.get('avg_bikes_moved'),
            'raw_trainer_metrics': metrics_from_trainer,
            'reward_weights_used': custom_reward_weights,
            'training_metrics': metrics_from_trainer.get('training_metrics', {})
        }
        
        status_queue.put({
            'status': 'completed', 
            'progress': 100,
            'message': 'Training completed with custom reward weights!', 
            'results': results_for_frontend
        })
        
        logger.info(f"[{process_name}] Training process finished successfully.")

    except Exception as e:
        logger.error(f"[{process_name}] CRITICAL EXCEPTION in training process: {e}", exc_info=True)
        status_queue.put({'status': 'error', 'message': str(e) or type(e).__name__})
    finally:
        logger.info(f"[{process_name}] Training process execution finished.")

class TrainingJob:
    """One training run with its own process and message queue, so that runs cannot mix."""
    
    def __init__(self, config):
        self.queue = mp_context.Queue()
        self.process = mp_context.Process(
            target=run_rl_training_process, 
            args=(config, self.queue),
            name="RLTrainingProcess",
            daemon=True
        )
    
    def stop(self):
        """Stop the training process right away."""
        self.process.terminate()
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.kill()

def log_training(message):
    """Add a line to the training console."""
    training_state['log_messages'].append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

def apply_training_update(update):
    """Store one message from the training process in training_state."""
    # Progress never goes back
    training_state['progress'] = max(training_state['progress'], update.get('progress', 0))
    
    if 'metrics' in update:
        training_state['metrics'] = update['metrics']
    
    if update['status'] == 'error':
        training_state.update({'is_training': False, 'status': 'failed', 'error': update['message']})
        log_training(f"ERROR: {update['message']}")
        logger.error(f"Training failed: {update['message']}")
        return
    
    if 'message' in update:
        log_training(update['message'])
    
    if update['status'] == 'completed':
        training_state.update({
            'is_training': False,
            'status': 'completed',
            'results': update['results'],
            'training_metrics': update['results'].get('training_metrics', {})
        })
        logger.info("Training completed successfully.")

def monitor_training(job):
    """Pass messages from the training process to training_state until the run ends."""
    logger.info("Training monitor started.")
    
    while job is current_job:
        # Checked before reading: whatever a finished process sent is already in the queue
        process_ended = not job.process.is_alive()
        try:
            update = job.queue.get(timeout=0.5)
        except Empty:
            if not process_ended:
                continue
            update = {
                'status': 'error',
                'message': (f"The training process stopped unexpectedly (exit code {job.process.exitcode}). "
                            f"If the computer ran out of memory, try fewer stations, fewer bikes "
                            f"or a shorter training period. Details are in {LOGGING_CONFIG['log_file']}.")
            }
        
        with training_lock:
            if job is not current_job:
                break  # cancelled in the meantime
            apply_training_update(update)
            if not training_state['is_training']:
                break
    
    job.process.join(timeout=30)
    logger.info(f"Training monitor finished. Status: {training_state['status']}")

def check_period(start_date, end_date):
    """Return an error message if the period is invalid or the data does not cover any of it."""
    valid, error_msg = validate_date_range(start_date, end_date)
    if not valid:
        return error_msg
    
    snapshots = real_data['available_snapshot_timestamps']
    first_day, last_day = pd.Timestamp(snapshots[0]).normalize(), pd.Timestamp(snapshots[-1]).normalize()
    if pd.Timestamp(end_date) < first_day or pd.Timestamp(start_date) > last_day:
        return (f"There is no data for {start_date} to {end_date}. "
                f"The data covers {first_day:%Y-%m-%d} to {last_day:%Y-%m-%d}.")
    
    return None

# API Endpoints

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'data_loaded': real_data['loaded_attributes'],
        'training_active': training_state['is_training']
    })

@app.route('/api/system/status', methods=['GET'])
def get_system_status():
    """Get overall system status."""
    try:
        return jsonify({
            'status': 'healthy',
            'backend_ready': real_data['loaded_attributes'],
            'training_active': training_state['is_training'],
            'data_summary': {
                'stations': len(real_data.get('stations', {})),
                'snapshots': len(real_data.get('available_snapshot_timestamps', [])),
                'trips': real_data['trips_count'],
                'weather_records': len(real_data.get('weather', []))
            },
            'server_time': datetime.now().isoformat(),
            'uptime_seconds': time.time() - startup_time
        })
    except Exception as e:
        logger.error(f"Error getting system status: {e}")
        return jsonify({
            'status': 'error',
            'error': str(e),
            'backend_ready': False,
            'training_active': False
        }), 500

@app.route('/api/data_info', methods=['GET'])
def get_data_info():
    """Get backend data loading status and configuration info."""
    try:
        return jsonify({
            'static_data_loaded': real_data['loaded_attributes'],
            'loading_in_progress': real_data['loading_in_progress'],
            'load_errors': real_data.get('load_errors', []),
            'stations_count': len(real_data.get('stations', {})),
            'trips_count': real_data['trips_count'],
            'weather_records': len(real_data.get('weather', [])),
            'snapshots_available': len(real_data.get('available_snapshot_timestamps', [])),
            'optimal_config': {
                'num_stations': TRAINING_CONFIG['default_stations'],
                'max_bikes_users': 'all',
                'training_period': TRAINING_CONFIG['optimal_training_period'],
                'reward_weights': OPTIMAL_REWARD_WEIGHTS
            },
            'backend_version': '1.0.0',
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Error getting data info: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/available_timestamps', methods=['GET'])
@check_static_data_loaded
def get_available_timestamps():
    """Get list of available snapshot timestamps."""
    try:
        timestamps = real_data.get('available_snapshot_timestamps', [])
        return jsonify([{'timestamp': ts} for ts in timestamps])
    except Exception as e:
        logger.error(f"Error getting available timestamps: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/stations', methods=['GET'])
@check_static_data_loaded  
def get_stations():
    """Get stations data for specific timestamp."""
    timestamp = request.args.get('timestamp')
    if not timestamp:
        return jsonify({'error': 'Timestamp parameter required'}), 400
    
    try:
        available_timestamps = real_data.get('available_snapshot_timestamps', [])
        if not available_timestamps:
            return jsonify({'error': 'No snapshot data available'}), 404
        
        # Find closest timestamp
        closest_timestamp = find_closest_timestamp(timestamp, available_timestamps)
        if not closest_timestamp:
            return jsonify({'error': 'Could not find any matching timestamp'}), 404
        
        # Load snapshot data
        timestamp_formatted = closest_timestamp.replace(' ', '_').replace(':', '-')
        snapshot_filename = f"{timestamp_formatted}.json"
        snapshot_path = get_data_file_path(snapshot_filename, sub_dir=SNAPSHOTS_JSON_SUBDIR)
        
        if not os.path.exists(snapshot_path):
            return jsonify({
                'error': f'Snapshot file not found: {snapshot_filename}',
                'closest_timestamp': closest_timestamp,
                'requested_timestamp': timestamp
            }), 404
        
        # Load bike counts from snapshot
        with open(snapshot_path, 'r', encoding='utf-8') as f:
            bike_counts = json.load(f)
        
        # Combine with station attributes
        stations_list = []
        for station_id, station_info in real_data['stations'].items():
            bikes = bike_counts.get(station_id, 0)
            stations_list.append({
                'id': station_id,
                'name': station_info.get('name', f'Station {station_id}'),
                'lat': station_info.get('lat', 0.0),
                'lng': station_info.get('lng', 0.0),
                'capacity': station_info.get('capacity', 20),
                'bikes': bikes,
                'population': station_info.get('population', 0),
                'poi_distances': station_info.get('poi_distances', {})
            })
        
        return jsonify({
            'stations': stations_list,
            'requested_timestamp': timestamp,
            'loaded_timestamp': closest_timestamp,
            'message': f'Loaded {len(stations_list)} stations for time: {closest_timestamp}',
            'is_exact_match': timestamp == closest_timestamp
        })
        
    except Exception as e:
        logger.error(f"Error loading stations for timestamp {timestamp}: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/weather', methods=['GET'])
@check_static_data_loaded
def get_weather():
    """Get hourly weather for the city; with ?timestamp= only the hour closest to it."""
    try:
        weather = real_data['weather']
        timestamp = request.args.get('timestamp')
        
        if timestamp and not weather.empty:
            time_diffs = (weather['timestamp'] - pd.to_datetime(timestamp)).abs()
            # The closest hour, or nothing at all when the data does not cover that time
            weather = weather[(time_diffs == time_diffs.min()) & (time_diffs <= pd.Timedelta(hours=1))].head(1)
        
        return jsonify([{
            'timestamp': row.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'temperature': round(row.temperature, 1),
            'condition': row.condition,
            'precipitation': round(row.precipitation, 1),
            'wind_speed': round(row.wind_speed, 1),
            'category': int(row.category)
        } for row in weather.itertuples()])
        
    except Exception as e:
        logger.error(f"Error getting weather data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/training/reward_weights', methods=['GET'])
def get_optimal_reward_weights():
    """Get optimal reward weights from research paper."""
    return jsonify({
        'optimal_weights': OPTIMAL_REWARD_WEIGHTS,
        'description': 'Optimal reward weights from research paper (Table 5)',
        'source': 'Bike Sharing Rebalancing RL Research',
        'weights_explanation': {
            'step_penalty': 'Small penalty per time step to encourage efficiency',
            'dist_error_coef': 'Main penalty for bike distribution imbalance',
            'move_cost_coef': 'Small cost for moving bikes',
            'empty_station_penalty': 'Penalty for stations with no bikes',
            'full_station_penalty': 'Penalty for completely full stations',
            'trip_failure_penalty': 'Large penalty for failed trip attempts',
            'diversity_bonus': 'Reward for using diverse station pairs',
            'successful_trip_bonus': 'Small reward for successful trips',
            'proactive_bonus': 'Reward for anticipating demand',
            'distance_cost_factor': 'Cost per kilometer for bike transport'
        }
    })

@app.route('/api/config/optimal', methods=['GET'])
def get_optimal_config():
    """Get optimal configuration parameters from research."""
    return jsonify({
        'optimal_parameters': {
            'num_stations': TRAINING_CONFIG['default_stations'],
            'training_period': TRAINING_CONFIG['optimal_training_period'],
            'test_period': TRAINING_CONFIG['test_period'],
            'max_bikes_users': 'all',
            'timesteps': TRAINING_CONFIG['default_timesteps'],
            'reward_weights': OPTIMAL_REWARD_WEIGHTS
        },
        'research_notes': {
            'source': 'Bike Sharing Rebalancing Research Paper',
            'table_reference': 'Table 5 - Optimal Reward Weights',
            'performance_metric': 'Trip success rate optimization'
        }
    })

@app.route('/api/train', methods=['POST'])
@check_static_data_loaded
def start_training():
    """Start RL model training with custom reward weights."""
    global current_job
    
    try:
        config = request.get_json()
        if not config:
            return jsonify({
                'error': 'No configuration provided',
                'expected_fields': ['numStations', 'steps', 'trainingDateRange', 'rewardWeights']
            }), 400
        
        # Validate required fields
        required_fields = {
            'numStations': 'Number of stations to include in training',
            'steps': 'Number of training timesteps',
            'trainingDateRange': 'Start and end dates for training period',
            'rewardWeights': 'Custom reward function weights'
        }
        
        missing_fields = []
        for field, description in required_fields.items():
            if field not in config:
                missing_fields.append(f"{field} ({description})")
        
        if missing_fields:
            return jsonify({
                'error': 'Missing required configuration fields',
                'missing_fields': missing_fields,
                'received_config': list(config.keys()) if config else []
            }), 400
        
        # Validate training date range
        try:
            start_date = config['trainingDateRange']['start']
            end_date = config['trainingDateRange']['end']
        except (KeyError, TypeError) as e:
            return jsonify({
                'error': 'Invalid training date range format',
                'message': 'Expected start and end dates in the format YYYY-MM-DD',
                'details': str(e)
            }), 400
        
        error_msg = check_period(start_date, end_date)
        if error_msg:
            return jsonify({
                'error': 'Invalid training date range',
                'message': error_msg,
                'received_start': start_date,
                'received_end': end_date
            }), 400
        
        # Validate numbers here: the training process can only fail on them
        try:
            if int(config['numStations']) < 2 or int(config['steps']) < 1:
                raise ValueError
            int(config.get('seed', 42))
        except (ValueError, TypeError):
            return jsonify({
                'error': 'Invalid training parameters',
                'message': 'At least 2 stations and 1 training step are needed; the seed must be a whole number'
            }), 400
        
        # Validate reward weights
        reward_weights = config.get('rewardWeights', {})
        expected_weight_keys = [
            'stepPenalty', 'distErrorCoef', 'moveCostCoef', 'emptyStationPenalty',
            'fullStationPenalty', 'tripFailurePenalty', 'diversityBonus', 
            'successfulTripBonus', 'proactiveBonus', 'distanceCostFactor'
        ]
        
        missing_weights = [key for key in expected_weight_keys if key not in reward_weights]
        if missing_weights:
            return jsonify({
                'error': 'Missing reward weights',
                'missing_weights': missing_weights,
                'total_expected': len(expected_weight_keys),
                'total_received': len(reward_weights)
            }), 400
        
        # Validate numeric values
        invalid_weights = []
        for key, value in reward_weights.items():
            try:
                float(value)
            except (ValueError, TypeError):
                invalid_weights.append(key)
        
        if invalid_weights:
            return jsonify({
                'error': 'Invalid reward weight values',
                'invalid_weights': invalid_weights,
                'message': 'All reward weights must be numeric values'
            }), 400
        
        with training_lock:
            if training_state['is_training']:
                return jsonify({
                    'error': 'Training already in progress',
                    'current_progress': training_state['progress'],
                    'message': 'Please wait for current training to complete or cancel it first.'
                }), 409
            
            # Start training process
            job = TrainingJob(config)
            job.process.start()
            current_job = job
            
            # Reset training state
            training_state.update({
                'is_training': True,
                'status': 'training',
                'error': None,
                'progress': 0,
                'results': None,
                'log_messages': [],
                'metrics': {},
                'training_metrics': {}
            })
            log_training("Training configured with custom reward weights")
        
        # Start monitoring thread
        threading.Thread(target=monitor_training, args=(job,), name="TrainingMonitor", daemon=True).start()
        
        logger.info(f"Training started successfully with config: stations={config.get('numStations')}, steps={config.get('steps')}")
        
        return jsonify({
            'message': 'Training started successfully with custom reward weights',
            'training_id': f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'config_summary': {
                'stations': config.get('numStations'),
                'steps': config.get('steps'),
                'training_period': f"{start_date} to {end_date}",
                'custom_rewards': True,
                'max_bikes': config.get('maxBikes', 'all')
            },
            'estimated_duration_minutes': min(max(int(config['steps']) / 1000, 5), 60)
        })
        
    except Exception as e:
        logger.error(f"Error starting training: {e}", exc_info=True)
        return jsonify({
            'error': f'Failed to start training: {str(e)}',
            'error_type': type(e).__name__,
            'details': 'Check server logs for more information'
        }), 500

@app.route('/api/training/status', methods=['GET'])
def get_training_status():
    """Get current training status and progress."""
    # Process training metrics for frontend
    training_metrics = training_state.get('training_metrics', {})
    processed_metrics = {}
    
    if training_metrics:
        timesteps = training_metrics.get('timesteps', [])
        if timesteps:
            processed_metrics = {
                'timesteps': timesteps,
                'rewards': training_metrics.get('rewards', [0] * len(timesteps)),
                'trip_success_rate': training_metrics.get('trip_success_rate', [0] * len(timesteps)),
                'distribution_error': training_metrics.get('distribution_error', [0] * len(timesteps)),
                'bikes_moved': training_metrics.get('bikes_moved', [0] * len(timesteps)),
                'empty_stations': training_metrics.get('empty_stations', [0] * len(timesteps)),
                'full_stations': training_metrics.get('full_stations', [0] * len(timesteps))
            }
            
            # Ensure all arrays have the same length as timesteps
            base_length = len(timesteps)
            for key, values in processed_metrics.items():
                if key != 'timesteps':
                    if len(values) < base_length:
                        # A metric that was never recorded stays empty (None), not zero
                        last_val = values[-1] if values else None
                        values.extend([last_val] * (base_length - len(values)))
                    elif len(values) > base_length:
                        processed_metrics[key] = values[:base_length]
    
    return jsonify({
        'isTraining': training_state['is_training'],
        'progress': training_state['progress'],
        'results': training_state.get('results'),
        'logs': training_state.get('log_messages', []),
        'metrics': training_state.get('metrics', {}),
        'training_metrics': processed_metrics,
        'status': training_state['status'],
        'error': training_state['error'],
        'message': training_state.get('log_messages', [''])[-1] if training_state.get('log_messages') else 'No status available',
        'has_valid_metrics': bool(processed_metrics.get('timesteps'))
    })

@app.route('/api/training/cancel', methods=['POST'])
def cancel_training():
    """Cancel ongoing training."""
    global current_job
    
    with training_lock:
        if not training_state['is_training']:
            return jsonify({'message': 'No training in progress to cancel'}), 200
        
        job, current_job = current_job, None
        training_state.update({'is_training': False, 'status': 'cancelled'})
        log_training("Training cancelled by user")
    
    job.stop()
    logger.info("Training cancelled by user")
    return jsonify({'message': 'Training cancelled'})

def create_test_environment(training_setup, start_date, end_date):
    """Create an environment for the given days with the stations and rewards from training."""
    bike_counts_path = get_data_file_path('stations.json')
    station_info_path = get_data_file_path('output_1.json')
    
    grouped_trips, grouped_bikes, station_uids, station_capacity_map, station_attrs, weather_data, station_hourly_patterns = (
        load_and_process_data_with_date_range(
            json_trips_path=get_data_file_path('trips.json'),
            json_bike_counts_path=bike_counts_path,
            station_capacity_map=build_station_capacity_mapping(bike_counts_path, station_info_path),
            station_attributes_path=get_data_file_path('attributes.geojson'),
            weather_data=load_weather_data(get_data_file_path('weather.csv')),
            start_date=start_date,
            end_date=end_date,
            max_bikes_users=training_setup['max_bikes_users'],
            station_uids=training_setup['station_uids'],
            # The agent knows the usual demand from its training, not the demand of the tested days
            history_period=(training_setup['start_date'], training_setup['end_date'])
        )
    )
    distance_matrix, _ = build_distance_matrix(station_info_path, station_uids)
    
    return BikeSharingEnv(
        grouped_trips=grouped_trips,
        grouped_bike_counts=grouped_bikes,
        station_uids=station_uids,
        station_capacity=station_capacity_map,
        station_attributes=station_attrs,
        weather_data=weather_data,
        max_bikes=50,
        time_step_minutes=15,
        max_episode_length=96,
        adaptive_targets=True,
        station_hourly_patterns=station_hourly_patterns,
        reward_weights=training_setup['reward_weights'],
        distance_matrix=distance_matrix,
        station_info_json=station_info_path
    )

@app.route('/api/training/compare_models', methods=['POST'])
@check_static_data_loaded
def compare_models():
    """Compare baseline model vs user trained model."""
    if not training_state.get('results') or not training_state['results'].get('model_path'):
        return jsonify({'error': 'No trained model available for comparison'}), 400
    
    model_path = training_state['results']['model_path']
    
    if not os.path.exists(model_path):
        return jsonify({'error': 'Trained model file not found'}), 404
    
    request_data = request.get_json(silent=True) or {}
    test_period = request_data.get('testPeriod') or TRAINING_CONFIG['test_period']
    start_date, end_date = test_period.get('start'), test_period.get('end')
    error_msg = check_period(start_date, end_date)
    if error_msg:
        return jsonify({'error': 'Invalid testing period', 'message': error_msg}), 400
    
    try:
        # The stations, bikes and rewards come from the training run, not from the current form,
        # which may have been changed since then
        setup = load_training_setup(model_path)
        logger.info(f"Comparing baseline vs user trained model: {len(setup['station_uids'])} stations, "
                    f"period {start_date} to {end_date}")
        
        env = create_test_environment(setup, start_date, end_date)
        comparison_results = compare_models_baseline_vs_user(model_path, env, seed=setup['seed'])
        
        # Add detailed comparison analysis
        baseline = comparison_results['baseline']
        user = comparison_results['user']
        success_improvement = user['success_rate'] - baseline['success_rate']
        distance_change = baseline['avg_distance'] - user['avg_distance']
        
        comparison_results['improvement_analysis'] = {
            'success_rate_improvement': round(success_improvement, 2),
            'success_rate_improvement_pct': round((success_improvement / max(baseline['success_rate'], 0.1)) * 100, 1),
            'reward_improvement': round(user['avg_reward'] - baseline['avg_reward'], 2),
            'distance_efficiency_improvement': round(distance_change / max(baseline['avg_distance'], 0.1) * 100, 1),
            'baseline_avg_distance': round(baseline['avg_distance'], 2),
            'user_avg_distance': round(user['avg_distance'], 2),
            'is_better': success_improvement > 0,
            'performance_category': (
                'Excellent' if success_improvement > 15 else 
                'Good' if success_improvement > 5 else
                'Fair' if success_improvement > 0 else 
                'Needs Improvement'
            ),
            'comparison_fairness': 'Same parameters used for both models'
        }
        
        return jsonify({
            'status': 'success',
            'comparison': comparison_results,
            'test_configuration': {
                'start_date': start_date,
                'end_date': end_date,
                'days': len(env.episode_starts),
                'n_stations': len(setup['station_uids']),
                'max_bikes_users': setup['max_bikes_users'],
                'reward_weights': setup['reward_weights']
            },
            'primary_metric': 'success_rate',
            'message': 'Model comparison completed with identical parameters',
            'fairness_note': 'Both models tested on identical data and environment setup'
        })
        
    except Exception as e:
        logger.error(f"Error in model comparison: {e}", exc_info=True)
        return jsonify({
            'error': f'Model comparison failed: {str(e)}',
            'details': 'Check server logs for more information'
        }), 500

@app.route('/api/model/download', methods=['GET'])
def download_model():
    """Download trained model file."""
    model_path = request.args.get('path')
    if not model_path:
        return jsonify({'error': 'Model path parameter required'}), 400
    
    # Only models saved by this application can be downloaded, never other files from the disk
    models_dir = os.path.realpath(os.path.join(DATA_DIR, TRAINED_MODELS_SUBDIR))
    model_path = os.path.realpath(model_path)
    if not model_path.startswith(models_dir + os.sep) or not model_path.endswith('.zip'):
        return jsonify({'error': 'Only trained models can be downloaded'}), 403
    
    if not os.path.exists(model_path):
        return jsonify({'error': 'Model file not found'}), 404
    
    try:
        filename = os.path.basename(model_path)
        return send_file(
            model_path, 
            as_attachment=True, 
            download_name=filename,
            mimetype='application/zip'
        )
    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

if __name__ == '__main__':
    logger.info("Starting Flask application...")
    
    # Load static data on startup
    load_real_data_async()
    
    # Start Flask app
    app.run(**API_CONFIG, use_reloader=False)