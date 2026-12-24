"""
Training logic and model management for bike sharing RL application.
"""

import os
import json
import time
import pickle
import logging
import multiprocessing
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from config import OPTIMAL_REWARD_WEIGHTS
from environment import BikeSharingEnv
from data_processing import (
    load_station_ids_from_bikes_file,
    build_station_capacity_mapping,
    load_and_process_data_with_date_range,
    load_weather_data
)
from utils import build_distance_matrix

logger = logging.getLogger(__name__)

# Days of the training period used to evaluate the agent during and after training
EVAL_DAYS = 10

# Saved next to the model: stations, bikes and reward weights it was trained with
TRAINING_SETUP_FILE = "training_setup.json"

class BikeShareMetricsCallback(BaseCallback):
    """Callback for tracking training metrics during RL training."""
    
    def __init__(self, eval_env, eval_freq=1000, verbose=1, status_queue=None):
        super(BikeShareMetricsCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.status_queue = status_queue 
        self.start_time = time.time()
        self.last_report_time = 0.0
        self.last_logged_step = 0
        self.episodes = 0
        self.last_loss = None
        # Always the same days, spread evenly over the training period, so that evaluations are comparable
        days = np.linspace(0, len(eval_env.episode_starts) - 1, EVAL_DAYS).astype(int)
        self.eval_starts = [eval_env.episode_starts[i] for i in np.unique(days)]
        self.metrics = {
            'timesteps': [],
            'rewards': [],
            'trip_success_rate': [],
            'bikes_moved': [],
            'empty_stations': [],
            'full_stations': [],
            'distribution_error': []
        }

    def _on_step(self):
        self.episodes += int(np.sum(self.locals['dones']))
        # The loss stays in the logger only until the next dump, so keep the latest one
        self.last_loss = self.logger.name_to_value.get('train/loss', self.last_loss)
        
        if self.status_queue and time.time() - self.last_report_time >= 1:
            self._report_progress()
        
        if self.n_calls % self.eval_freq == 0:
            self.evaluate()
        
        return True

    def _report_progress(self):
        """Send progress and live metrics to the server, with a log line every 1000 steps."""
        self.last_report_time = time.time()
        finished_episodes = self.model.ep_info_buffer
        update = {
            'status': 'training',
            'progress': 30 + int(65 * min(1.0, self.num_timesteps / self.model.total_timesteps)),
            'metrics': {
                'timestep': self.num_timesteps,
                'episodes': self.episodes,
                'ep_rew_mean': float(np.mean([ep['r'] for ep in finished_episodes])) if finished_episodes else None,
                'loss': float(self.last_loss) if self.last_loss is not None else None,
                'learning_rate': self.model.learning_rate,
                'elapsed_time': time.time() - self.start_time
            }
        }
        if self.num_timesteps - self.last_logged_step >= 1000:
            self.last_logged_step = self.num_timesteps
            update['message'] = f'Training step {self.num_timesteps}...'
        self.status_queue.put(update)

    def evaluate(self):
        """Evaluate the current policy and record its metrics (averages over the evaluated days)."""
        # Observations are normalized with the statistics of the training environment, as in training
        result = evaluate_trained_model(self.model, self.eval_env, self.training_env, self.eval_starts)
        
        self.metrics['timesteps'].append(self.num_timesteps)
        self.metrics['rewards'].append(result['avg_reward'])
        self.metrics['trip_success_rate'].append(result['success_rate'])
        self.metrics['bikes_moved'].append(round(result['avg_relocations_per_episode'], 1))
        self.metrics['distribution_error'].append(result['distribution_error'])
        self.metrics['empty_stations'].append(result['empty_stations'])
        self.metrics['full_stations'].append(result['full_stations'])
        
        if self.verbose > 0:
            logger.info(f"Evaluation at step {self.num_timesteps} ({result['episodes']} days):")
            logger.info(f"  Reward: {result['avg_reward']:.2f}")
            logger.info(f"  Success rate: {result['success_rate']:.2f}%")
        
        return result

def train_with_distance_awareness_with_debug(
    json_trips_path,
    json_bike_counts_path,
    station_info_json,
    station_attributes_path=None,
    weather_csv_path=None,
    output_dir="training_output",
    n_stations=100,
    start_date="2023-05-15",
    end_date="2023-11-15",  # OPTIMAL TRAINING PERIOD
    total_timesteps=100000,
    seed=42,
    device="auto",
    max_bikes_users=None,
    reward_weights=None,
    status_queue=None
):
    """Enhanced training function with custom reward weights."""
    
    start_time = time.time()
    process_name = multiprocessing.current_process().name
    
    logger.info(f"[{process_name}] Max bikes/users: {max_bikes_users or 'unlimited'}")
    logger.info(f"[{process_name}] Starting bike sharing RL training with distance awareness")
    logger.info(f"[{process_name}] Training period: {start_date} to {end_date}")
    logger.info(f"[{process_name}] Number of stations: {n_stations}")
    logger.info(f"[{process_name}] Total timesteps: {total_timesteps}")
    logger.info(f"[{process_name}] Custom reward weights: {reward_weights is not None}")
    
    if status_queue:
        status_queue.put({
            'status': 'data_preparation', 
            'progress': 3, 
            'message': f'Loading station data and limiting to {max_bikes_users or "all"} bikes...'
        })
    
    try:
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"[{process_name}] Created output directory: {output_dir}")
        
        # Set random seed
        set_random_seed(seed)
        logger.info(f"[{process_name}] Set random seed: {seed}")
        
        # 1. Load station IDs and capacity mapping
        logger.info(f"[{process_name}] Loading station IDs from bike counts file...")
        valid_station_ids = load_station_ids_from_bikes_file(json_bike_counts_path)
        logger.info(f"[{process_name}] Found {len(valid_station_ids)} station IDs in bike counts file")
        
        logger.info(f"[{process_name}] Building station capacity mapping...")
        station_capacity_map = build_station_capacity_mapping(json_bike_counts_path, station_info_json)
        logger.info(f"[{process_name}] Built capacity mapping for {len(station_capacity_map)} stations")
        
        if status_queue:
            bikes_msg = f" (limited to {max_bikes_users} bikes)" if max_bikes_users else ""
            status_queue.put({
                'status': 'data_preparation', 
                'progress': 4, 
                'message': f'Processing trip data{bikes_msg} and station information for {len(valid_station_ids)} stations...'
            })
        
        # 2. Process data
        logger.info(f"[{process_name}] Processing trip and bike count data...")
        try:
            result = load_and_process_data_with_date_range(
                json_trips_path=json_trips_path,
                json_bike_counts_path=json_bike_counts_path,
                station_capacity_map=station_capacity_map,
                station_attributes=None,
                station_attributes_path=station_attributes_path,
                weather_data=load_weather_data(weather_csv_path) if weather_csv_path else None,
                time_step_minutes=15,
                top_n_stations=n_stations,
                debug_mode=True,
                start_date=start_date,
                end_date=end_date,
                max_bikes_users=max_bikes_users,
                status_queue=status_queue 
            )
            logger.info(f"[{process_name}] Data processing completed successfully")
            
        except Exception as e:
            logger.error(f"[{process_name}] Error in data processing: {e}", exc_info=True)
            raise
        
        grouped_trips, grouped_bikes, station_uids, station_capacity_map, station_attrs, weather_data, station_hourly_patterns = result
        logger.info(f"[{process_name}] Processed data: {len(station_uids)} stations, {len(grouped_trips)} time steps")
        
        if status_queue:
            status_queue.put({
                'status': 'environment_setup', 
                'progress': 25, 
                'message': 'Building distance matrix and creating RL environment...'
            })
        
        # 3. Build distance matrix
        logger.info(f"[{process_name}] Building distance matrix...")
        try:
            distance_matrix, station_coords = build_distance_matrix(station_info_json, station_uids)
            if status_queue:
                status_queue.put({
                    'status': 'distance_matrix_ready',
                    'progress': 26,
                    'message': f'Built {distance_matrix.shape[0]}x{distance_matrix.shape[1]} distance matrix, creating RL environment...'
                })
            logger.info(f"[{process_name}] Built distance matrix: {distance_matrix.shape}")
        except Exception as e:
            logger.error(f"[{process_name}] Error building distance matrix: {e}", exc_info=True)
            raise
        
        # 4. Create environment
        logger.info(f"[{process_name}] Creating RL environment...")
        try:
            # Use provided reward weights or optimal defaults
            final_reward_weights = reward_weights if reward_weights is not None else OPTIMAL_REWARD_WEIGHTS.copy()
            
            def make_env(training):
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
                    debug=training,
                    adaptive_targets=True,
                    station_hourly_patterns=station_hourly_patterns,
                    reward_weights=final_reward_weights,
                    distance_matrix=distance_matrix,
                    station_info_json=station_info_json,
                    random_start=training
                )
            
            # Evaluation environment: the same data, but on chosen days instead of random ones
            eval_env = make_env(training=False)
            test_obs, _ = eval_env.reset()
            logger.info(f"[{process_name}] Environment test successful. Observation shape: {test_obs.shape}")

            if status_queue:
                status_queue.put({
                    'status': 'environment_tested',
                    'progress': 27,
                    'message': f'Environment test successful (obs shape: {test_obs.shape}), setting up training...'
                })
            
            # Training environment: Monitor counts episodes and their rewards, VecNormalize scales the data
            env = DummyVecEnv([lambda: Monitor(make_env(training=True))])
            env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
            logger.info(f"[{process_name}] Created training environment: "
                        f"episodes start on {len(eval_env.episode_starts)} different days")
            
        except Exception as e:
            logger.error(f"[{process_name}] Error creating environment: {e}", exc_info=True)
            raise
        
        if status_queue:
            status_queue.put({
                'status': 'model_creation', 
                'progress': 28, 
                'message': 'Creating and configuring PPO model...'
            })
        
        # 5. Create model
        logger.info(f"[{process_name}] Creating PPO model...")
        try:
            model = PPO(
                "MlpPolicy",
                env,
                verbose=1,
                tensorboard_log=f"{output_dir}/tensorboard/",
                device=device,
                learning_rate=0.0003,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
                seed=seed
            )
            
            model.total_timesteps = total_timesteps
            logger.info(f"[{process_name}] PPO model created successfully")
            
        except Exception as e:
            logger.error(f"[{process_name}] Error creating PPO model: {e}", exc_info=True)
            raise
        
        # 6. Setup callbacks with metrics tracking
        logger.info(f"[{process_name}] Setting up training callbacks...")
        callback = BikeShareMetricsCallback(eval_env, eval_freq=5000, verbose=1, status_queue=status_queue)
        callback.start_time = start_time
        
        if status_queue:
            status_queue.put({
                'status': 'training', 
                'progress': 30, 
                'message': f'Starting RL training for {total_timesteps} timesteps...'
            })
        
        # 7. Train model
        logger.info(f"[{process_name}] Starting training for {total_timesteps} timesteps...")
        try:
            model.learn(
                total_timesteps=total_timesteps,
                callback=callback,
                tb_log_name="bike_sharing_ppo"
            )
            logger.info(f"[{process_name}] Training completed successfully")
            
        except Exception as e:
            logger.error(f"[{process_name}] Error during model training: {e}", exc_info=True)
            raise
        
        # 8. Save model and normalization
        logger.info(f"[{process_name}] Saving trained model...")
        model_path = os.path.join(output_dir, "final_model.zip")
        model.save(model_path)
        
        stats_path = os.path.join(output_dir, "vec_normalize.pkl")
        env.save(stats_path)
        
        with open(os.path.join(output_dir, TRAINING_SETUP_FILE), 'w', encoding='utf-8') as f:
            json.dump({
                'station_uids': station_uids,
                'max_bikes_users': max_bikes_users,
                'reward_weights': final_reward_weights,
                'start_date': start_date,
                'end_date': end_date,
                'total_timesteps': total_timesteps,
                'seed': seed
            }, f, indent=2)
        
        logger.info(f"[{process_name}] Model saved to: {model_path}")
        logger.info(f"[{process_name}] Normalization stats saved to: {stats_path}")
        
        # 9. Evaluate final model: the reported metrics describe exactly the model that was saved
        logger.info(f"[{process_name}] Evaluating final model...")
        if status_queue:
            status_queue.put({
                'status': 'evaluating',
                'progress': 96,
                'message': f'Evaluating the trained model on {len(callback.eval_starts)} days...'
            })
        final_result = callback.evaluate()
        
        # 10. Prepare metrics
        training_duration = time.time() - start_time
        metrics = {
            'mean_reward': final_result['avg_reward'],
            'std_reward': final_result['std_reward'],
            'eval_episodes': final_result['episodes'],
            'training_timesteps': total_timesteps,
            'success_rate_eval': final_result['success_rate'],
            'avg_bikes_moved': round(final_result['avg_relocations_per_episode'], 1),
            'training_duration': training_duration,
            'training_metrics': callback.metrics  # Include full training metrics
        }
        
        logger.info(f"[{process_name}] Training completed successfully!")
        logger.info(f"[{process_name}] Final evaluation - Success rate: {final_result['success_rate']:.1f}%, "
                    f"mean reward: {final_result['avg_reward']:.2f} ± {final_result['std_reward']:.2f}")
        logger.info(f"[{process_name}] Training duration: {training_duration:.1f} seconds")
        
        return model, metrics
        
    except Exception as e:
        logger.error(f"[{process_name}] Critical error in training function: {e}", exc_info=True)
        raise

def run_episodes(env, choose_action, label, episode_starts=None):
    """Run one episode from each start step (by default: every day of env) and sum up the results.

    choose_action maps an observation to an action; label describes the decisions in the UI.
    """
    episode_rewards = []
    decisions = []
    dist_errors, empty_counts, full_counts = [], [], []
    trips_completed = 0
    trips_failed = 0
    bikes_relocated = 0
    
    for start_step in (env.episode_starts if episode_starts is None else episode_starts):
        obs, _ = env.reset(options={'start_step': start_step})
        done = False
        episode_reward = 0.0
        
        while not done:
            obs, reward, terminated, truncated, info = env.step(choose_action(obs))
            done = terminated or truncated
            episode_reward += float(reward)
            trips_completed += info['trips_completed']
            trips_failed += info['trips_failed']
            dist_errors.append(info['dist_error'])
            empty_counts.append(info['empty_stations'])
            full_counts.append(info['full_stations'])
            
            if info['bikes_moved'] > 0:
                bikes_relocated += info['bikes_moved']
                decisions.append({
                    'from_station': info['from_station_id'],
                    'to_station': info['to_station_id'],
                    'bikes_moved': info['bikes_moved'],
                    'distance': info['move_distance'],
                    'efficiency': label
                })
        
        episode_rewards.append(episode_reward)
    
    trips_total = trips_completed + trips_failed
    
    return {
        'avg_reward': float(np.mean(episode_rewards)),
        'std_reward': float(np.std(episode_rewards)),
        'success_rate': 100.0 * trips_completed / trips_total if trips_total > 0 else 0.0,
        'episodes': len(episode_rewards),
        'total_relocations': int(bikes_relocated),
        'avg_relocations_per_episode': bikes_relocated / len(episode_rewards),
        'avg_distance': float(np.mean([d['distance'] for d in decisions])) if decisions else 0.0,
        'distribution_error': float(np.mean(dist_errors)),
        'empty_stations': float(np.mean(empty_counts)),
        'full_stations': float(np.mean(full_counts)),
        'decisions': decisions[:10]
    }

def evaluate_baseline_model(env, seed=42):
    """Evaluate baseline model (random decisions) on every day of env."""
    env.action_space.seed(seed)
    return run_episodes(env, lambda obs: env.action_space.sample(), 'Random')

def evaluate_trained_model(model, env, obs_normalizer, episode_starts=None):
    """Evaluate trained model, by default on every day of env (same protocol as the baseline).

    obs_normalizer: the VecNormalize statistics from training; the policy was trained on normalized
    observations, so they have to be normalized the same way here.
    """
    def choose_action(obs):
        action, _ = model.predict(obs_normalizer.normalize_obs(obs), deterministic=True)
        return action
    
    return run_episodes(env, choose_action, 'Trained', episode_starts)

def load_training_setup(model_path):
    """Load the stations, bikes limit and reward weights a saved model was trained with."""
    with open(os.path.join(os.path.dirname(model_path), TRAINING_SETUP_FILE), 'r', encoding='utf-8') as f:
        return json.load(f)

def compare_models_baseline_vs_user(user_model_path, env, seed=42):
    """Compare baseline vs user model in the SAME environment, on the same days."""
    user_model = PPO.load(user_model_path)
    with open(os.path.join(os.path.dirname(user_model_path), "vec_normalize.pkl"), "rb") as f:
        obs_normalizer = pickle.load(f)
    
    logger.info(f"Evaluating baseline model with random decisions on {len(env.episode_starts)} days...")
    baseline_results = evaluate_baseline_model(env, seed=seed)
    
    logger.info("Evaluating user trained model...")
    user_results = evaluate_trained_model(user_model, env, obs_normalizer)
    logger.info(f"Success rate: baseline {baseline_results['success_rate']:.1f}%, "
                f"user model {user_results['success_rate']:.1f}%")
    
    return {
        'baseline': {
            'name': 'Baseline (Random)',
            'description': 'Random decisions without training',
            **baseline_results
        },
        'user': {
            'name': 'Your Trained Model', 
            'description': 'Your model trained with custom reward weights',
            **user_results
        }
    }
