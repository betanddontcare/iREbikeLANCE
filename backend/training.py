"""
Training logic for bike sharing RL application.
"""

import copy
import os
import time
import logging
import multiprocessing
from datetime import datetime

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from approaches import create_model, make_agent_env, make_training_env, resolve_approach
from config import OPTIMAL_REWARD_WEIGHTS, VERSION
from data_processing import load_simulation_data
from environment import BikeSharingEnv
from evaluation import evaluate_trained_model, run_episodes
from runs import MODEL_FILE, NORMALIZATION_FILE, RESULTS_FILE, SETUP_FILE, save_json

logger = logging.getLogger(__name__)

# Days of the training period used to evaluate the agent during and after training
EVAL_DAYS = 10

# Evaluations during a training: enough for a readable chart, also in a long training
EVALUATIONS = 20

class BikeShareMetricsCallback(BaseCallback):
    """Callback for tracking training metrics during RL training."""
    
    def __init__(self, eval_env, total_timesteps, verbose=1, status_queue=None):
        super(BikeShareMetricsCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.total_timesteps = total_timesteps
        self.eval_freq = max(5000, total_timesteps // EVALUATIONS)
        self.next_evaluation = self.eval_freq
        self.status_queue = status_queue 
        self.start_time = time.time()
        self.last_report_time = 0.0
        self.last_logged_step = 0
        self.episodes = 0
        self.last_loss = None
        # Always the same days, spread evenly over the training period, so that evaluations are comparable
        episode_starts = eval_env.unwrapped.episode_starts
        days = np.linspace(0, len(episode_starts) - 1, EVAL_DAYS).astype(int)
        self.eval_starts = [episode_starts[i] for i in np.unique(days)]
        # An agent is useful only when it does better than leaving the bikes alone on the same days
        no_moves = run_episodes(eval_env.unwrapped, lambda obs: np.array([0, 0, 0]), episode_starts=self.eval_starts)
        self.metrics = {
            'timesteps': [],
            **{name: [] for name in self._summarize(no_moves)},
            'references': self._summarize(no_moves)
        }

    @staticmethod
    def _summarize(result):
        """The measures shown in the charts."""
        return {
            'rewards': result['avg_reward'],
            'trip_success_rate': result['success_rate'],
            'bikes_moved': round(result['avg_relocations_per_episode'], 1),
            'empty_stations': result['empty_stations'],
            'full_stations': result['full_stations'],
            'distribution_error': result['distribution_error']
        }

    def _on_step(self):
        self.episodes += int(np.sum(self.locals['dones']))
        self._update_loss()
        
        if self.status_queue and time.time() - self.last_report_time >= 1:
            self._report_progress()
        
        if self.num_timesteps >= self.next_evaluation:
            self.next_evaluation += self.eval_freq
            self.evaluate()
        
        return True

    def _on_training_end(self):
        # Reports come once a second, so the end of the training would otherwise never be shown
        self._update_loss()
        if self.status_queue:
            self._report_progress()

    def _update_loss(self):
        """Keep the latest loss: the logger has it only until its next dump."""
        logged = self.logger.name_to_value
        if 'train/loss' in logged:  # PPO
            self.last_loss = logged['train/loss']
        elif 'train/policy_loss' in logged:  # A2C logs only the parts
            self.last_loss = (logged['train/policy_loss'] + self.model.vf_coef * logged['train/value_loss']
                              + self.model.ent_coef * logged['train/entropy_loss'])

    def _report_progress(self):
        """Send progress and live metrics to the server, with a log line every 1000 steps."""
        self.last_report_time = time.time()
        finished_episodes = self.model.ep_info_buffer
        update = {
            'status': 'training',
            'progress': 30 + int(65 * min(1.0, self.num_timesteps / self.total_timesteps)),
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
        for name, value in self._summarize(result).items():
            self.metrics[name].append(value)
        
        if self.status_queue:
            # A copy, because the queue packs it a moment later in another thread
            self.status_queue.put({'status': 'training', 'training_metrics': copy.deepcopy(self.metrics)})
        
        if self.verbose > 0:
            logger.info(f"Evaluation at step {self.num_timesteps} ({result['episodes']} days):")
            logger.info(f"  Reward: {result['avg_reward']:.2f}")
            logger.info(f"  Success rate: {result['success_rate']:.2f}%")
        
        return result

def train_agent(
    simulation_data,
    output_dir,
    start_date,
    end_date,
    total_timesteps=100000,
    seed=42,
    device="auto",
    max_bikes_users=None,
    reward_weights=None,
    approach=None,
    status_queue=None,
    start_time=None
):
    """Train an agent on loaded data and save it, with its setup and results, in output_dir.

    simulation_data: see load_simulation_data. approach: settings that differ from the default ones, see
    APPROACH_PRESETS in config.py.
    """
    start_time = start_time or time.time()
    process_name = multiprocessing.current_process().name
    
    def report(status, progress, message):
        logger.info(f"[{process_name}] {message}")
        if status_queue:
            status_queue.put({'status': status, 'progress': progress, 'message': message})
    
    approach = resolve_approach(approach)
    reward_weights = dict(reward_weights if reward_weights is not None else OPTIMAL_REWARD_WEIGHTS)
    logger.info(f"[{process_name}] Learning approach: {approach}")
    os.makedirs(output_dir, exist_ok=True)
    set_random_seed(seed)
    
    # 1. Environments: for the training (random days, normalized) and for the evaluation (chosen days)
    simulation = BikeSharingEnv(
        **simulation_data,
        reward_weights=reward_weights,
        use_weather=approach['use_weather'],
        use_forecast=approach['use_forecast']
    )
    eval_env = make_agent_env(simulation, approach)
    env = make_training_env(simulation, approach)
    report('environment_tested', 27,
           f'Environment ready: {len(simulation.episode_starts)} different days, '
           f'observation size {eval_env.observation_space.shape[0]}')
    
    # 2. Model
    report('model_creation', 28, f"Creating and configuring {approach['algorithm']} model...")
    model = create_model(approach, env, seed, device, tensorboard_log=f"{output_dir}/tensorboard/")
    
    # 3. Training
    callback = BikeShareMetricsCallback(eval_env, total_timesteps, status_queue=status_queue)
    callback.start_time = start_time
    report('training', 30, f'Starting RL training for {total_timesteps} timesteps...')
    model.learn(total_timesteps=total_timesteps, callback=callback, tb_log_name="bike_sharing")
    
    # 4. Save the model with everything needed to use it
    model.save(os.path.join(output_dir, MODEL_FILE))
    env.save(os.path.join(output_dir, NORMALIZATION_FILE))
    save_json(output_dir, SETUP_FILE, {
        'version': VERSION,
        'station_uids': simulation.station_uids,
        'max_bikes_users': max_bikes_users,
        'reward_weights': reward_weights,
        'approach': approach,
        'start_date': start_date,
        'end_date': end_date,
        'total_timesteps': total_timesteps,
        'seed': seed
    })
    logger.info(f"[{process_name}] Model saved to: {output_dir}")
    
    # 5. Evaluate the final model: the reported metrics describe exactly the model that was saved
    report('evaluating', 96, f'Evaluating the trained model on {len(callback.eval_starts)} days...')
    final_result = callback.evaluate()
    
    metrics = {
        'mean_reward': final_result['avg_reward'],
        'std_reward': final_result['std_reward'],
        'eval_episodes': final_result['episodes'],
        'training_timesteps': total_timesteps,
        'success_rate_eval': final_result['success_rate'],
        'avg_bikes_moved': round(final_result['avg_relocations_per_episode'], 1),
        'training_duration': time.time() - start_time,
        'training_metrics': callback.metrics  # Include full training metrics
    }
    save_json(output_dir, RESULTS_FILE, {'created': datetime.now().isoformat(timespec='seconds'), **metrics})
    
    logger.info(f"[{process_name}] Training completed in {metrics['training_duration']:.1f} seconds. "
                f"Final evaluation - Success rate: {final_result['success_rate']:.1f}%, "
                f"mean reward: {final_result['avg_reward']:.2f} ± {final_result['std_reward']:.2f}")
    
    return model, metrics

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
    approach=None,
    status_queue=None
):
    """Load the data and train an agent with the given reward weights and learning approach."""
    start_time = time.time()
    process_name = multiprocessing.current_process().name
    logger.info(f"[{process_name}] Training period: {start_date} to {end_date}, stations: {n_stations}, "
                f"bikes: {max_bikes_users or 'all'}, timesteps: {total_timesteps}, seed: {seed}")
    
    try:
        if status_queue:
            status_queue.put({
                'status': 'data_preparation', 
                'progress': 3, 
                'message': f'Loading data of {n_stations} stations, limiting to {max_bikes_users or "all"} bikes...'
            })
        
        simulation_data = load_simulation_data(
            {
                'trips': json_trips_path,
                'bike_counts': json_bike_counts_path,
                'station_info': station_info_json,
                'attributes': station_attributes_path,
                'weather': weather_csv_path
            },
            start_date=start_date,
            end_date=end_date,
            top_n_stations=n_stations,
            max_bikes_users=max_bikes_users,
            status_queue=status_queue
        )
        
        return train_agent(
            simulation_data, output_dir, start_date, end_date,
            total_timesteps=total_timesteps, seed=seed, device=device, max_bikes_users=max_bikes_users,
            reward_weights=reward_weights, approach=approach, status_queue=status_queue, start_time=start_time
        )
        
    except Exception as e:
        logger.error(f"[{process_name}] Critical error in training function: {e}", exc_info=True)
        raise
