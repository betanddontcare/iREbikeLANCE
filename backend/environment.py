"""
Bike sharing environment implementation for reinforcement learning.
"""

import copy
import gymnasium as gym
import numpy as np
import pandas as pd
import logging
from gymnasium import spaces
from numba import njit
from config import DEMAND_FORECAST_HOURS, OPTIMAL_REWARD_WEIGHTS

logger = logging.getLogger(__name__)

# Station attributes the agent sees: distances to places of interest and population in the area
STATION_FEATURES = [
    'd_city_cen', 'pop_2023', 'd_metro_st', 'd_bus_tram', 'd_railway',
    'd_school', 'd_academy', 'd_shop_cen', 'd_health', 'd_sport'
]

# The most bikes that one move can take
MAX_BIKES_PER_MOVE = 19

@njit
def simulate_trips(bike_counts, trips, station_caps):
    """Simulate bike trips using numba for speed."""
    n_trips_completed = 0
    n_trips_failed = 0

    for i in range(trips.shape[0]):
        origin = trips[i, 0]
        dest = trips[i, 1]
        if bike_counts[origin] > 0 and bike_counts[dest] < station_caps[dest]:
            bike_counts[origin] -= 1
            bike_counts[dest] += 1
            n_trips_completed += 1
        else:
            n_trips_failed += 1

    return bike_counts, n_trips_completed, n_trips_failed

class BikeSharingEnv(gym.Env):
    """Bike sharing rebalancing environment using Gymnasium interface."""
    
    def __init__(
        self,
        grouped_trips,
        grouped_bike_counts,
        station_uids,
        station_capacity=None,
        station_attributes=None,
        station_attributes_path=None,
        weather_data=None,
        max_bikes=50,
        time_step_minutes=15,
        max_episode_length=96,
        debug=False,
        adaptive_targets=True,
        station_hourly_patterns=None,
        reward_weights=None,
        distance_matrix=None,
        station_info_json=None,
        random_start=False,
        use_weather=True,
        use_forecast=True
    ):
        super().__init__()
        self.debug = debug
        self.grouped_trips = grouped_trips
        self.grouped_bike_counts = grouped_bike_counts
        self.station_uids = station_uids
        self.num_stations = len(station_uids)
        self.adaptive_targets = adaptive_targets
        self.station_hourly_patterns = station_hourly_patterns
        self.last_from_station = None

        # Handle distance matrix
        self.distance_matrix = distance_matrix
        if self.distance_matrix is None:
            self.distance_matrix = np.ones((self.num_stations, self.num_stations), dtype=np.float32)
            np.fill_diagonal(self.distance_matrix, 0)

        # Reward weights - use provided or optimal defaults
        if reward_weights is None:
            self.reward_weights = OPTIMAL_REWARD_WEIGHTS.copy()
        else:
            self.reward_weights = reward_weights

        # Set station capacities
        self.station_capacity = {}
        if station_capacity:
            for s_id in station_uids:
                if s_id in station_capacity:
                    self.station_capacity[s_id] = station_capacity[s_id]
                else:
                    self.station_capacity[s_id] = float(max_bikes)
        else:
            for s_id in station_uids:
                self.station_capacity[s_id] = float(max_bikes)

        # Set station attributes
        self.station_attributes = {}
        if station_attributes:
            for s_id in station_uids:
                if s_id in station_attributes:
                    self.station_attributes[s_id] = station_attributes[s_id]
                else:
                    self.station_attributes[s_id] = {'d_city_cen': 0.0, 'pop_2023': 0.0}
        else:
            for s_id in station_uids:
                self.station_attributes[s_id] = {'d_city_cen': 0.0, 'pop_2023': 0.0}

        self.max_bikes = max_bikes
        self.time_step_minutes = time_step_minutes
        self.max_episode_length = max_episode_length

        # Initialize state
        self.time_steps = sorted(list(self.grouped_trips.keys()))
        self.total_steps = len(self.time_steps)
        self.current_step = 0
        self.episode_start_step = 0
        self.completed_trips = 0
        self.failed_trips = 0
        self.moved_bikes_history = {}
        self.action_count = {}

        # Map station UIDs to indices
        self.uid_to_index = {uid: i for i, uid in enumerate(self.station_uids)}
        self.index_to_uid = {i: uid for i, uid in enumerate(self.station_uids)}

        # An episode is one day. Training (random_start=True) draws the day at random, so the agent
        # learns from the whole date range and not only from its first day.
        self.random_start = random_start
        self.episode_starts = self._find_episode_starts()

        # What is known about the outside world at each step, and which of it the agent can see
        self.expected_flow = self._calculate_expected_flow()
        self.demand_forecast = self._forecast_demand()
        self.weather_features = self._prepare_weather_features(weather_data)
        self.time_features = self._prepare_time_features()
        self.attribute_features = np.array([
            self.station_attributes[uid].get(name, 0.0) for uid in self.station_uids for name in STATION_FEATURES
        ], dtype=np.float32)
        self.use_weather = use_weather
        self.use_forecast = use_forecast

        # Default target state
        self.target_fraction = 0.5
        self.station_target = np.array([self.station_capacity[uid] * self.target_fraction
                                       for uid in self.station_uids], dtype=np.float32)

        # Precompute vectorized trips for numba acceleration
        self.grouped_trips_vectorized = {}
        for ts in self.time_steps:
            trips = self.grouped_trips.get(ts, [])
            origins = []
            destinations = []
            for trip in trips:
                if 'from_station' not in trip or 'to_station' not in trip:
                    continue

                origin = self.uid_to_index.get(trip.get('from_station'))
                dest = self.uid_to_index.get(trip.get('to_station'))
                if origin is not None and dest is not None:
                    origins.append(origin)
                    destinations.append(dest)

            if origins and destinations:
                try:
                    self.grouped_trips_vectorized[ts] = np.array(list(zip(origins, destinations)), dtype=np.int64)
                except Exception as e:
                    logger.error(f"Error processing trips for timestamp {ts}: {e}")
                    self.grouped_trips_vectorized[ts] = np.empty((0, 2), dtype=np.int64)
            else:
                self.grouped_trips_vectorized[ts] = np.empty((0, 2), dtype=np.int64)

        # Precompute capacity array for numba acceleration
        self.station_caps = np.array([self.station_capacity.get(uid, self.max_bikes)
                                      for uid in self.station_uids], dtype=np.float32)

        # Observation space
        obs_dim = (
            self.num_stations * 2 +    # Raw + normalized bike counts
            1 +                        # Current step
            4 +                        # Weather features
            3 +                        # Time features
            10 * self.num_stations +   # Station attributes
            self.num_stations * 2      # Demand + targets
        )

        self.observation_space = spaces.Box(
            low=-9999, high=9999,
            shape=(obs_dim,),
            dtype=np.float32
        )

        self.action_space = spaces.MultiDiscrete([self.num_stations, self.num_stations, MAX_BIKES_PER_MOVE + 1])

        self.bike_counts = None
        self.reset()

    def clone(self, **changes):
        """Make an independent simulation of the same data, which is shared and not copied.

        changes: attributes that should differ, for example random_start=True.
        """
        simulation = copy.copy(self)
        simulation.station_target = self.station_target.copy()
        simulation._np_random = None  # its own random days
        for name, value in changes.items():
            setattr(simulation, name, value)
        simulation.reset()
        return simulation

    def _find_episode_starts(self):
        """Steps where a full-day episode can start: midnights with known bike counts."""
        starts = [
            i for i, ts in enumerate(self.time_steps)
            if ts.hour == 0 and ts.minute == 0
            and i + self.max_episode_length < self.total_steps
            and self.grouped_bike_counts.get(ts)
        ]
        return starts or [0]

    @staticmethod
    def _day_type_and_hour(ts):
        """Key of the historical patterns for a moment in time."""
        return ('weekend' if ts.weekday() >= 5 else 'weekday', ts.hour)

    def _calculate_expected_flow(self):
        """Usual net inflow (arrivals - departures) of each station, in bikes per hour.

        One array per day type and hour, from the historical patterns. Negative: the station usually
        loses bikes at that time; positive: it fills up.
        """
        expected_flow = {}
        patterns = self.station_hourly_patterns or {}

        for day_type in ('weekday', 'weekend'):
            for hour in range(24):
                net_inflow = np.zeros(self.num_stations, dtype=np.float32)
                for i, uid in enumerate(self.station_uids):
                    pattern = patterns.get(uid, {}).get(day_type, {}).get(hour)
                    if pattern:
                        net_inflow[i] = pattern['inflow'] - pattern['outflow']
                expected_flow[(day_type, hour)] = net_inflow

        return expected_flow

    def _forecast_demand(self):
        """Expected change in the number of bikes at each station over the next hours.

        One row per time step. When the agent decides, the trips of the current step are already over,
        so the forecast starts with the next step.
        """
        steps_ahead = DEMAND_FORECAST_HOURS * 60 // self.time_step_minutes
        time_step = pd.Timedelta(minutes=self.time_step_minutes)
        times = self.time_steps + [self.time_steps[-1] + time_step * i for i in range(1, steps_ahead + 1)]

        hourly_flow = np.array([self.expected_flow[self._day_type_and_hour(ts)] for ts in times])
        total_flow = np.cumsum(hourly_flow * self.time_step_minutes / 60, axis=0)
        return (total_flow[steps_ahead:] - total_flow[:-steps_ahead]).astype(np.float32)

    def _prepare_weather_features(self, weather_data):
        """Temperature, condition, precipitation and wind for each time step, from its latest record."""
        if weather_data is None or weather_data.empty:
            return np.zeros((self.total_steps, 4), dtype=np.float32)

        records = weather_data.set_index('timestamp').sort_index()
        records = records[['temperature', 'category', 'precipitation', 'wind_speed']]
        return records.reindex(self.time_steps, method='ffill').bfill().to_numpy(dtype=np.float32)

    def _prepare_time_features(self):
        """Hour of the day (as a point on a circle, so that 23:45 is close to 0:00) and weekend."""
        hours = np.array([ts.hour + ts.minute / 60.0 for ts in self.time_steps])
        weekend = np.array([ts.weekday() >= 5 for ts in self.time_steps])
        return np.stack([
            np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24), weekend
        ], axis=1).astype(np.float32)

    @property
    def known_step(self):
        """The current step. At the end of the data there is none any more, so the last one stays valid."""
        return min(self.current_step, self.total_steps - 1)

    def visible_weather(self):
        """Weather that the agent sees now (zeros when it is switched off)."""
        weather = self.weather_features[self.known_step]
        return weather if self.use_weather else np.zeros_like(weather)

    def visible_forecast(self):
        """Demand forecast that the agent sees now (zeros when it is switched off)."""
        forecast = self.demand_forecast[self.known_step]
        return forecast if self.use_forecast else np.zeros_like(forecast)

    def movable_bikes(self, forecast):
        """How many bikes each station can give away and take in on the way to its target level.

        The forecast (expected change in the number of bikes) is added to the current state. Numbers below
        zero mean that the station has nothing to give away or no room to take bikes in.
        """
        surplus = self.bike_counts + forecast - self.station_target
        return np.minimum(surplus, self.bike_counts), np.minimum(-surplus, self.station_caps - self.bike_counts)

    def _is_proactive_move(self, from_station, to_station, fill, target_fill):
        """Check if a move anticipates demand.

        It does when it feeds a station that is below its target and about to lose bikes, or relieves
        a station that is above its target and about to receive more.
        """
        if self.current_step >= self.total_steps:
            return False

        # Only flows over 10% of the largest one count as expected demand
        flow = self.expected_flow[self._day_type_and_hour(self.time_steps[self.current_step])]
        threshold = 0.1 * np.abs(flow).max()

        feeds = flow[to_station] < -threshold and fill[to_station] < target_fill[to_station]
        relieves = flow[from_station] > threshold and fill[from_station] > target_fill[from_station]
        return bool(feeds or relieves)

    def _update_targets_by_time(self, hour, is_weekend):
        """Update target bike counts based on time of day and day type."""
        if is_weekend:
            if hour < 8:
                base_fraction = 0.6
            elif 8 <= hour < 12:
                base_fraction = 0.5
            elif 12 <= hour < 18:
                base_fraction = 0.4
            else:
                base_fraction = 0.5
        else:
            if hour < 6:
                base_fraction = 0.6
            elif 6 <= hour < 10:
                base_fraction = 0.3
            elif 16 <= hour < 20:
                base_fraction = 0.7
            else:
                base_fraction = 0.5

        for i in range(self.num_stations):
            self.station_target[i] = self.station_caps[i] * base_fraction

    def reset(self, seed=None, options=None):
        """Reset environment to the start of an episode.

        options={'start_step': i} chooses the start; otherwise it is a random day (random_start)
        or the first day of the data.
        """
        super().reset(seed=seed)

        if options and 'start_step' in options:
            start_step = int(options['start_step'])
        elif self.random_start:
            start_step = self.episode_starts[self.np_random.integers(len(self.episode_starts))]
        else:
            start_step = self.episode_starts[0]

        self.current_step = start_step
        self.episode_start_step = start_step
        self.completed_trips = 0
        self.failed_trips = 0
        self.moved_bikes_history = {}
        self.action_count = {}
        self.last_from_station = None

        # Initialize bike counts from data
        first_ts = self.time_steps[self.current_step]
        init_dict = self.grouped_bike_counts.get(first_ts, {})

        self.bike_counts = np.zeros(self.num_stations, dtype=np.float32)
        for uid, val in init_dict.items():
            idx = self.uid_to_index.get(uid, None)
            if idx is not None:
                max_cap = self.station_capacity.get(uid, self.max_bikes)
                self.bike_counts[idx] = min(val, max_cap)

        # Update targets
        hour = first_ts.hour if first_ts else 0
        is_weekend = first_ts.weekday() >= 5 if first_ts else False

        if self.adaptive_targets:
            self._update_targets_by_time(hour, is_weekend)

        obs = self._get_obs()
        if self.debug:
            logger.info(f"[RESET] => Bike counts initialized for {len(self.bike_counts)} stations")

        return obs, {}

    def step(self, action):
        """Execute one environment step."""
        from_station, to_station, num_bikes = action.astype(int)
        self.last_from_station = from_station

        if from_station == to_station:
            num_bikes = 0

        bikes_from_before = float(self.bike_counts[from_station])
        bikes_to_before = float(self.bike_counts[to_station])

        uid_to = self.station_uids[to_station]
        cap_to = self.station_capacity.get(uid_to, self.max_bikes)

        bikes_from = self.bike_counts[from_station]
        can_fit = cap_to - self.bike_counts[to_station]
        bikes_moved = max(0, min(num_bikes, bikes_from, can_fit))

        # Move bikes
        self.bike_counts[from_station] -= bikes_moved
        self.bike_counts[to_station] += bikes_moved

        bikes_from_after = float(self.bike_counts[from_station])
        bikes_to_after = float(self.bike_counts[to_station])

        # Record station pair for diversity bonus
        station_pair = (from_station, to_station)
        if bikes_moved > 0:
            if station_pair in self.moved_bikes_history:
                self.moved_bikes_history[station_pair] += bikes_moved
            else:
                self.moved_bikes_history[station_pair] = bikes_moved

        # Advance time step
        self.current_step += 1
        done = False

        # Simulate trips for this time step
        trips_completed = 0
        trips_failed = 0

        if self.current_step < self.total_steps:
            ts = self.time_steps[self.current_step]
            trips_vec = self.grouped_trips_vectorized.get(ts, np.empty((0, 2), dtype=np.int64))
            if trips_vec.shape[0] > 0:
                self.bike_counts, trips_completed, trips_failed = simulate_trips(
                    self.bike_counts, trips_vec, self.station_caps)

            hour = ts.hour if ts else 0
            is_weekend = ts.weekday() >= 5 if ts else False

            if self.adaptive_targets:
                self._update_targets_by_time(hour, is_weekend)
        else:
            done = True

        if (self.current_step - self.episode_start_step) >= self.max_episode_length:
            done = True

        self.completed_trips += trips_completed
        self.failed_trips += trips_failed

        # Calculate reward using configurable weights
        reward = self.reward_weights['step_penalty']

        # Distribution error
        normalized_bike_counts = self.bike_counts / self.station_caps
        normalized_targets = self.station_target / self.station_caps
        dist_error = np.mean((normalized_bike_counts - normalized_targets) ** 2)
        reward += self.reward_weights['dist_error_coef'] * dist_error

        # Count empty and full stations
        empty_stations = np.sum(self.bike_counts == 0)
        full_stations = np.sum(self.bike_counts >= self.station_caps * 0.95)

        empty_ratio = empty_stations / self.num_stations
        full_ratio = full_stations / self.num_stations

        reward += self.reward_weights['empty_station_penalty'] * empty_ratio
        reward += self.reward_weights['full_station_penalty'] * full_ratio

        if bikes_moved > 0:
            # Cost of moving bikes: per bike, and per bike and kilometer
            distance = self.distance_matrix[from_station, to_station]
            reward += self.reward_weights['move_cost_coef'] * bikes_moved
            reward += self.reward_weights['distance_cost_factor'] * distance * bikes_moved

            # Bonus for diverse routes: it stops when the same route keeps being repeated
            if self.moved_bikes_history[station_pair] <= bikes_moved * 2:
                reward += self.reward_weights['diversity_bonus']

            # Bonus for anticipating demand
            if self._is_proactive_move(from_station, to_station, normalized_bike_counts, normalized_targets):
                reward += self.reward_weights['proactive_bonus'] * bikes_moved

        # Reward successful trips
        if trips_completed > 0:
            reward += self.reward_weights['successful_trip_bonus'] * trips_completed

        # Penalize failed trips
        if trips_failed > 0:
            failure_rate = trips_failed / max(1, trips_completed + trips_failed)
            reward += self.reward_weights['trip_failure_penalty'] * failure_rate

        obs = self._get_obs()

        info = {
            "from_station_id": self.station_uids[from_station],
            "to_station_id": self.station_uids[to_station],
            "bikes_moved": int(bikes_moved),
            "bikes_from_before": bikes_from_before,
            "bikes_from_after": bikes_from_after,
            "bikes_to_before": bikes_to_before,
            "bikes_to_after": bikes_to_after,
            "trips_completed": trips_completed,
            "trips_failed": trips_failed,
            "dist_error": float(dist_error),
            "empty_stations": int(empty_stations),
            "full_stations": int(full_stations),
            "reward": float(reward),
            "move_distance": float(self.distance_matrix[from_station, to_station]) if bikes_moved > 0 else 0.0
        }

        if self.debug and (self.current_step % 10 == 0 or bikes_moved > 0):
            logger.info(f"[STEP {self.current_step}] from={from_station}, to={to_station}, moved={bikes_moved}, reward={reward:.3f}")

        return obs, reward, done, False, info

    def _get_obs(self):
        """Construct observation vector for the agent."""
        return np.concatenate([
            self.bike_counts,                       # 1. Bike counts at each station
            self.bike_counts / self.station_caps,   # 2. Fill levels
            [(self.current_step - self.episode_start_step) / self.max_episode_length],  # 3. Step of the episode
            self.visible_weather(),                 # 4. Weather and time
            self.time_features[self.known_step],
            self.attribute_features,                # 5. Station attributes
            self.visible_forecast(),                # 6. Expected change in the number of bikes
            self.station_target                     # 7. Target bike counts
        ]).astype(np.float32)
