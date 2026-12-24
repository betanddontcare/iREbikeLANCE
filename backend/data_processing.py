"""
Data loading and processing utilities for bike sharing RL application.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from config import WEATHER_COLUMNS, WEATHER_MAPPING
from utils import build_distance_matrix

logger = logging.getLogger(__name__)

def load_station_ids_from_bikes_file(json_bike_counts_path):
    """Extract station IDs from the first snapshot in the bike counts file."""
    if not os.path.exists(json_bike_counts_path):
        raise FileNotFoundError(f"File not found: {json_bike_counts_path}")
    
    # The file is over 400 MB, so read and decode only as much as the first snapshot needs
    decoder = json.JSONDecoder()
    text = ''
    with open(json_bike_counts_path, 'r', encoding='utf-8') as f:
        while chunk := f.read(65536):
            text += chunk
            snapshot_start = text.find('{', text.find('{') + 1)
            if snapshot_start == -1:
                continue
            try:
                stations_info, _ = decoder.raw_decode(text, snapshot_start)
                return set(stations_info.keys())
            except json.JSONDecodeError:
                continue  # the snapshot goes on in the next chunk
    
    raise ValueError(f"No bike counts found in {json_bike_counts_path}")

def count_trips(json_trips_path, chunk_size=1 << 24):
    """Count trips by scanning the file, because decoding it takes about 2 GB of memory."""
    key = b'"departure_time"'
    count = 0
    tail = b''
    with open(json_trips_path, 'rb') as f:
        while chunk := f.read(chunk_size):
            block = tail + chunk
            count += block.count(key)
            tail = block[-(len(key) - 1):]  # a key cut between two chunks is counted with the next one
    return count

def build_station_capacity_mapping(json_bike_counts_path, json_stations_info_path):
    """Create mapping between station IDs and their capacities."""
    station_ids = load_station_ids_from_bikes_file(json_bike_counts_path)
    
    with open(json_stations_info_path, 'r', encoding='utf-8') as f:
        stations_data_obj = json.load(f)
    
    if 'stations_data' not in stations_data_obj:
        raise ValueError("File does not contain 'stations_data' key")
    
    capacity_dict = {}
    for station_info in stations_data_obj['stations_data']:
        uid = station_info.get('uid', None)
        if uid is None:
            continue
        availability = station_info.get('availabilityStatus', {})
        bike_racks = availability.get('bikeRacks', 0)
        capacity_dict[str(uid)] = float(bike_racks)
    
    station_capacity = {}
    for st_id in station_ids:
        if st_id in capacity_dict:
            station_capacity[st_id] = capacity_dict[st_id]
        else:
            station_capacity[st_id] = 20.0  # Default capacity
    
    return station_capacity

def load_station_attributes_extended(geojson_path, valid_station_ids):
    """Load extended attributes for stations from GeoJSON file."""
    if not os.path.exists(geojson_path):
        return {}
        
    with open(geojson_path, 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
        
    features = geojson_data.get('features', [])
    station_attributes = {}
    
    for feat in features:
        props = feat.get('properties', {})
        uid = props.get('uid', None)
        if uid is None:
            continue
            
        uid_str = str(uid)
        if uid_str not in valid_station_ids:
            continue
            
        attributes = {}
        for key, value in props.items():
            if key not in ['uid', 'lat', 'lon']:
                try:
                    attributes[key] = float(value) if value is not None else 0.0
                except (ValueError, TypeError):
                    attributes[key] = 0.0
        
        station_attributes[uid_str] = attributes
        
    return station_attributes

def normalize_station_attributes(station_attributes):
    """Normalize station attributes to range [0, 1]."""
    attribute_values = {}
    
    for station_id, attrs in station_attributes.items():
        for attr_name, attr_value in attrs.items():
            if attr_name not in attribute_values:
                attribute_values[attr_name] = []
            attribute_values[attr_name].append(attr_value)
    
    attr_mins = {}
    attr_maxs = {}
    
    for attr_name, values in attribute_values.items():
        attr_mins[attr_name] = min(values)
        attr_maxs[attr_name] = max(values)
    
    normalized_attributes = {}
    
    for station_id, attrs in station_attributes.items():
        normalized_attributes[station_id] = {}
        
        for attr_name, attr_value in attrs.items():
            attr_min = attr_mins[attr_name]
            attr_max = attr_maxs[attr_name]
            
            if attr_max > attr_min:
                normalized_value = (attr_value - attr_min) / (attr_max - attr_min)
            else:
                normalized_value = 0.5
                
            normalized_attributes[station_id][attr_name] = normalized_value
    
    return normalized_attributes

def calculate_hourly_patterns(df_trips, station_uids):
    """Average departures (outflow) and arrivals (inflow) per day, for each station, day type and hour."""
    hour = df_trips['timestamp'].dt.hour.rename('hour')
    day_type = pd.Series(
        np.where(df_trips['timestamp'].dt.weekday < 5, 'weekday', 'weekend'), index=df_trips.index, name='day_type'
    )
    outflows = df_trips.groupby(['from_station', day_type, hour]).size().to_dict()
    inflows = df_trips.groupby(['to_station', day_type, hour]).size().to_dict()
    days = df_trips['timestamp'].dt.normalize().groupby(day_type).nunique()
    
    patterns = {}
    for station_id in station_uids:
        patterns[station_id] = {'weekday': {}, 'weekend': {}}
        for kind, hourly_data in patterns[station_id].items():
            for h in range(24):
                outflow = outflows.get((station_id, kind, h), 0) / days.get(kind, 1)
                inflow = inflows.get((station_id, kind, h), 0) / days.get(kind, 1)
                hourly_data[h] = {
                    'outflow': outflow,
                    'inflow': inflow,
                    'ratio': outflow / (outflow + inflow) if outflow + inflow > 0 else 0.5
                }
    
    return patterns

def load_and_process_data_with_date_range(
    json_trips_path,
    json_bike_counts_path,
    station_capacity_map=None,
    station_attributes=None,
    station_attributes_path=None,
    weather_data=None,
    time_step_minutes=15,
    top_n_stations=100,
    debug_mode=False,
    start_date=None,
    end_date=None,
    max_bikes_users=None,
    status_queue=None,
    station_uids=None,
    history_period=None
):
    """Load and process data for bike sharing environment with specific date range.
    
    Both start_date and end_date belong to the range. The simulation uses the top_n_stations busiest
    stations, or exactly station_uids when given (to test a model on the stations it was trained on).
    The usual demand of the stations is taken from history_period (start and end date), by default from
    the simulated range. To test a model, give the period it was trained on: the demand of the tested days
    is not known in advance.
    """
    if not os.path.exists(json_trips_path):
        raise FileNotFoundError(f"Trip file does not exist: {json_trips_path}")
    if not os.path.exists(json_bike_counts_path):
        raise FileNotFoundError(f"Bike counts file does not exist: {json_bike_counts_path}")

    logger.info(f"Loading trips data from {json_trips_path}...")
    if status_queue:
        status_queue.put({
            'status': 'loading_trips',
            'progress': 5,
            'message': 'Loading bike trips dataset...'
        })
    
    with open(json_trips_path, 'r', encoding='utf-8') as f:
        trips_data = json.load(f)

    # Limit bikes/users if specified
    total_bikes_available = len(trips_data)
    logger.info(f"Total bikes/users available in trips data: {total_bikes_available}")

    if max_bikes_users and max_bikes_users < total_bikes_available:
        logger.info(f"Limiting to {max_bikes_users} most active bikes/users (from {total_bikes_available})")
        if status_queue:
            status_queue.put({
                'status': 'filtering_bikes',
                'progress': 8,
                'message': f'Analyzing activity of {total_bikes_available} bikes...'
            })
        
        bike_trip_counts = {bike_id: len(trips) for bike_id, trips in trips_data.items()}
        sorted_bikes = sorted(bike_trip_counts.items(), key=lambda x: x[1], reverse=True)
        
        selected_bike_ids = [bike_id for bike_id, _ in sorted_bikes[:max_bikes_users]]
        filtered_trips_data = {bike_id: trips_data[bike_id] for bike_id in selected_bike_ids}
        
        total_trips_before = sum(len(trips) for trips in trips_data.values())
        total_trips_after = sum(len(trips) for trips in filtered_trips_data.values())
        
        logger.info(f"Filtered trips data:")
        logger.info(f"  Selected {len(selected_bike_ids)} bikes from {total_bikes_available}")
        logger.info(f"  Total trips: {total_trips_after} (from {total_trips_before})")
        logger.info(f"  Data reduction: {(1 - total_trips_after/total_trips_before)*100:.1f}%")
        
        if status_queue:
            reduction_pct = (1 - total_trips_after/total_trips_before)*100
            status_queue.put({
                'status': 'bikes_selected',
                'progress': 10,
                'message': f'Dataset filtered: {total_trips_after} trips from {len(selected_bike_ids)} bikes ({reduction_pct:.1f}% reduction)'
            })
        
        trips_data = filtered_trips_data
    else:
        total_trips = sum(len(trips) for trips in trips_data.values())
        logger.info(f"Using all {total_bikes_available} bikes with {total_trips} total trips")

    # Process trips: columns built in one pass, departure times parsed in a single vectorized call.
    # Interned IDs share one string per station instead of keeping millions of copies in memory.
    all_trips = [trip for bike_trips in trips_data.values() for trip in bike_trips]
    del trips_data
    df_trips = pd.DataFrame({
        'timestamp': pd.to_datetime([trip['departure_time'] for trip in all_trips]),
        'from_station': [sys.intern(str(trip['from'])) for trip in all_trips],
        'to_station': [sys.intern(str(trip['to'])) for trip in all_trips]
    })
    del all_trips
    logger.info(f"Processed {len(df_trips)} individual trips from selected bikes")
    df_trips.sort_values('timestamp', kind='stable', ignore_index=True, inplace=True)
    data_start, data_end = df_trips['timestamp'].min(), df_trips['timestamp'].max()
    
    if status_queue:
        status_queue.put({
            'status': 'processing_trips',
            'progress': 12,
            'message': f'Processed {len(df_trips)} trips, identifying top stations...'
        })

    # Identify most popular stations (trips starting there + trips ending there).
    # The sum of both counts is ordered by station ID, so it has to be sorted by the number of trips.
    if station_uids is None:
        station_counts = df_trips['from_station'].value_counts().add(
            df_trips['to_station'].value_counts(), fill_value=0
        )
        station_counts = station_counts.sort_index().sort_values(ascending=False, kind='stable')
        top_stations = station_counts.head(top_n_stations).index.tolist()
    else:
        top_stations = list(station_uids)
    
    if status_queue:
        status_queue.put({
            'status': 'filtering_stations', 
            'progress': 14,
            'message': f'Selected top {len(top_stations)} stations, filtering trips...'
        })

    # Filter trips to only include top stations
    df_trips = df_trips[
        df_trips['from_station'].isin(top_stations) &
        df_trips['to_station'].isin(top_stations)
    ]
    logger.info(f"After filtering to {len(top_stations)} stations: {len(df_trips)} trips remaining")

    logger.info(f"Loading bike counts data from {json_bike_counts_path}...")
    if status_queue:
        status_queue.put({
            'status': 'loading_bike_counts',
            'progress': 16, 
            'message': 'Loading historical bike availability data...'
        })
    
    with open(json_bike_counts_path, 'r', encoding='utf-8') as f:
        bike_counts_data = json.load(f)
    
    # Snapshots in time order (the file does not keep them sorted)
    snapshots = sorted(
        zip(pd.to_datetime(list(bike_counts_data.keys())), bike_counts_data.values()),
        key=lambda snapshot: snapshot[0]
    )
    del bike_counts_data

    # Determine date range for simulation: start_ts belongs to it, end_ts is the first moment after it
    time_step = pd.Timedelta(minutes=time_step_minutes)
    if start_date and end_date:
        start_ts = pd.to_datetime(start_date)
        end_ts = pd.to_datetime(end_date) + pd.Timedelta(days=1)
        logger.info(f"Using specified date range: {start_date} to {end_date}")
    else:
        start_ts = min(data_start, snapshots[0][0]).floor(time_step)
        end_ts = max(data_end, snapshots[-1][0]).floor(time_step) + time_step
        logger.info(f"Using full date range: {start_ts} to {end_ts}")

    df_history = None
    if history_period:
        history_start, history_end = pd.to_datetime(history_period[0]), pd.to_datetime(history_period[1])
        df_history = df_trips[
            (df_trips['timestamp'] >= history_start) &
            (df_trips['timestamp'] < history_end + pd.Timedelta(days=1))
        ]
    
    df_trips = df_trips[(df_trips['timestamp'] >= start_ts) & (df_trips['timestamp'] < end_ts)]
    if df_trips.empty:
        raise ValueError(
            f"No trips between {start_date} and {end_date} for the selected stations. "
            f"The data covers {data_start:%Y-%m-%d} to {data_end:%Y-%m-%d}."
        )

    # Create time bins (the last one marks the end of the range)
    time_range = pd.date_range(start_ts, end_ts, freq=time_step)
    
    if status_queue:
        status_queue.put({
            'status': 'creating_time_bins',
            'progress': 20,
            'message': f'Created {len(time_range)} time bins, grouping trips and bike counts...'
        })
    
    # Group trips by time step
    grouped_trips = {ts: [] for ts in time_range}
    for ts, from_station, to_station in zip(
        df_trips['timestamp'].dt.floor(time_step), df_trips['from_station'], df_trips['to_station']
    ):
        grouped_trips[ts].append({'from_station': from_station, 'to_station': to_station})
    
    # Group bike counts of the selected stations by time step; the latest snapshot in a step wins
    selected_stations = set(top_stations)
    grouped_bikes = {ts: {} for ts in time_range}
    for snapshot_time, counts in snapshots:
        if start_ts <= snapshot_time < end_ts:
            grouped_bikes[snapshot_time.floor(time_step)].update(
                (uid, bikes) for uid, bikes in counts.items() if uid in selected_stations
            )
    del snapshots

    station_uids = sorted(selected_stations)
    logger.info(f"Number of unique stations: {len(station_uids)}")

    # Calculate trip patterns for each station by hour
    logger.info("Analyzing hourly trip patterns...")
    
    if status_queue:
        status_queue.put({
            'status': 'analyzing_patterns',
            'progress': 24,
            'message': f'Analyzing hourly trip patterns for {len(station_uids)} stations...'
        })
    
    station_hourly_patterns = calculate_hourly_patterns(
        df_trips if df_history is None else df_history, station_uids
    )

    # Load station attributes if path provided
    if station_attributes_path and os.path.exists(station_attributes_path):
        logger.info(f"Loading extended station attributes from {station_attributes_path}...")
        loaded_attrs = load_station_attributes_extended(station_attributes_path, set(station_uids))
        station_attributes = normalize_station_attributes(loaded_attrs)
        logger.info(f"Loaded attributes for {len(station_attributes)} stations.")

    # Print data statistics
    total_trips = sum(len(trips) for trips in grouped_trips.values())
    logger.info(f"Total trips in selected date range: {total_trips}")

    days_in_range = max(1, (end_ts - start_ts).days)
    avg_trips_per_day = total_trips / days_in_range
    logger.info(f"Average trips per day: {avg_trips_per_day:.1f}")

    return (grouped_trips, grouped_bikes, station_uids,
            station_capacity_map, station_attributes, weather_data,
            station_hourly_patterns)

def load_weather_data(weather_csv_path):
    """Load weather.csv and combine its grid points into one city-wide record per hour."""
    grid = pd.read_csv(weather_csv_path, header=None, names=WEATHER_COLUMNS, parse_dates=['timestamp'])
    hourly = grid.groupby('timestamp')
    
    weather_df = hourly[['temperature', 'precipitation', 'wind_speed']].mean()
    # The condition reported by most points of the grid
    weather_df['condition'] = hourly['condition'].agg(lambda conditions: conditions.mode().iloc[0])
    weather_df['category'] = weather_df['condition'].map(lambda x: WEATHER_MAPPING.get(x, 5))
    
    logger.info(f"Loaded weather for {len(weather_df)} hours")
    return weather_df.reset_index()

def load_simulation_data(data_files, start_date, end_date, **options):
    """Load everything that BikeSharingEnv needs for the given days, as its keyword arguments.

    data_files: paths of the files by name, see REQUIRED_FILES in config.py (attributes and weather may be
    missing). options: see load_and_process_data_with_date_range.
    """
    grouped_trips, grouped_bikes, station_uids, station_capacity, attributes, weather, patterns = (
        load_and_process_data_with_date_range(
            data_files['trips'],
            data_files['bike_counts'],
            station_capacity_map=build_station_capacity_mapping(data_files['bike_counts'], data_files['station_info']),
            station_attributes_path=data_files.get('attributes'),
            weather_data=load_weather_data(data_files['weather']) if data_files.get('weather') else None,
            start_date=start_date,
            end_date=end_date,
            **options
        )
    )
    distance_matrix, _ = build_distance_matrix(data_files['station_info'], station_uids)
    logger.info(f"Simulation data: {len(station_uids)} stations, {len(grouped_trips)} time steps")
    
    return {
        'grouped_trips': grouped_trips,
        'grouped_bike_counts': grouped_bikes,
        'station_uids': station_uids,
        'station_capacity': station_capacity,
        'station_attributes': attributes,
        'weather_data': weather,
        'station_hourly_patterns': patterns,
        'distance_matrix': distance_matrix
    }
