"""Test data processing functions."""

import pytest
import json
import os
import pandas as pd
from data_processing import (
    load_station_ids_from_bikes_file, 
    build_station_capacity_mapping,
    normalize_station_attributes,
    count_trips,
    load_and_process_data_with_date_range,
    load_weather_data
)

class TestDataProcessing:
    """Test data processing functions."""
    
    def test_load_station_ids_from_bikes_file(self, temp_dir, sample_bike_counts_data):
        """Test loading station IDs from bike counts file."""
        bike_counts_path = os.path.join(temp_dir, 'bike_counts.json')
        with open(bike_counts_path, 'w') as f:
            json.dump(sample_bike_counts_data, f)
        
        station_ids = load_station_ids_from_bikes_file(bike_counts_path)
        expected_ids = {'101', '102', '103'}
        assert station_ids == expected_ids
    
    def test_build_station_capacity_mapping(self, temp_dir, sample_bike_counts_data, sample_station_info_data):
        """Test building station capacity mapping."""
        bike_counts_path = os.path.join(temp_dir, 'bike_counts.json')
        station_info_path = os.path.join(temp_dir, 'station_info.json')
        
        with open(bike_counts_path, 'w') as f:
            json.dump(sample_bike_counts_data, f)
        
        with open(station_info_path, 'w') as f:
            json.dump(sample_station_info_data, f)
        
        capacity_map = build_station_capacity_mapping(bike_counts_path, station_info_path)
        
        assert capacity_map['101'] == 20.0
        assert capacity_map['102'] == 25.0
        assert capacity_map['103'] == 15.0
    
    def test_normalize_station_attributes(self):
        """Test station attributes normalization."""
        station_attributes = {
            '101': {'distance': 100, 'population': 1000},
            '102': {'distance': 200, 'population': 2000},
            '103': {'distance': 300, 'population': 3000}
        }
        
        normalized = normalize_station_attributes(station_attributes)
        
        # Check normalization (values should be between 0 and 1)
        for station_id, attrs in normalized.items():
            for attr_name, value in attrs.items():
                assert 0 <= value <= 1

    def test_load_station_ids_reads_first_snapshot_only(self, tmp_path):
        """The first snapshot may be larger than one read, and nothing after it is needed."""
        first_snapshot = {str(uid): 1 for uid in range(10000)}
        text = json.dumps({'2023-05-15 10:00:00': first_snapshot})
        path = tmp_path / 'bike_counts.json'
        path.write_text(text[:-1] + ', "2023-05-15 10:15:00": {"cut off', encoding='utf-8')
        
        assert load_station_ids_from_bikes_file(str(path)) == set(first_snapshot)
    
    def test_count_trips(self, small_dataset):
        """Every trip is counted once, also when its key is cut between two reads."""
        assert count_trips(small_dataset['trips']) == 153
        assert count_trips(small_dataset['trips'], chunk_size=7) == 153

class TestLoadAndProcess:
    """Test preparing the simulation data for a date range."""
    
    def load(self, dataset, **kwargs):
        params = {'top_n_stations': 2, 'start_date': '2023-05-15', 'end_date': '2023-05-16', **kwargs}
        return load_and_process_data_with_date_range(dataset['trips'], dataset['stations'], **params)
    
    def test_top_stations_are_the_busiest_ones(self, small_dataset):
        """Stations are chosen by the number of trips, not by ID."""
        assert self.load(small_dataset, top_n_stations=2)[2] == ['800', '900']
        assert self.load(small_dataset, top_n_stations=3)[2] == ['200', '800', '900']
    
    def test_given_stations_are_used(self, small_dataset):
        """A trained model is tested on the stations it was trained on."""
        assert self.load(small_dataset, station_uids=['200', '900'])[2] == ['200', '900']
    
    def test_end_date_belongs_to_the_range(self, small_dataset):
        """Trips and bike counts of the last day are included, later ones are not."""
        grouped_trips, grouped_bikes = self.load(small_dataset)[:2]
        trips_per_day = pd.Series({ts: len(trips) for ts, trips in grouped_trips.items()}).resample('D').sum()
        
        assert trips_per_day['2023-05-15'] == trips_per_day['2023-05-16'] == 48
        assert trips_per_day['2023-05-17'] == 0
        assert grouped_bikes[pd.Timestamp('2023-05-16 23:45')] == {'800': 7, '900': 8}
        assert grouped_bikes[pd.Timestamp('2023-05-17 00:00')] == {}
    
    def test_latest_snapshot_in_a_step_wins(self, small_dataset):
        """Also when the file does not keep the snapshots in time order."""
        with open(small_dataset['stations'], encoding='utf-8') as f:
            snapshots = json.load(f)
        snapshots = {'2023-05-15 10:14:00': {'800': 1, '900': 2}, **snapshots}
        with open(small_dataset['stations'], 'w', encoding='utf-8') as f:
            json.dump(snapshots, f)
        
        grouped_bikes = self.load(small_dataset)[1]
        assert grouped_bikes[pd.Timestamp('2023-05-15 10:00')] == {'800': 1, '900': 2}
    
    def test_hourly_patterns(self, small_dataset):
        """Departures and arrivals are averaged over the days, per day type and hour."""
        patterns = self.load(small_dataset, top_n_stations=3)[6]
        
        assert patterns['900']['weekday'][8] == {'outflow': 1, 'inflow': 2, 'ratio': 1 / 3}
        assert patterns['900']['weekend'][8] == {'outflow': 0, 'inflow': 0, 'ratio': 0.5}
    
    def test_demand_history_is_separate_from_the_simulated_days(self, small_dataset):
        """A model is tested with the demand known from its training, without looking at the tested days."""
        with open(small_dataset['trips'], encoding='utf-8') as f:
            trips = json.load(f)
        # Much more traffic on the tested day
        trips['bike3'] = [{'from': '900', 'to': '800', 'departure_time': '2023-05-17T08:30:00'}] * 50
        with open(small_dataset['trips'], 'w', encoding='utf-8') as f:
            json.dump(trips, f)
        
        tested_day = {'start_date': '2023-05-17', 'end_date': '2023-05-17'}
        grouped_trips, *_, patterns = self.load(
            small_dataset, history_period=('2023-05-15', '2023-05-16'), **tested_day
        )
        assert len(grouped_trips[pd.Timestamp('2023-05-17 08:30')]) == 51
        assert patterns['900']['weekday'][8]['outflow'] == 1
        assert self.load(small_dataset, **tested_day)[6]['900']['weekday'][8]['outflow'] == 51
    
    def test_range_without_trips_is_an_error(self, small_dataset):
        """Training on an empty period must fail instead of reporting 0% success."""
        with pytest.raises(ValueError, match='The data covers 2023-05-15 to 2023-05-17'):
            self.load(small_dataset, start_date='2024-01-10', end_date='2024-01-12')

class TestWeather:
    """Test loading weather."""
    
    def test_weather_file_without_header(self, tmp_path):
        """The first line is data, and grid points are combined into one record per hour."""
        path = tmp_path / 'weather.csv'
        path.write_text(
            '2023-05-06 00:00,52.30,20.96,6.0,Clear,0.0,15.0\n'
            '2023-05-06 01:00,52.30,20.96,5.0,Clear,0.0,14.0\n'
            '2023-05-06 00:00,52.10,20.96,8.0,Overcast,0.2,17.0\n'
            '2023-05-06 00:00,52.20,20.96,7.0,Overcast,0.1,16.0\n'
        )
        
        weather = load_weather_data(str(path))
        
        assert list(weather['timestamp']) == [pd.Timestamp('2023-05-06 00:00'), pd.Timestamp('2023-05-06 01:00')]
        midnight = weather.iloc[0]
        assert midnight['temperature'] == pytest.approx(7.0)
        assert midnight['wind_speed'] == pytest.approx(16.0)
        assert midnight['condition'] == 'Overcast'
        assert midnight['category'] == 4
