"""Tests of the recorder of public feeds, with a small server in place of a real system."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from simulator import gbfs
from simulator.convert import convert


@pytest.fixture
def server():
    """A server whose answers can be changed: {path: content or None for an error}."""
    answers = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            content = answers.get(self.path)
            content = content.pop(0) if isinstance(content, list) else content
            self.send_response(200 if content is not None else 503)
            self.end_headers()
            self.wfile.write(json.dumps(content).encode() if content is not None else b'')

        def log_message(self, *_):
            pass

    listening = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    listening.answers, listening.url = answers, f'http://127.0.0.1:{listening.server_port}'
    yield listening
    listening.shutdown()


def status(bikes, name='num_bikes_available'):
    return {'data': {'stations': [{'station_id': str(number), name: value} for number, value in enumerate(bikes)]}}


@pytest.mark.parametrize('version', [2, 3])
def test_recorded_and_converted(server, tmp_path, version, capsys):
    feeds = [{'name': name, 'url': f'{server.url}/{name}'} for name in ('station_information', 'station_status')]
    server.answers['/gbfs.json'] = {'data': {'feeds': feeds} if version == 3 else {'nb': {'feeds': feeds}}}
    name = (lambda text: [{'text': text, 'language': 'nb'}]) if version == 3 else (lambda text: text)
    server.answers['/station_information'] = {'data': {'stations': [
        {'station_id': str(number), 'name': name(f'Station {number}'), 'lat': 59.9 + number / 100, 'lon': 10.7, 'capacity': 12}
        for number in range(2)
    ]}}
    field = 'num_vehicles_available' if version == 3 else 'num_bikes_available'
    server.answers['/station_status'] = [status([5, 7], field), None, status([4, 8], field)]  # the second answer fails
    waits = []
    gbfs.record(f'{server.url}/gbfs.json', str(tmp_path), minutes=5, rounds=3, wait=waits.append)
    assert len(waits) == 2 and all(290 < seconds <= 300 for seconds in waits)
    assert 'No answer' in capsys.readouterr().err
    rows = pd.read_csv(tmp_path / 'readings.csv')
    assert list(rows.columns) == ['time', 'station', 'bikes'] and rows['bikes'].tolist() == [5, 7, 4, 8]

    # A later recording goes on in the same file
    server.answers['/station_status'] = [status([4, 8], field)]
    gbfs.record(f'{server.url}/gbfs.json', str(tmp_path), rounds=1)
    assert len(pd.read_csv(tmp_path / 'readings.csv')) == 6

    # The recorder and the import fit together
    times = pd.date_range('2024-05-06T10:00', periods=3, freq='5min').strftime('%Y-%m-%dT%H:%M:%SZ')
    rows['time'] = [times[0]] * 2 + [times[2]] * 2
    rows = pd.concat([rows, rows[:2].assign(time=times[1])])
    rows.to_csv(tmp_path / 'readings.csv', index=False)
    (tmp_path / 'trips.csv').write_text('from,to,start,end\n0,1,2024-05-06T10:06Z,2024-05-06T10:09Z\n')
    (tmp_path / 'system.json').write_text('{"name": "Oslo", "timezone": "Europe/Oslo"}')
    data = convert(str(tmp_path))
    assert data.station_names.tolist() == ['Station 0', 'Station 1'] and data.racks.tolist() == [12, 12]
    assert data.reading_bikes.tolist() == [[5, 7], [5, 7], [4, 8]] and data.other_changes[0].size == 0


def test_systems_that_cannot_be_recorded(server, tmp_path, capsys):
    server.answers['/gbfs.json'] = {'data': {'feeds': [{'name': 'vehicle_status', 'url': 'x'}]}}
    assert gbfs.main([f'{server.url}/gbfs.json', str(tmp_path), '--hours', '1']) == 1
    assert 'does not publish: station_information, station_status' in capsys.readouterr().err
    assert gbfs.main([f'{server.url}/nothing', str(tmp_path)]) == 1
