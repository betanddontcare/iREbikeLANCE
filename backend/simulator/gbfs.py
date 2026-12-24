"""
Recorder of public feeds of bike-sharing systems (GBFS, https://gbfs.org).

    python -m simulator.gbfs https://example.org/gbfs/gbfs.json folder --hours 24

asks the system every few minutes how many bikes are at stations and adds the answers to readings.csv in the folder.
Together with files of trips from the same days it makes a data set (see convert.py and docs/DATA.md).
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

from simulator.files import write_json


def fetch(url, timeout=30):
    request = urllib.request.Request(url, headers={'User-Agent': 'iREbikeLANCE recorder', 'Accept': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def find_feeds(content):
    """Addresses of feeds by their names, for all versions of GBFS."""
    data = content['data']
    if 'feeds' not in data:  # before version 3 there is one list for each language
        data = data.get('en') or next(iter(data.values()))
    return {feed['name']: feed['url'] for feed in data['feeds']}


def record(url, folder, minutes=5, rounds=None, wait=time.sleep):
    """Save the stations once and their bikes every few minutes, `rounds` times or until the program is stopped."""
    os.makedirs(folder, exist_ok=True)
    feeds = find_feeds(fetch(url))
    missing = {'station_information', 'station_status'} - set(feeds)
    if missing:
        raise ValueError(f"This system does not publish: {', '.join(sorted(missing))}")
    write_json(os.path.join(folder, 'station_information.json'), fetch(feeds['station_information']))

    path, done = os.path.join(folder, 'readings.csv'), 0
    is_new = not os.path.exists(path)
    while rounds is None or done < rounds:
        began = time.monotonic()
        try:
            stations = fetch(feeds['station_status'])['data']['stations']
        except (OSError, ValueError, KeyError) as error:  # the next answer may be good again
            print(f'{datetime.now():%H:%M} No answer: {error}', file=sys.stderr)
        else:
            moment = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            with open(path, 'a', encoding='utf-8', newline='') as file:
                writer = csv.writer(file)
                if is_new:
                    writer.writerow(['time', 'station', 'bikes'])
                    is_new = False
                writer.writerows(
                    [moment, station['station_id'], station.get('num_bikes_available', station.get('num_vehicles_available', 0))]
                    for station in stations
                )
            print(f'{datetime.now():%H:%M} {len(stations)} stations')
        done += 1
        if rounds is None or done < rounds:
            wait(max(0, minutes * 60 - (time.monotonic() - began)))


def main(arguments=None):
    parser = argparse.ArgumentParser(prog='python -m simulator.gbfs', description='Record bikes at stations of a system.')
    parser.add_argument('url', help='address of gbfs.json of the system')
    parser.add_argument('folder', help='folder for the files')
    parser.add_argument('--minutes', type=float, default=5, help='time between readings (default: 5)')
    parser.add_argument('--hours', type=float, help='how long to record (default: until stopped)')
    options = parser.parse_args(arguments)
    rounds = None if options.hours is None else max(1, round(options.hours * 60 / options.minutes) + 1)
    try:
        record(options.url, options.folder, options.minutes, rounds)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
