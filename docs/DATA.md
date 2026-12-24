# Data

One data set is one `*.npz` file with stations, trips, bikes at stations and the weather. The one for Warsaw is in the repository, others can be made from
published files.

## Another city

Put the files in one folder and run in the `backend` directory:

```bash
python -m simulator.convert my_city data/my_city.npz
```

It prints what was found. Then use the data set:

```bash
python -m simulator --data data/my_city.npz example > scenario.json     # with days that suit the data
python -m simulator --data data/my_city.npz run scenario.json

SIMULATOR_DATA=data/my_city.npz python app.py                           # the page and the trainings
# Windows: set SIMULATOR_DATA=data\my_city.npz, then python app.py
```

A few months are enough. For the largest systems (thousands of stations) a whole year needs a lot of memory.

### `system.json` (needed)

```json
{
  "name": "Oslo 2024", "timezone": "Europe/Oslo", "holidays": ["2024-05-01", "2024-05-17"],
  "bikes_only_in_racks": true, "currency": "NOK"
}
```

`bikes_only_in_racks` means that a full station takes no more bikes. Holidays count as weekends.

### `trips*.csv` (needed)

One or more files with one row for each trip. The names of columns used by many cities are recognized, so files of Lyft systems (New York, Chicago,
Washington, Boston, San Francisco) or Urban Sharing (Oslo, Bergen, Trondheim, Edinburgh) can be used as they are.

| Column | Also recognized |
| --- | --- |
| `from`, `to` | `start_station_id`, `end_station_id`, `from_station_id`, `start_station_number`... |
| `start`, `end` | `started_at`, `ended_at`, `starttime`, `stoptime`, `start_date`... |
| `from_name`, `to_name` | `start_station_name`, `end_station_name`... |
| `from_lat`, `from_lon`, `to_lat`, `to_lon` | `start_lat`, `start_lng`, `start_station_latitude`... |
| `relocated` (optional) | 1 for bikes moved by the operator |

Times without a zone are local. Trips without a station, shorter than a minute or longer than a day are left out.

### Stations

From the first of these that exists:

1. `stations.csv` with `id`, `lat`, `lon` and, if known, `name`, `racks` and `bikes` (the usual number, used only without readings),
2. `station_information.json`, the public feed of the system ([GBFS](https://gbfs.org)). Trips may name stations by the identifier, the short name or the name,
3. the trips, if they have names and coordinates of stations. The number of racks is then unknown and 20 are assumed.

### `readings*.csv` (optional, but valuable)

Bikes at stations at least every 15 minutes: `time`, `station`, `bikes`. All stations should be read at the same moments.

| | With readings | Only trips |
| --- | --- | --- |
| Demand | also people who found no bike | only recorded trips, so it is too low at stations that often run empty |
| Work of the operator | found in the readings: many bikes that disappear or appear at once | unknown |
| State at the start | as recorded | the usual number of bikes, or half of the racks |

Few cities publish readings, but most show the current state in GBFS. A recorder saves it every five minutes:

```bash
python -m simulator.gbfs https://address.of.the.system/gbfs.json my_city --hours 720
```

It also saves `station_information.json`. Leave it running for a few weeks, then download the trips for the same time. Ask the operator before recording more often.

### `weather.csv` (optional)

`time`, `temperature` (°C), `rain` (mm in an hour), `wind` (km/h). Files downloaded from [Open-Meteo](https://open-meteo.com) can be used as they are; choose the local time zone there.
Without the weather all days of the same kind are equally busy in the plans of trucks, and scenarios with other weather are not possible.

## Warsaw 2023

`backend/data/warsaw_2023.npz` has the whole season of Veturilo, from 6 May to 29 November 2023: 310 stations, over 59 thousand readings of their bikes every five
minutes, trips and hourly weather. `python -m simulator.warsaw` makes it from the raw archives in `backend/data`:

- **Frozen readings.** Several times the source repeated an old state of the whole city. These readings are left out, and trips that they had cut
  are put together again. On 10 and 11 October they had created about 200 thousand trips that never took place.
- **Work of the operator.** The raw trips include bikes moved by trucks. They are recognized by groups of bikes that travel together, the distance, the time and what was left at both stations.
  Moves of one or two bikes cannot be told from users.
- **Other changes.** Bikes that disappear or appear without a trip, for example taken to the workshop, are kept as they were.

[VALIDATION.md](./VALIDATION.md) shows how well the result agrees with the records.

The raw data also have attributes of stations (population, distances to places of interest). They are in `features` of the data set for your own strategies.

## In Python

```python
from simulator.dataset import Dataset

data = Dataset.load('data/warsaw_2023.npz')
start, end = data.minute('2023-06-05'), data.minute('2023-07-03')     # minutes since the start of the data, from local dates
data.bikes_at(start)                                                  # bikes at each station
data.trip_from, data.trip_to, data.trip_start, data.trip_end          # trips, with trip_relocated for the work of the operator
data.reading_bikes                                                    # [reading, station]; -1 when unknown
```
