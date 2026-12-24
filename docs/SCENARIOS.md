# Scenarios

A scenario is one simulated situation: days, demand, weather, stations, bikes, trucks and a strategy. The same settings work on the page, in
JSON files, on the command line and in Python.

## How certain is the answer?

Every scenario is simulated several times with random people. The results are means with half of their 95% confidence interval (±).
The same simulation of two scenarios has the same people, as long as the demand and the weather are the same, so the difference between
scenarios is known much better than the results themselves. The first scenario is the point of reference for the others.

The demand model learns only from days that are not simulated.

## From the command line

In the `backend` directory:

```bash
python -m simulator example > scenario.json                     # a scenario to start from
python -m simulator run scenario.json                           # its results
python -m simulator compare one.json two.json                   # results and differences to the first one
python -m simulator sweep scenario.json fleet.trucks 0 2 4 8    # one setting with several values
python -m simulator --repeats 10 run scenario.json --report results.zip
```

A report is an archive with a page to read or print, tables (CSV) with all results, stations, hours and stops of trucks, and the scenarios
themselves, so that everything can be repeated.

In a sweep the last column is the cost of one more trip against the previous row. This is the number to look at when asking how many trucks
pay off: the average cost hides that every next truck helps less.

## Settings

A file needs only the settings that differ from the defaults. Mistakes in names are reported.

| Setting | Default | Meaning |
| --- | --- | --- |
| `name` | | shown in the results |
| `start`, `days` | 2023-06-12, 14 | first local day and number of days, up to 200 |
| `demand` | `generated` | `generated`: random days with everybody who wants a bike; `recorded`: exactly the recorded trips |
| `demand_scale` | 1 | 1.2 means 20% more people |
| `weather` | as recorded | `{"temperature": -5, "rain": 1}` is 5 °C less and 1 mm/h more in every hour; `{"like": "2023-07-26"}` repeats the weather of one day |
| `closed` | none | names or identifiers of closed stations; their bikes go to the nearest open ones |
| `added` | none | new stations, [see below](#new-stations) |
| `events` | none | `{"station": "Arkadia", "start": "2023-06-17 20:00", "end": "2023-06-17 23:00", "visitors": 500}`: people come by bike in the two hours before and leave in the hour after |
| `bikes_scale` | 1 | 1.1 means 10% more bikes, put where people need them |
| `rack_limit` | none | none: bikes may stand next to full racks, as in Warsaw; 1: only in racks; 1.05: 5% more |
| `walking` | 0.3 and 0.5 km | people who find no bike: `share * exp(-distance / scale_km)` of them walk to the nearest station with bikes; `null`: nobody |
| `strategy`, `agent` | `planner` | who moves bikes, see [STRATEGIES.md](./STRATEGIES.md) |
| `fleet` | 5 trucks | see below |
| `goals` | trips only | what the planner counts, see [STRATEGIES.md](./STRATEGIES.md#the-planner) |

Recorded trips cannot change with the demand, the weather, new stations or events.

### Trucks

| Setting of `fleet` | Default | Meaning |
| --- | --- | --- |
| `trucks`, `capacity` | 5, 20 | number of trucks and bikes that fit in each |
| `speed_kmh`, `street_factor` | 25, 1.25 | mean speed, and how much longer streets are than straight lines |
| `stop_minutes`, `bike_minutes` | 2, 0.75 | time to park and leave, and to load or unload a bike |
| `shift` | [5, 23] | hours in which new work may start |
| `max_km`, `max_hours` | none | daily limits of each truck |
| `depot` | none | `[lat, lon]` where trucks return after work; without it they stay at stations |
| `hour_cost`, `km_cost` | 70, 1.2 | costs; drivers are paid for the whole shift, whether they work or wait |

**These are assumptions**, not data of the operator. The defaults are optimistic: the real operator works more slowly and with smaller loads
([benchmark](./BENCHMARK.md#at-the-pace-of-the-real-operator)). Put your own numbers before drawing conclusions about costs.

### New stations

```json
{"added": [{"name": "Plac Defilad", "lat": 52.2311, "lon": 21.0065, "racks": 20, "bikes": 8, "demand": 1.0}]}
```

Nobody knows the demand at a station that does not exist, so it follows from the neighbours. Some of their users find the new station closer, the more
the nearer it is (up to a half next door). Where there is no station nearby, new people come, too: as many as at an average neighbour. `demand` scales the
result when you expect more or fewer of them. Try a few values before trusting the answer.

## Results

| Name | Meaning |
| --- | --- |
| `served_share` | share of people who got a bike, also after walking to a neighbour |
| `served_nearby_share` | those who walked |
| `lost_no_bike_share`, `lost_no_working_bike_share` | no bike at the station; bikes there, but none that worked |
| `no_rack_share` | people who had to look for a free rack (only with `rack_limit`) |
| `empty_share` | share of time in which a station has no bike, on average |
| `above_racks` | bikes that stand next to full racks |
| `relocated_a_day` | bikes moved, by trucks or in the recorded relocations |
| `truck_km_a_day`, `truck_hours_a_day`, `truck_stops_a_day` | work of all trucks |
| `served_a_day`, `cost_a_day` | trips, and the cost of trucks |

“What really happened” comes from the records. Its share of people served is an estimate, because nobody recorded those who left with nothing.

## Limits

- Demand changes neither with the quality of the service nor with prices: people who often find no bike come back all the same.
- Trucks drive with a constant speed, without traffic jams.
- Bikes do not break down in the simulation. That some of the last bikes are broken is known only on average.
