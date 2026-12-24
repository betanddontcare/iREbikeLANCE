# The simulator

`backend/simulator` simulates a bike-sharing system in continuous time: every trip, every bike at every station and every
truck, for any period from an hour to a whole season. It repeats the recorded season of the Warsaw system exactly
([validation](./VALIDATION.md)) and takes well under a second for a month with 310 stations.

The learning environment described in the SoftwareX article is separate (`backend/environment.py`) and works as before.

## Quick start

No raw data are needed: `backend/data/warsaw_2023.npz` has the cleaned records. In the `backend` directory:

```python
from simulator.dataset import Dataset
from simulator.demand import DemandModel, recorded_demand
from simulator.simulation import Simulation

data = Dataset.load('data/warsaw_2023.npz')
start, end = data.minute('2023-06-05'), data.minute('2023-07-03')   # local dates

# What happened, and what would have happened without the operator
trips = recorded_demand(data, start, end)
for operator in (True, False):
    result = Simulation(data, trips, start, end - start, operator=operator, walking=None).run()
    print(operator, result.summary()['served_share'])

# Random days, also with the people who found no bike
model = DemandModel(data, exclude=(start, end))                     # learns from the other days
demand = model.generate(start, end, seed=1)
result = Simulation(data, demand, start, end - start, operator=True).run()
print(result.summary())
```

## What is simulated

**Users.** A request has a station, a destination, a time and a duration. The user takes a bike if there is one, otherwise the
trip is lost, or the user walks to the nearest station with bikes. Bikes are away during the ride.

**Demand**, one of two kinds:

- *Recorded*: the trips of users as they happened. One bike at the station is enough to repeat a trip, because the
  user found a working one.
- *Generated*: random requests from the demand model, which also has the people who found no bike. A single bike at a station is
  often broken, so renting it succeeds only sometimes, as in the records.

**The operator.** Recorded relocations are recognized in the data and can be repeated or left out.

**Trucks** drive between stations, load and unload bikes, and have a capacity, working hours, daily limits and an optional depot.
What they do is up to a strategy.

**Racks.** In Warsaw a bike can stand next to a full rack, so returning it is always possible. For other systems
`rack_limit=1.0` allows bikes only in the racks; users who find none ride to the nearest station with a free one.

**Other recorded changes**, such as bikes left on the street, are repeated as they were.

## How the demand model works

For every station and hour of a working or free day it estimates how many people want a bike, using only the time when bikes were
there. Rentals are assumed to be `rate x intensity x usable`:

- `rate`: people per hour at the station, pulled towards the profile of the city where there are few data,
- `intensity`: how busy the whole city was in the given hour, also modelled from the weather and the season,
- `usable`: chance to rent with 1, 2, 3 or 4 bikes at the station.

Destinations and durations of random trips are copied from recorded trips that started at the same station at a similar hour.

## Accuracy of time

The engine works in steps of one minute. Within a minute bikes come back first, then trucks finish their work, and then users
and trucks take bikes. Recorded times are known to one reading (five minutes).

## Files

| File | Content |
| --- | --- |
| `dataset.py` | one bike-sharing system in one file: stations, readings, trips, weather |
| `cleaning.py` | frozen readings, rebuilt trips, recognition of relocations |
| `warsaw.py` | builds the Warsaw data set from the raw archives |
| `demand.py` | recorded and random demand, hidden demand |
| `engine.py` | the compiled engine |
| `simulation.py` | preparation of a simulation and its results |
| `validation.py` | the checks in [VALIDATION.md](./VALIDATION.md) |
