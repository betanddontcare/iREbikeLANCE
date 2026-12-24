# Strategies: who moves the bikes

A strategy decides where trucks go. Whenever a truck is free, the simulator stops, shows the strategy the whole system and asks for
the next stops of this truck. Everything else (users, trips, driving, loading, working hours) is done by the simulator, so all
strategies work in the same world and meet the same people.

| In a scenario | What it does |
| --- | --- |
| `none` | Nobody moves bikes. |
| `operator` | The recorded relocations of the real operator are repeated, without any reaction to what happens. |
| `random` | Random loads between random stations. |
| `rule` | From the station with the most bikes above its target (half of its racks) to the one that lacks the most. |
| `planner` | The tour that saves the most trips in an hour of work, [see below](#the-planner). |
| `agent` | A [trained agent](#agents), given by its name. |
| name of a file | [Your own strategy](#your-own-strategy-in-one-file). |

How good they are: [BENCHMARK.md](./BENCHMARK.md).

## The planner

**What is a bike worth?** For every station and hour the planner knows how many trips will be lost if there are 0, 1, 2... bikes now.
It calculates this backwards in time, from the end of the next days to the present moment: in each short step a person may come for
a bike, a bike may come back, and the last bikes at a station are often broken. The numbers of people come from the demand model and the
weather. The difference between two numbers of bikes is what additional bikes are worth there. It is large at a station that will
run empty in an hour and nearly zero at one that has enough until the evening.

**Which tour is the best?** The planner compares tours from stations that can spare bikes to stations that need them, with up to four
destinations and every possible load. The best one saves the most trips for an hour of work: driving, stopping and handling bikes. It takes
into account what other trucks are already going to do.

**How far to look ahead?** What a truck does now will be changed by the next one soon, so distant hours should count less. How fast they
fade (`memory_hours`) follows from the size of the fleet: about the time in which it can serve a fifth of all stations. This was found by
trying ([table](./BENCHMARK.md#memory-of-the-planner)).

**What counts?** By default only trips. The settings `goals` of a scenario may add costs, all in one unit, for example PLN:

| Setting | Meaning |
| --- | --- |
| `trip_value` | one more trip served |
| `km_cost` | one kilometre of a truck |
| `bike_cost` | moving one bike |
| `crowding_cost` | one hour of one bike that stands next to full racks |
| `weather_factors` | in bad weather a trip counts less (α, down to 0.5) and a kilometre more (β, up to 1.3) |

Tours that cost more than they bring are not made. The numbers in α and β are a proposal, so this option is off by default.

The planner knows the usual demand and the weather, but not the future: which people really come is as new to it as to a real operator.

## Agents

Agents learn with reinforcement learning (PPO, A2C or DQN from Stable Baselines3). An episode is a random week of the season with random
people and, by default, a random fleet: from one truck to ten, small vans and large ones, fast and slow work. So one agent works with
any fleet.

**What the agent chooses from**

- `tours`: one of the 12 best tours of the planner, or waiting for 15 minutes. At the beginning the agent does exactly what the planner does
  and learns when something else is better.
- `stations`: one of the 12 stations with the most bikes, one of the 12 with the fewest, and how much to load (0, 25, 50, 75 or 100% of what is possible).
  It sees only simple facts about each station: bikes now and in three hours, usual demand and returns, racks and driving times. It learns
  everything else from the beginning.

Both also see the time, the kind of the day, how busy the city should be, how many stations are empty and what the fleet is like.

**Reward**

- `expected` (default): the trips lost since the last decision, and how much the losses expected later have changed. A good tour is
  rewarded at once, although its effect comes hours later. This is potential-based shaping: it does not change which decisions are the best.
- `lost`: only the trips lost since the last decision. Harder to learn from, because every decision changes them only a little.

**Network.** `scorer` uses one small network that gives a score to each tour or station, so what it learns about one of them works
for all. `mlp` is a plain network that sees everything at once.

### Training

On the page “Agents”, or from the command line in the `backend` directory:

```bash
python -m simulator train --name "My agent"                 # default settings
python -m simulator train my_training.json --name "My agent"
python -m simulator agents                                  # list of agents with their results
```

The file has any of these settings; the rest stay at their defaults:

```json
{
  "approach": "stations", "reward": "expected", "algorithm": "PPO", "policy": "scorer",
  "steps": 1500000, "learning_rate": 0.0003, "gamma": 0.98, "n_envs": 8, "seed": 1,
  "fleet": {"trucks": 5, "capacity": 20},
  "periods": [["2023-05-15", "2023-09-10"]], "test_start": "2023-09-11", "test_days": 7
}
```

`steps` are decisions of trucks. Without `fleet` the agent learns with random fleets. The days of the test are never used in the training,
neither by the agent nor by the demand model.

Each agent has a folder in `backend/data/agents`:

| File | Content |
| --- | --- |
| `agent.json` | all settings, so the training can be repeated: `python -m simulator train data/agents/tours/agent.json` |
| `agent.pt` | weights of the network, plain numbers without any code |
| `progress.json` | results of the tests during the training, next to the planner and the simple rule |

Two trained agents are in the repository, *Tours* and *Stations*. They have not seen the days from 12 June to 9 July and from 4 September 2023, on which
they are compared in the benchmark.

The simulations of a training run in parallel only on Linux, also in Docker and WSL. On Windows and macOS they run one after another, which takes longer.

## Your own strategy in one file

Put a file in `backend/own_strategies`, for example `my_rule.py`, with one class derived from `Strategy`:

```python
import numpy as np

from simulator.strategies import Strategy, planned_changes


class MyRule(Strategy):
    """This text is shown on the page."""

    name = 'My rule'

    def decide(self, simulation, truck):
        bikes = simulation.state.bikes + planned_changes(simulation)    # with what other trucks are going to do
        source, destination = int(np.argmax(bikes)), int(np.argmin(bikes))
        load = min(simulation.fleet.capacity, (bikes[source] - bikes[destination]) // 2)
        if load < 3:
            return 15                                                   # ask again in 15 minutes
        return [(source, load), (destination, -load)]                   # take bikes, leave bikes
```

It appears on the page under “Own strategies”, and in scenarios its name is the name of the file: `"strategy": "my_rule"`. The file is read again
before every simulation, so changes work at once. When the strategy makes an error, the page shows the reason and the line.
[`example.py`](../backend/own_strategies/example.py) is another one to start from.

`decide` returns either a number of minutes to wait or a list of 1 to 12 stops `(station, bikes)`: positive numbers are taken from the station, negative ones are left there.
Impossible orders do no harm: a truck never takes more bikes than there are or than it can carry.

What a strategy can use:

| | |
| --- | --- |
| `simulation.state.bikes` | bikes at each station now |
| `planned_changes(simulation)` | bikes that trucks are going to bring to (+) and take from (−) each station |
| `simulation.now` | minutes since the start of the simulation |
| `simulation.dataset.local_time(simulation.start + simulation.now)` | date and time |
| `simulation.dataset` | stations: `station_names`, `lat`, `lon`, `racks`, `distance_km`, `features` |
| `simulation.trucks.place[truck]`, `.load[truck]` | where the truck is and how many bikes it has |
| `simulation.trucks.drive_minutes[a, b]`, `.drive_km[a, b]` | driving between stations; the last row and column is the depot |
| `simulation.fleet` | capacity, working hours, times and costs |
| `self.model.rate[cell, station]` | people per hour who want a bike; cells 0-23 are hours of a working day and 24-47 of a free one |
| `self.model.returns[cell, station]` | bikes that come back per hour |
| `self.goals`, `self.seed` | what counts in this scenario, and a number for random generators |

`prepare(self, simulation)` is called once before the start and is the place for longer calculations.

Please do not read `simulation.demand` or `simulation.requests`: they hold the people who will come, which nobody can know.

## From Python

```python
from simulator.scenario import Laboratory, Scenario
from simulator.simulation import Fleet
from simulator.system import load_system

laboratory = Laboratory(load_system())
rule, planner = laboratory.run_all([
    Scenario(name=name, strategy=name, days=14, fleet=Fleet(trucks=5)) for name in ('rule', 'planner')
], repeats=5)
print(planner.table()['served_share'])                  # mean and margin
print(planner.against(rule)['served_share'])            # difference on the same people
```
