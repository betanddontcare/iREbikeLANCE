# Benchmark of strategies

This file is written by `python -m simulator.benchmark` (in the `backend` directory). It compares everything that can move bikes in the simulator, on days that neither the demand model nor the agents have seen: four weeks from 12 June and four weeks from 4 September 2023. How the strategies work is described in [STRATEGIES.md](./STRATEGIES.md).

The main number is the **share of people who get a bike**, in %. It counts also the people whom the records do not show, because they left with nothing; their number is an estimate ([validation](./VALIDATION.md)). ± is half of the 95% confidence interval from 5 simulations with random demand. All strategies meet the same people.

## The same trucks

Five trucks for 20 bikes, at work from 5 to 23, two minutes for a stop and 45 seconds for a bike. These numbers are assumptions, not data of the operator. Costs: 70 PLN for an hour of a truck with a driver and 1.20 PLN for a kilometre.

| Five trucks | June | September | Bikes moved a day (June) | Truck km a day (June) | Cost of one more trip, PLN (June) |
| --- | --- | --- | --- | --- | --- |
| No trucks | 61.2 ± 0.5 | 61.1 ± 0.4 | 0 | 0 | – |
| Recorded relocations, repeated | 70.7 ± 0.4 | 71.2 ± 0.4 | 769 ± 12 | 0 | – |
| Random moves | 62.9 ± 0.5 | 63.1 ± 0.4 | 366 ± 6 | 1,898 ± 9 | 21.88 |
| Simple rule | 76.0 ± 0.1 | 77.7 ± 0.1 | 780 ± 3 | 1,590 ± 6 | 2.40 |
| Agent *Stations* | 82.6 ± 0.1 | 83.8 ± 0.2 | 1,741 ± 7 | 1,057 ± 4 | 1.53 |
| Planner | 84.4 ± 0.1 | 86.8 ± 0.1 | 1,555 ± 3 | 1,105 ± 6 | 1.42 |
| Agent *Tours* | 84.4 ± 0.1 | 86.8 ± 0.1 | 1,552 ± 6 | 1,105 ± 5 | 1.42 |
| What really happened (estimate) | 71.1 | 70.6 | 971 | – | – |

Differences to the planner in June, in percentage points, measured on the same people:

- agent *Tours*, which chooses among the best tours of the planner: −0.01 ± 0.07
- agent *Stations*, which has learned everything from the beginning: −1.88 ± 0.11
- simple rule: −8.48 ± 0.11

"Recorded relocations, repeated" makes the relocations of the real operator on random days, where they do not fit to what happens. Some of them are not possible then, so they move 769 bikes a day. It is a lower limit for the real operator; the last row is what the operator achieved.

## Fleets of other sizes

Share of people who get a bike in June:

| Trucks | 1 | 2 | 3 | 5 | 8 | 12 |
| --- | --- | --- | --- | --- | --- | --- |
| Simple rule | 67.6 ± 0.3 | 70.6 ± 0.2 | 72.8 ± 0.2 | 76.0 ± 0.1 | 79.0 ± 0.1 | 81.4 ± 0.1 |
| Agent *Stations* | 71.2 ± 0.2 | 76.0 ± 0.2 | 79.1 ± 0.1 | 82.6 ± 0.1 | 84.7 ± 0.1 | 86.0 ± 0.1 |
| Planner | 71.4 ± 0.3 | 76.8 ± 0.2 | 80.3 ± 0.2 | 84.4 ± 0.1 | 87.4 ± 0.1 | 89.4 ± 0.1 |
| Agent *Tours* | 71.4 ± 0.2 | 76.9 ± 0.2 | 80.3 ± 0.1 | 84.4 ± 0.1 | 87.4 ± 0.1 | 89.4 ± 0.1 |

The agents have learned with random fleets, from one truck to ten, so the same agent works with all of them.

## At the pace of the real operator

The trucks above are faster than the real ones. From the records: a load has about six bikes and seldom more than ten, takes about an hour, and about eight vans work at once, day and night ([validation](./VALIDATION.md)). With vans for 10 bikes, 21 minutes for a stop and work around the clock the results in June are:

| At the pace of the operator | 4 vans | 8 vans |
| --- | --- | --- |
| Simple rule | 72.3 ± 0.2 | 76.2 ± 0.2 |
| Agent *Stations* | 75.7 ± 0.2 | 81.4 ± 0.1 |
| Planner | 76.9 ± 0.3 | 83.7 ± 0.1 |
| Agent *Tours* | 77.0 ± 0.2 | 83.7 ± 0.1 |

With eight such vans the planner serves 83.7 ± 0.1% of people and the simple rule 76.2 ± 0.2%. The estimate for the real operator on the same days is 71.1%. The planner knows the demand of the whole season and nothing goes wrong in its work: no traffic jams, broken bikes to collect or stations that cannot be reached. So this is a limit of what better decisions could give, not a promise.

## Recorded trips only

| Five trucks | Recorded trips served |
| --- | --- |
| No trucks | 84.5 |
| Simple rule | 96.1 |
| Agent *Stations* | 94.8 |
| Planner | 97.2 |
| Agent *Tours* | 97.2 |

Recorded trips took place thanks to the real operator, so with the operator's work all of them are served by definition.

## Memory of the planner

The planner assumes that the effect of a tour lasts for some time (`memory_hours`), and chooses this time from the size of the fleet: a large one comes back to every station soon. The choice was tuned on other days (three weeks from 7 August):

| Memory of the planner | 3 h | 6 h | 12 h | 24 h | 36 h | chosen by the planner |
| --- | --- | --- | --- | --- | --- | --- |
| 2 trucks | 77.8 | 78.6 | 79.1 | 79.1 | 79.0 | 79.1 (28 h) |
| 5 trucks | 86.0 | 86.5 | 86.6 | 86.1 | 85.8 | 86.5 (11 h) |
| 12 trucks | 91.1 | 90.9 | 90.1 | 89.0 | 88.2 | 91.1 (5 h) |
| 8 slow vans | 84.9 | 85.7 | 85.9 | 85.5 | 85.1 | 85.9 (9 h) |
