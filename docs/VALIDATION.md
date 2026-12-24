# Validation of the simulator

How far can the simulator be trusted? This page compares it with the records of the Warsaw system: 310 stations, 6 May - 29 November 2023. The numbers and charts come from `python -m simulator.validation`.

| Check | Result |
| --- | --- |
| Repeating the whole season | 18,325,115 of 18,325,115 station readings equal to the records |
| Hidden demand, after bikes come to an empty station | 13,398 rentals, 13,579 expected (0.99) |
| Random days with the recorded operator | rentals and empty stations close to the real ones from May to September, too few rentals in autumn (see below) |
| Rentals of a day from the weather only | mean error 17% |

## 1. What the records contain

The raw files needed four corrections before they could be used.

- **Frozen readings.** The source sometimes repeated an old state. 329 of 59,694 readings are removed. On 10 and 11 October 2023 the old state came 188 times, mixed with the current one, so every bike that had moved seemed to jump there and back: 225,756 trips in two days instead of 22,862. The trips of these days are rebuilt from the good readings.
- **The operator among the users.** Trips were read from the positions of bikes, so the operator's vans look like users. Groups of at least three bikes that travel together are recognized by their distance, time and the state of both stations. There are 743 such bikes and 126 loads a day. The hour is not used in the recognition, and it confirms the result: users have two peaks, the operator works round the clock and least in the evening peak.
- **UTC.** Times of trips are in UTC, two hours behind the clocks in Warsaw in summer. Weather is in local time.
- **Other changes.** Bikes also disappear from stations and appear without a trip: they come back to the same station, are left on the street or go to the workshop. The simulator repeats these changes as recorded.

![Trips of users by day](img/validation_days.svg)

![Bikes moved by users and by the operator, by hour](img/validation_hours.svg)

## 2. Repeating the season

The recorded trips, relocations and other changes run through the engine from the first reading to the last one: 2,637,442 trips of users in 207 days, without a reset. All 2,637,442 find a bike, and all 18,325,115 readings of the stations are the same as recorded.

## 3. Hidden demand

Records show only people who got a bike. The model estimates how many wanted one at each station and hour, from the time when bikes were available. By this estimate 28% of the demand is not served at the first station. A single bike left at a station is rented only 39% as often as it should be: the last bikes are often broken.

![Rentals against the demand by the number of bikes](img/validation_usable.svg)

**Test.** When the operator brings bikes to an empty station, the hidden demand should become visible. In the hour after 6,492 such deliveries there were 13,398 rentals. The model expected 13,579, although it had not seen the months in which it was tested (it only knew how busy the whole city was in each hour).

**Walking.** When a station is empty, its neighbours have more rentals than usual: 25% more within 200 m. Beyond 1 km the difference is about 4%, which is the demand of the whole area going up and down. The simulator assumes that 30% of people would walk to a station next door and that this share falls with the distance (exp(-km / 0.5)).

![Rentals near an empty station](img/validation_neighbours.svg)

## 4. Random days

Random requests drawn from the model, with the recorded relocations. For each period the model learns from the other months; it only knows how busy the city was in each hour. Averages of five draws:

| Four weeks | Rentals a day: recorded | simulated | Time without bikes: recorded | simulated | Correlation between stations: rentals | time without bikes |
| --- | --- | --- | --- | --- | --- | --- |
| 2023-05-15 - 2023-06-11 | 16,094 | 16,988 (+5.6%) | 9.4% | 9.7% | 0.98 | 0.90 |
| 2023-06-12 - 2023-07-09 | 16,470 | 16,425 (-0.3%) | 8.1% | 9.5% | 0.99 | 0.92 |
| 2023-07-10 - 2023-08-06 | 14,754 | 14,524 (-1.6%) | 7.4% | 9.6% | 0.98 | 0.92 |
| 2023-08-07 - 2023-09-03 | 14,493 | 14,472 (-0.1%) | 8.2% | 9.3% | 0.98 | 0.92 |
| 2023-09-04 - 2023-10-01 | 13,911 | 14,164 (+1.8%) | 8.8% | 9.5% | 0.97 | 0.90 |
| 2023-10-16 - 2023-11-12 | 6,779 | 5,959 (-12.1%) | 1.7% | 7.9% | 0.92 | 0.65 |

![Time without any bike at each station, recorded and simulated](img/validation_stations.svg)

The recorded relocations do not react to random events, so more stations run empty than in reality. The difference is largest in autumn, when demand is low and the real operator kept nearly every station supplied.

**Weather.** From the weather, the season and the bikes at stations alone, rentals of a day in unseen months are predicted with a mean error of 17% (R² 0.69). The weather file misses some showers.

![Rentals by day, recorded and predicted from the weather](img/validation_weather.svg)

## 5. What the operator is worth

The same four weeks from 5 June 2023, with and without the recorded relocations, week by week:

| Trips served | With the operator | Without |
| --- | --- | --- |
| Recorded trips | 100% / 100% / 100% / 100% | 88% / 83% / 83% / 82% |
| All demand, also the hidden one | 72% / 72% / 70% / 71% | 65% / 61% / 59% / 60% |

![Recorded trips served with and without the operator](img/validation_operator.svg)

A simulation of a single day cannot show this, because the bikes at midnight are already where the operator put them.

## Limits

- One system and one season.
- Recorded trips happened thanks to the operator's work, so comparing other strategies on them favours the operator. On random days the recorded relocations do not react to what happens, which works against the operator. Both comparisons are needed.
- Moves of one or two bikes by the operator cannot be told from users.
- Hidden demand is an estimate. It assumes that people who find no bike would behave like those who found one.
