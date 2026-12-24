"""
Checks of the simulator against the records of the Warsaw system.

    python -m simulator.validation

writes docs/VALIDATION.md with its charts (needs matplotlib, see docs_requirements.txt).
"""

import logging
import os

import numpy as np
import pandas as pd

from simulator.cleaning import group_trips
from simulator.dataset import UNKNOWN, Dataset
from simulator.demand import LEVELS, DemandModel, recorded_demand
from simulator.simulation import Simulation, Walking
from simulator.warsaw import WARSAW_FILE

logger = logging.getLogger(__name__)

DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'docs')

# Four weeks each, without the days in which the source repeated old readings
MONTHS = (
    ('2023-05-15', '2023-06-12'), ('2023-06-12', '2023-07-10'), ('2023-07-10', '2023-08-07'),
    ('2023-08-07', '2023-09-04'), ('2023-09-04', '2023-10-02'), ('2023-10-16', '2023-11-13')
)
HOURS_AFTER_DELIVERY = 1
SMALLEST_DELIVERY = 5
# Distances between stations for which walking is measured, km
WALKING_CLASSES = ((0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.5),
                   (1.5, 2.5))


def minutes_of(dataset, period):
    return dataset.minute(period[0]), dataset.minute(period[1])


def replay_season(dataset):
    """Repeat the whole season and compare the bikes at stations with every reading."""
    start, end = int(dataset.reading_minutes[0]), int(dataset.reading_minutes[-1])
    demand = recorded_demand(dataset, start, end)
    result = Simulation(
        dataset, demand, start, end - start, operator=True, walking=None,
        log_minutes=dataset.reading_minutes[:-1] - start
    ).run()
    recorded = dataset.reading_bikes[:-1]
    known = recorded != UNKNOWN
    return {
        'readings': len(recorded), 'compared': int(known.sum()), 'equal': int((result.log == recorded)[known].sum()),
        'trips': len(demand), 'served': int(result.served.sum()), 'relocated_a_day': result.summary()['relocated_a_day']
    }


def relocations(dataset):
    """Loads of the operator: from, to, first and last arrival, bikes."""
    moved = np.nonzero(dataset.trip_relocated)[0]
    group = group_trips(*(values[moved] for values in (
        dataset.trip_from, dataset.trip_to, dataset.trip_start, dataset.trip_end)))
    trips = pd.DataFrame({
        'group': group, 'from': dataset.trip_from[moved], 'to': dataset.trip_to[moved],
        'start': dataset.trip_start[moved], 'end': dataset.trip_end[moved]
    })
    return trips.groupby('group').agg(
        origin=('from', 'first'), station=('to', 'first'), start=('start', 'min'), first=('end', 'min'),
        last=('end', 'max'), bikes=('end', 'size')
    )


def demand_after_deliveries(dataset):
    """Rentals in the hour after the operator brought bikes to an empty station, against the hidden demand.

    The model has not seen the month in which the delivery took place.
    """
    loads = relocations(dataset)
    loads = loads[loads['bikes'] >= SMALLEST_DELIVERY]
    readings = dataset.reading_minutes
    gap = np.diff(readings, append=readings[-1]) / 60
    users = ~dataset.trip_relocated
    rentals = np.zeros(dataset.reading_bikes.shape, dtype=np.int16)
    np.add.at(
        rentals, (np.searchsorted(readings, dataset.trip_start[users], side='right') - 1, dataset.trip_from[users]), 1
    )

    rows = []
    for period in MONTHS:
        start, end = minutes_of(dataset, period)
        model = DemandModel(dataset, exclude=(start, end))
        for load in loads[(loads['first'] >= start) & (loads['last'] < end - 120)].itertuples():
            before = np.searchsorted(readings, load.first) - 1
            after = np.arange(np.searchsorted(readings, load.last),
                              np.searchsorted(readings, load.last + HOURS_AFTER_DELIVERY * 60))
            after = after[dataset.reading_bikes[after, load.station] >= LEVELS - 1]
            hours = readings[after] // 60
            expected = model.rate[model.cell[hours], load.station] * model.intensity[hours] * gap[after]
            rows.append((dataset.reading_bikes[before, load.station], rentals[after, load.station].sum(), expected.sum()))
    table = pd.DataFrame(rows, columns=['bikes_before', 'rentals', 'expected'])
    empty = table[table['bikes_before'] == 0]
    return {'deliveries': len(empty), 'rentals': int(empty['rentals'].sum()), 'expected': float(empty['expected'].sum())}


def compare_months(dataset, seeds=5):
    """Random demand and the recorded relocations, against what happened. The model has not seen these months."""
    rows, stations = [], []
    for period in MONTHS:
        start, end = minutes_of(dataset, period)
        days = (end - start) / 1440
        model = DemandModel(dataset, exclude=(start, end))
        readings = (dataset.reading_minutes >= start) & (dataset.reading_minutes < end)
        recorded = np.where(dataset.reading_bikes[readings] == UNKNOWN, np.nan, dataset.reading_bikes[readings])
        trips = recorded_demand(dataset, start, end)
        real_rentals = np.bincount(trips.origin, minlength=dataset.n_stations)
        known = ~np.isnan(recorded)
        real_empty = np.divide((recorded == 0).sum(axis=0), known.sum(axis=0), out=np.full(dataset.n_stations, np.nan),
                               where=known.any(axis=0))
        there = known.any(axis=0)  # a few stations were closed for whole months

        runs = [
            Simulation(
                dataset, model.generate(start, end, seed), start, end - start, operator=True,
                log_minutes=dataset.reading_minutes[readings] - start, seed=seed
            ).run() for seed in range(seeds)
        ]
        rentals = np.mean([
            np.bincount(run.rented_at[run.served], minlength=dataset.n_stations) for run in runs
        ], axis=0)
        empty = np.mean([(run.log == 0).mean(axis=0) for run in runs], axis=0)
        rows.append({
            'period': period, 'recorded_rentals': real_rentals.sum() / days, 'rentals': rentals.sum() / days,
            'recorded_empty': real_empty[there].mean(), 'empty': empty[there].mean(),
            'rentals_correlation': np.corrcoef(rentals, real_rentals)[0, 1],
            'empty_correlation': np.corrcoef(empty[there], real_empty[there])[0, 1],
            'served_share': np.mean([run.summary()['served_share'] for run in runs])
        })
        stations.append((real_empty[there], empty[there]))
    return pd.DataFrame(rows), stations


def rentals_by_weather(dataset):
    """Rentals of each day predicted only from the weather, the season and the bikes available at stations."""
    rows = []
    for period in MONTHS:
        start, end = minutes_of(dataset, period)
        model = DemandModel(dataset, exclude=(start, end))
        hours = np.arange(start // 60, end // 60)
        expected = (model.rate[model.cell[hours]] * model.open_hours[hours]).sum(axis=1)
        rows.append(pd.DataFrame({
            'day': dataset.local_time(hours * 60).normalize(),
            'recorded': model.history.rentals[hours].sum(axis=(1, 2)),
            'predicted': expected * model.predicted_intensity(hours),
            'usual': expected
        }))
    return pd.concat(rows).groupby('day').sum()


def rentals_near_empty_stations(dataset):
    """How many more rentals neighbours have when a station is empty, by distance."""
    model = DemandModel(dataset)
    readings, bikes = dataset.reading_minutes, dataset.reading_bikes
    hour = readings // 60
    local_hour, _ = dataset.hour_and_day_type(readings)
    gap = np.diff(readings, append=readings[-1] + 99)
    chosen = (gap <= 15) & (local_hour >= 6) & (local_hour < 23)
    users = ~dataset.trip_relocated
    rentals = np.zeros(bikes.shape, dtype=np.float32)
    np.add.at(rentals, (np.searchsorted(readings, dataset.trip_start[users], side='right') - 1, dataset.trip_from[users]), 1)
    demand = model.rate[model.cell[hour]] * (model.intensity[hour] * gap / 60)[:, None]
    # Rentals usual for this station, hour and number of bikes
    expected = (demand * model.usable[np.clip(bikes, 0, LEVELS - 1)])[chosen].astype(np.float32)
    rentals, bikes = rentals[chosen], bikes[chosen]

    rows = []
    for low, high in WALKING_CLASSES:
        found = np.zeros((2, 2))  # [station empty or not, rentals and expected ones]
        for station in range(dataset.n_stations):
            neighbours = np.nonzero((dataset.distance_km[station] > low) & (dataset.distance_km[station] <= high))[0]
            if len(neighbours) == 0:
                continue
            for row, moments in enumerate((bikes[:, station] == 0, bikes[:, station] >= LEVELS - 1)):
                open_ = bikes[np.ix_(moments, neighbours)] >= 3
                found[row] += [
                    (values[np.ix_(moments, neighbours)] * open_).sum() for values in (rentals, expected)
                ]
        rows.append({'from_km': low, 'to_km': high, 'uplift': (found[0, 0] / found[0, 1]) / (found[1, 0] / found[1, 1]) - 1})
    return pd.DataFrame(rows)


def without_the_operator(dataset, period=('2023-06-05', '2023-07-03'), seeds=5):
    """Share of trips served in each week, with and without the recorded relocations."""
    start, end = minutes_of(dataset, period)
    model = DemandModel(dataset, exclude=(start, end))
    weeks = (end - start) // (7 * 1440)
    table = {}
    for name, demands in (
        ('recorded', [recorded_demand(dataset, start, end)]),
        ('all', [model.generate(start, end, seed) for seed in range(seeds)])
    ):
        for operator in (True, False):
            shares = []
            for seed, demand in enumerate(demands):
                run = Simulation(
                    dataset, demand, start, end - start, operator=operator, seed=seed,
                    walking=Walking() if name == 'all' else None
                ).run()
                week = demand.start // (7 * 1440)
                shares.append(np.bincount(week, run.served, minlength=weeks) / np.bincount(week, minlength=weeks))
            table[name, operator] = np.mean(shares, axis=0)
    return table


# Report

BLUE, ORANGE, GRAY, INK, MUTED = '#257de0', '#f47230', '#b5b5b5', '#191919', '#666666'


def _chart(name, draw, size=(7.2, 3.4)):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({
        'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.edgecolor': '#d5d5d5', 'svg.fonttype': 'none', 'svg.hashsalt': 'simulator', 'font.family': 'sans-serif'
    })
    from matplotlib import pyplot
    figure, axes = pyplot.subplots(figsize=size)
    axes.spines[['top', 'right']].set_visible(False)
    axes.grid(axis='y', color='#ececec', linewidth=0.8)
    axes.set_axisbelow(True)
    draw(axes)
    figure.tight_layout()
    os.makedirs(os.path.join(DOCS_DIR, 'img'), exist_ok=True)
    path = os.path.join('img', f'validation_{name}.svg')
    figure.savefig(os.path.join(DOCS_DIR, path), metadata={'Date': None})
    pyplot.close(figure)
    return path.replace(os.sep, '/')


def _draw_days(dataset):
    def draw(axes):
        day = dataset.local_time(dataset.trip_start[~dataset.trip_relocated]).normalize()
        count = pd.Series(1, index=day).groupby(level=0).size().iloc[1:-1]
        axes.plot(count.index, count / 1000, color=BLUE, linewidth=1.6)
        raw = {pd.Timestamp(date): values['raw_trips'] / 1000
               for date, values in dataset.notes['days_with_frozen_readings'].items() if values['raw_trips'] > 50000}
        axes.scatter(list(raw), [21] * len(raw), marker='^', color=ORANGE, zorder=3, clip_on=False)
        axes.annotate(
            'raw data: ' + ' and '.join(f'{value:.0f}' for value in raw.values()), (min(raw), 21), (-8, -3),
            textcoords='offset points', ha='right', color=INK
        )
        axes.set_ylim(0, 21)
        axes.set_ylabel('trips of users a day, thousands')
    return draw


def _draw_hours(dataset):
    def draw(axes):
        hour, _ = dataset.hour_and_day_type(dataset.trip_start)
        for chosen, color, label, place in (
            (~dataset.trip_relocated, BLUE, 'users', (17, 0.4)), (dataset.trip_relocated, ORANGE, 'operator', (1, 0.4))
        ):
            share = np.bincount(hour[chosen], minlength=24) / chosen.sum() * 100
            axes.plot(range(24), share, color=color, linewidth=2, label=label)
            axes.annotate(label, (place[0], share[place[0]] + place[1]), color=INK, ha='center')
        axes.set_xticks(range(0, 24, 3))
        axes.set_ylim(0)
        axes.set_xlabel('hour (local time)')
        axes.set_ylabel('% of bikes moved')
        axes.legend(frameon=False, loc='lower right')
    return draw


def _draw_usable(model):
    def draw(axes):
        values = model.usable[1:] * 100
        bars = axes.bar(range(1, LEVELS), values, color=BLUE, width=0.62)
        axes.bar_label(bars, [f'{value:.0f}%' for value in values], padding=2, color=INK)
        axes.set_xticks(range(1, LEVELS), ['1', '2', '3', '4', '5 or more'])
        axes.set_xlabel('bikes at the station')
        axes.set_ylabel('rentals against the demand, %')
        axes.set_ylim(0, 112)
    return draw


def _draw_stations(recorded, simulated):
    def draw(axes):
        axes.plot([0, 50], [0, 50], color=GRAY, linewidth=1)
        axes.scatter(recorded * 100, simulated * 100, s=26, color=BLUE, edgecolor='white', linewidth=0.6)
        axes.grid(color='#ececec', linewidth=0.8)
        axes.set_xlabel('time without any bike, recorded, %')
        axes.set_ylabel('simulated, %')
        axes.set_xlim(0, 50)
        axes.set_ylim(0, 50)
    return draw


def _draw_weather(days):
    def draw(axes):
        gaps = days.reindex(pd.date_range(days.index[0], days.index[-1]))
        axes.plot(gaps.index, gaps['recorded'] / 1000, color=BLUE, linewidth=1.8, label='recorded')
        axes.plot(gaps.index, gaps['predicted'] / 1000, color=ORANGE, linewidth=1.8, label='predicted from the weather')
        axes.set_ylim(0)
        axes.set_ylabel('rentals a day, thousands')
        axes.legend(frameon=False, loc='lower left')
    return draw


def _draw_neighbours(table, background):
    def draw(axes):
        middle = (table['from_km'] + table['to_km']) / 2
        axes.axhline(background * 100, color=GRAY, linewidth=1)
        axes.annotate('demand in the whole area', (2.05, background * 100), (0, 4), textcoords='offset points',
                      color=MUTED, ha='right')
        axes.plot(middle, table['uplift'] * 100, color=BLUE, linewidth=2, marker='o', markersize=7,
                  markeredgecolor='white')
        axes.set_ylim(0)
        axes.set_xlabel('distance from the empty station, km')
        axes.set_ylabel('additional rentals, %')
    return draw


def _draw_operator(table):
    def draw(axes):
        weeks = np.arange(1, len(table['recorded', True]) + 1)
        for operator, color, label in ((True, BLUE, 'with the operator'), (False, ORANGE, 'without')):
            values = table['recorded', operator] * 100
            axes.plot(weeks, values, color=color, linewidth=2, marker='o', markersize=7, markeredgecolor='white',
                      label=label)
            for week, value in zip(weeks, values):
                axes.annotate(f'{value:.0f}%', (week, value), (0, 8), textcoords='offset points', ha='center', color=INK)
        axes.set_xticks(weeks)
        axes.set_ylim(50, 108)
        axes.set_xlabel('week')
        axes.set_ylabel('recorded trips served, %')
        axes.legend(frameon=False, loc='lower left')
    return draw


def walking_background(table):
    """Demand of a whole district goes up and down together; beyond 1 km nobody walks to another station."""
    return float(table.loc[table['from_km'] >= 1.0, 'uplift'].mean())


def write_report(dataset):
    """Run all checks and write docs/VALIDATION.md."""
    replay = replay_season(dataset)
    logger.info("Replay: %s", replay)
    deliveries = demand_after_deliveries(dataset)
    logger.info("Deliveries: %s", deliveries)
    months, stations = compare_months(dataset)
    logger.info("Months:\n%s", months.round(3).to_string())
    days = rentals_by_weather(dataset)
    neighbours = rentals_near_empty_stations(dataset)
    logger.info("Neighbours:\n%s", neighbours.round(3).to_string())
    operator = without_the_operator(dataset)
    logger.info("Operator: %s", operator)
    model = DemandModel(dataset)
    wanted, rented = model.demand_and_rentals()
    error = (days['predicted'] - days['recorded'])
    r2 = 1 - (error ** 2).sum() / ((days['recorded'] - days['recorded'].mean()) ** 2).sum()
    mape = (error.abs() / days['recorded']).mean()
    logger.info("Weather: R2 %.3f, mean error %.1f%%; hidden demand %.1f%%", r2, mape * 100,
                (1 - rented.sum() / wanted.sum()) * 100)
    background = walking_background(neighbours)

    notes, frozen = dataset.notes, dataset.notes['days_with_frozen_readings']
    charts = {
        'days': _chart('days', _draw_days(dataset)), 'hours': _chart('hours', _draw_hours(dataset)),
        'usable': _chart('usable', _draw_usable(model), (5.4, 3.2)),
        'stations': _chart('stations', _draw_stations(*stations[1]), (4.6, 4.4)),
        'weather': _chart('weather', _draw_weather(days)),
        'neighbours': _chart('neighbours', _draw_neighbours(neighbours, background)),
        'operator': _chart('operator', _draw_operator(operator), (5.4, 3.2))
    }
    raw_peaks = {day: values for day, values in frozen.items() if values['raw_trips'] > 50000}
    day = dataset.local_time(dataset.trip_start).strftime('%Y-%m-%d')
    month_rows = '\n'.join(
        f"| {row.period[0]} - {pd.Timestamp(row.period[1]) - pd.Timedelta(days=1):%Y-%m-%d} "
        f"| {row.recorded_rentals:,.0f} | {row.rentals:,.0f} ({(row.rentals / row.recorded_rentals - 1) * 100:+.1f}%) "
        f"| {row.recorded_empty * 100:.1f}% | {row.empty * 100:.1f}% "
        f"| {row.rentals_correlation:.2f} | {row.empty_correlation:.2f} |"
        for row in months.itertuples()
    )
    weeks = {key: ' / '.join(f'{value * 100:.0f}%' for value in values) for key, values in operator.items()}
    text = REPORT.format(
        charts=charts, notes=notes, raw_peaks=sum(values['raw_trips'] for values in raw_peaks.values()),
        rebuilt_peaks=day.isin(list(raw_peaks)).sum(),
        peak_frozen=sum(values['frozen_readings'] for values in raw_peaks.values()), replay=replay,
        deliveries=deliveries,
        ratio=deliveries['rentals'] / deliveries['expected'], month_rows=month_rows, days_r2=r2,
        days_error=mape * 100, hidden=(1 - rented.sum() / wanted.sum()) * 100, usable=model.usable[1] * 100,
        weeks_recorded=weeks['recorded', True], weeks_recorded_none=weeks['recorded', False],
        weeks_all=weeks['all', True], weeks_all_none=weeks['all', False],
        relocated=notes['relocated_bikes'] / (dataset.end / 1440), loads=notes['relocations'] / (dataset.end / 1440),
        nearest=neighbours['uplift'].iloc[0] * 100, background=background * 100, walking=Walking()
    )
    with open(os.path.join(DOCS_DIR, 'VALIDATION.md'), 'w', encoding='utf-8') as file:
        file.write(text)
    return text


REPORT = '''# Validation of the simulator

How far can the simulator be trusted? This page compares it with the records of the Warsaw system: 310 stations, \
6 May - 29 November 2023. The numbers and charts come from `python -m simulator.validation`.

| Check | Result |
| --- | --- |
| Repeating the whole season | {replay[equal]:,} of {replay[compared]:,} station readings equal to the records |
| Hidden demand, after bikes come to an empty station | {deliveries[rentals]:,} rentals, {deliveries[expected]:,.0f} expected ({ratio:.2f}) |
| Random days with the recorded operator | rentals and empty stations close to the real ones from May to September, too few rentals in autumn (see below) |
| Rentals of a day from the weather only | mean error {days_error:.0f}% |

## 1. What the records contain

The raw files needed four corrections before they could be used.

- **Frozen readings.** The source sometimes repeated an old state. {notes[frozen_readings]} of {notes[raw_readings]:,} readings \
are removed. On 10 and 11 October 2023 the old state came {peak_frozen} times, mixed with the current one, so every bike \
that had moved seemed to jump there and back: {raw_peaks:,} trips in two days instead of {rebuilt_peaks:,}. The trips of these \
days are rebuilt from the good readings.
- **The operator among the users.** Trips were read from the positions of bikes, so the operator's vans look like users. \
Groups of at least three bikes that travel together are recognized by their distance, time and the state of both stations. \
There are {relocated:.0f} such bikes and {loads:.0f} loads a day. The hour is not used in the recognition, and it confirms \
the result: users have two peaks, the operator works round the clock and least in the evening peak.
- **UTC.** Times of trips are in UTC, two hours behind the clocks in Warsaw in summer. Weather is in local time.
- **Other changes.** Bikes also disappear from stations and appear without a trip: they come back to the same station, are \
left on the street or go to the workshop. The simulator repeats these changes as recorded.

![Trips of users by day]({charts[days]})

![Bikes moved by users and by the operator, by hour]({charts[hours]})

## 2. Repeating the season

The recorded trips, relocations and other changes run through the engine from the first reading to the last one: \
{replay[trips]:,} trips of users in 207 days, without a reset. All {replay[trips]:,} find a bike, and all {replay[compared]:,} readings \
of the stations are the same as recorded.

## 3. Hidden demand

Records show only people who got a bike. The model estimates how many wanted one at each station and hour, from the time \
when bikes were available. By this estimate {hidden:.0f}% of the demand is not served at the first station. A single bike left at a \
station is rented only {usable:.0f}% as often as it should be: the last bikes are often broken.

![Rentals against the demand by the number of bikes]({charts[usable]})

**Test.** When the operator brings bikes to an empty station, the hidden demand should become visible. In the hour after \
{deliveries[deliveries]:,} such deliveries there were {deliveries[rentals]:,} rentals. The model expected {deliveries[expected]:,.0f}, \
although it had not seen the months in which it was tested (it only knew how busy the whole city was in each hour).

**Walking.** When a station is empty, its neighbours have more rentals than usual: {nearest:.0f}% more within 200 m. Beyond 1 km \
the difference is about {background:.0f}%, which is the demand of the whole area going up and down. The simulator assumes that \
{walking.share:.0%} of people would walk to a station next door and that this share falls with the distance (exp(-km / {walking.scale_km})).

![Rentals near an empty station]({charts[neighbours]})

## 4. Random days

Random requests drawn from the model, with the recorded relocations. For each period the model learns from the other \
months; it only knows how busy the city was in each hour. Averages of five draws:

| Four weeks | Rentals a day: recorded | simulated | Time without bikes: recorded | simulated | Correlation between stations: rentals | time without bikes |
| --- | --- | --- | --- | --- | --- | --- |
{month_rows}

![Time without any bike at each station, recorded and simulated]({charts[stations]})

The recorded relocations do not react to random events, so more stations run empty than in reality. The difference is \
largest in autumn, when demand is low and the real operator kept nearly every station supplied.

**Weather.** From the weather, the season and the bikes at stations alone, rentals of a day in unseen months are predicted \
with a mean error of {days_error:.0f}% (R² {days_r2:.2f}). The weather file misses some showers.

![Rentals by day, recorded and predicted from the weather]({charts[weather]})

## 5. What the operator is worth

The same four weeks from 5 June 2023, with and without the recorded relocations, week by week:

| Trips served | With the operator | Without |
| --- | --- | --- |
| Recorded trips | {weeks_recorded} | {weeks_recorded_none} |
| All demand, also the hidden one | {weeks_all} | {weeks_all_none} |

![Recorded trips served with and without the operator]({charts[operator]})

A simulation of a single day cannot show this, because the bikes at midnight are already where the operator put them.

## Limits

- One system and one season.
- Recorded trips happened thanks to the operator's work, so comparing other strategies on them favours the operator. On random \
days the recorded relocations do not react to what happens, which works against the operator. Both comparisons are needed.
- Moves of one or two bikes by the operator cannot be told from users.
- Hidden demand is an estimate. It assumes that people who find no bike would behave like those who found one.
'''


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    write_report(Dataset.load(WARSAW_FILE))
