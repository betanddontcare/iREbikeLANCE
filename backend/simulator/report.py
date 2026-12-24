"""
Report of simulations: a page to read and print, and tables with all numbers, in one archive.
"""

import csv
import io
import json
import time
import zipfile
from html import escape

import numpy as np

from config import VERSION
from simulator import engine

# Name in the results, title, unit, factor, digits
MEASURES = (
    ('served_share', 'People served', '%', 100, 1), ('served_a_day', 'Served a day', '', 1, 0),
    ('empty_share', 'Time without bikes', '%', 100, 1), ('relocated_a_day', 'Bikes moved a day', '', 1, 0),
    ('truck_km_a_day', 'Truck distance a day', 'km', 1, 0), ('cost_a_day', 'Cost of trucks a day', 'currency', 1, 0)
)
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17')  # in this order for color-blind readers
MAP_COLORS = ('#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e')
INK, QUIET, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'

STYLE = f"""
body {{ font: 15px/1.5 system-ui, -apple-system, 'Segoe UI', sans-serif; color: {INK}; margin: 0 auto; max-width: 980px;
  padding: 32px 20px; }}
h1 {{ font-size: 28px; margin: 0 0 4px; }} h2 {{ font-size: 19px; margin: 36px 0 8px; }}
p {{ margin: 6px 0; }} .quiet {{ color: {QUIET}; }}
.wide {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 7px 10px; border-bottom: 1px solid {GRID}; text-align: right; white-space: nowrap; }}
th {{ font-weight: 600; font-size: 13px; white-space: normal; vertical-align: bottom; }}
th:first-child, td:first-child {{ text-align: left; white-space: normal; min-width: 130px; }}
svg {{ max-width: 100%; height: auto; }} svg text {{ font: 12px system-ui, sans-serif; fill: {QUIET}; }}
.maps {{ display: flex; flex-wrap: wrap; gap: 16px; }} .maps figure {{ margin: 0; flex: 1 1 280px; max-width: 460px; }}
figcaption {{ font-weight: 600; margin-bottom: 4px; }} pre {{ background: #f9f9f9; padding: 12px; overflow-x: auto; font-size: 12px; }}
@media print {{ body {{ max-width: none; padding: 0; }} h2, figure, tr {{ break-inside: avoid; }} }}
"""


def number(value, factor=1, digits=1, sign=''):
    """'12.3 ± 0.4' for a pair (mean, margin)."""
    mean, margin = value
    if mean is None:
        return '–'
    mean, margin = round(mean * factor, digits), None if margin is None else round(margin * factor, digits)
    if mean == 0 and not margin:
        return f'{0:.{digits}f}'
    text = f'{mean:{sign},.{digits}f}'.replace('-', '−')
    return text if margin is None else f'{text} ± {margin:,.{digits}f}'


def _table(header, rows):
    cells = ''.join(f'<th>{escape(name)}</th>' for name in header)
    lines = ''.join('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>' for row in rows)
    return f'<div class="wide"><table><thead><tr>{cells}</tr></thead><tbody>{lines}</tbody></table></div>'


def _short(text, length):
    return text if len(text) <= length else text[:length - 1] + '…'


def _bars(answers):
    """Share of people served, with confidence intervals."""
    left, width, row = 250, 620, 34
    height = row * len(answers) + 30
    x = lambda share: left + share * width
    parts = []
    for tick in range(0, 101, 20):
        parts.append(f'<line x1="{x(tick / 100):.0f}" x2="{x(tick / 100):.0f}" y1="0" y2="{height - 26}" stroke="{GRID}"/>'
                     f'<text x="{x(tick / 100):.0f}" y="{height - 8}" text-anchor="middle">{tick}%</text>')
    for place, answer in enumerate(answers):
        mean, margin = answer.table()['served_share']
        middle = row * place + row / 2
        parts.append(f'<text x="{left - 10}" y="{middle + 4}" text-anchor="end" style="fill:{INK}">'
                     f'{escape(_short(answer.scenario.name, 38))}</text>')
        parts.append(f'<rect x="{left}" y="{middle - 9}" width="{max(mean * width, 1):.1f}" height="18" rx="4" fill="{COLORS[0]}"/>')
        if margin:
            low, high = x(max(mean - margin, 0)), x(min(mean + margin, 1))
            parts.append(f'<path d="M{low:.1f} {middle}H{high:.1f}M{low:.1f} {middle - 5}v10M{high:.1f} {middle - 5}v10" '
                         f'stroke="{INK}" stroke-width="1.5" fill="none"/>')
        parts.append(f'<text x="{x(min(mean + (margin or 0), 1)) + 8:.1f}" y="{middle + 4}" style="fill:{INK}">'
                     f'{mean * 100:.1f}%</text>')
    return f'<svg viewBox="0 0 {left + width + 60} {height}" role="img" aria-label="Share of people served">{"".join(parts)}</svg>'


def _clock(answers):
    """Share of people served by the hour of the day."""
    left, top, width, height = 46, 10, 860, 240
    x, y = lambda hour: left + hour / 23 * width, lambda share: top + (1 - share) * height
    parts = []
    for tick in range(0, 101, 20):
        parts.append(f'<line x1="{left}" x2="{left + width}" y1="{y(tick / 100):.0f}" y2="{y(tick / 100):.0f}" stroke="{GRID}"/>'
                     f'<text x="{left - 8}" y="{y(tick / 100) + 4:.0f}" text-anchor="end">{tick}%</text>')
    for hour in range(0, 24, 3):
        parts.append(f'<text x="{x(hour):.0f}" y="{top + height + 20}" text-anchor="middle">{hour}:00</text>')
    legend = []
    for color, answer in zip(COLORS, answers):
        requests, served = by_clock(answer)
        points = ' '.join(f'{x(hour):.1f},{y(served[hour] / requests[hour]):.1f}' for hour in range(24) if requests[hour] > 0)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        legend.append(f'<span style="margin-right:18px"><span style="display:inline-block;width:14px;height:3px;background:{color};'
                      f'vertical-align:middle;margin-right:6px"></span>{escape(answer.scenario.name)}</span>')
    return (f'<p>{"".join(legend)}</p><svg viewBox="0 0 {left + width + 20} {top + height + 30}" role="img" '
            f'aria-label="Share of people served by hour">{"".join(parts)}</svg>')


def by_clock(answer):
    """Requests and served requests in every hour of the day, in the first simulation."""
    hours = answer.by_hour()
    clock, _ = answer.world.dataset.hour_and_day_type(answer.world.start + np.arange(len(hours['requests'])) * 60)
    return tuple(np.bincount(clock, hours[name], minlength=24) for name in ('requests', 'served'))


def _map(answer, width=440):
    """Stations: the larger the circle the more people come, the darker the more of them find no bike."""
    data, stations = answer.world.dataset, answer.stations()
    lat, lon = data.lat, data.lon
    squeeze = np.cos(np.radians(lat.mean()))
    scale = (width - 20) / max((lon.max() - lon.min()) * squeeze, 1e-9)
    height = (lat.max() - lat.min()) * scale + 20
    requests = stations['requests_a_day']
    lost = 1 - stations['served_a_day'] / np.maximum(requests, 1e-9)
    radius = 1.5 + 7 * np.sqrt(requests / max(requests.max(), 1e-9))
    parts = []
    for station in np.argsort(-radius):
        level = int(np.clip(lost[station] * len(MAP_COLORS) / 0.7, 0, len(MAP_COLORS) - 1)) if requests[station] > 0 else 0
        parts.append(
            f'<circle cx="{10 + (lon[station] - lon.min()) * squeeze * scale:.1f}" cy="{10 + (lat.max() - lat[station]) * scale:.1f}" '
            f'r="{radius[station]:.1f}" fill="{MAP_COLORS[level]}" stroke="#fff" stroke-width="0.7"><title>'
            f'{escape(str(data.station_names[station]))}: {requests[station]:.0f} people a day, {lost[station] * 100:.0f}% without a bike'
            '</title></circle>'
        )
    return (f'<figure><figcaption>{escape(answer.scenario.name)}</figcaption><svg viewBox="0 0 {width} {height:.0f}" role="img" '
            f'aria-label="Map of stations">{"".join(parts)}</svg></figure>')


def build_page(answers, repeats, records=None, title='Simulation report'):
    """The whole report as one HTML page that needs nothing else. `records`: see Laboratory.records()."""
    first = answers[0].scenario
    data = answers[0].world.original
    rows = [[answer.scenario.name] + [number(answer.table()[name], factor, digits) for name, _, _, factor, digits in MEASURES]
            for answer in answers]
    if records:
        rows.append(['What really happened (served: estimate)', f"{records['served_share'] * 100:.1f}",
                     f"{records['rentals_a_day']:,.0f}", f"{records['empty_share'] * 100:.1f}", f"{records['relocated_a_day']:,.0f}",
                     '–', '–'])
    currency = data.notes.get('currency', 'PLN')
    header = ['Scenario'] + [f"{name} [{unit.replace('currency', currency)}]" if unit else name for _, name, unit, _, _ in MEASURES]
    parts = [
        f'<h1>{escape(title)}</h1>',
        f'<p class="quiet">{escape(data.name)}, {first.days} days from {escape(first.start)}, {repeats} simulations of each scenario. '
        f'Made on {time.strftime("%Y-%m-%d %H:%M")} with iREbikeLANCE {VERSION}.</p>',
        '<h2>Results</h2>', _table(header, rows), '<h2>People served</h2>', _bars(answers)
    ]
    if len(answers) > 1:
        rows = []
        for answer in answers[1:]:
            difference = answer.against(answers[0])
            rows.append([answer.scenario.name] + [number(difference[name], factor, digits, '+') for name, _, _, factor, digits in MEASURES]
                        + [number(difference['cost_of_a_trip'], 1, 2)])
        parts += [f'<h2>Differences to “{escape(first.name)}”</h2>', _table(header + [f'Cost of one more trip [{currency}]'], rows)]
    parts += ['<h2>People served by hour</h2>', _clock(answers[:len(COLORS)])]
    if len(answers) > len(COLORS):
        parts.append(f'<p class="quiet">The first {len(COLORS)} scenarios; all are in the tables.</p>')
    parts += [
        '<h2>Where people find no bike</h2>',
        '<p class="quiet">The larger the circle, the more people come. The darker, the more of them find no bike '
        '(the darkest: over 60%).</p>',
        f'<div class="maps">{"".join(_map(answer) for answer in answers[:4])}</div>',
        '<h2>How to read it</h2>',
        '<p>± is half of the 95% confidence interval of the mean. Scenarios meet the same people, so differences between them are '
        'more certain than the results themselves.</p>',
        '<p>Demand is generated by a model learned from all other days of the season. It also has the people who found no bike; their '
        'number is an estimate. Speed, times of work and costs of trucks are the assumptions listed below.</p>'
        if first.demand == 'generated' else '<p>Demand is the recorded trips, without the people who found no bike.</p>',
        '<h2>Settings</h2>'
    ]
    for answer in answers:
        parts.append(f'<details><summary>{escape(answer.scenario.name)}</summary><pre>'
                     f'{escape(json.dumps(answer.scenario.to_dict(), indent=2, ensure_ascii=False))}</pre></details>')
    return ('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<title>{escape(title)}</title><style>{STYLE}</style></head><body>{"".join(parts)}</body></html>')


def _csv(header, rows):
    file = io.StringIO()
    writer = csv.writer(file, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    return file.getvalue()


def build_tables(answers):
    """All numbers as CSV files: {name: text}."""
    names = list(answers[0].summaries[0])
    runs, means, stations, hours, stops = [], [], [], [], []
    for answer in answers:
        name, data = answer.scenario.name, answer.world.dataset
        runs += [[name, seed] + [summary[key] for key in names] for seed, summary in enumerate(answer.summaries)]
        means += [[name, key, mean, '' if margin is None else margin] for key, (mean, margin) in answer.table().items()]
        values = answer.stations()
        stations += [
            [name, data.station_ids[number], data.station_names[number], data.lat[number], data.lon[number], data.racks[number]]
            + [round(float(column[number]), 4) for column in values.values()] for number in range(data.n_stations)
        ]
        by_hour = answer.by_hour()
        times = data.local_time(answer.world.start + np.arange(answer.scenario.days * 24) * 60).strftime('%Y-%m-%d %H:%M')
        hours += [[name, moment] + [round(float(column[number]), 3) for column in by_hour.values()]
                  for number, moment in enumerate(times)]
        for row in answer.first.truck_log:
            station = int(row[1])
            stops.append([name, int(row[0]) + 1, data.station_names[station] if station < data.n_stations else 'Depot']
                         + [round(float(value), 2) for value in row[2:]])
    return {
        'runs.csv': _csv(['scenario', 'simulation'] + names, runs),
        'summary.csv': _csv(['scenario', 'result', 'mean', 'margin_95'], means),
        'stations.csv': _csv(['scenario', 'id', 'station', 'lat', 'lon', 'racks', 'requests_a_day', 'served_a_day', 'empty_share',
                              'mean_bikes'], stations),
        'hours.csv': _csv(['scenario', 'local_time', 'requests', 'served', 'empty_stations'], hours),
        'truck_stops.csv': _csv(['scenario', 'truck', 'station'] + list(engine.TRUCK_LOG_COLUMNS[2:]), stops)
    }


README = """Results of a simulation made with iREbikeLANCE {version}.

report.html       everything to read or print
summary.csv       mean and half of the 95% confidence interval of every result
runs.csv          results of every single simulation
stations.csv      results of every station, on average in all simulations
hours.csv         results of every hour, in the first simulation
truck_stops.csv   every stop of the trucks in the first simulation; times in minutes from the start
scenario_*.json   settings; to repeat the simulations, in the backend directory:

    python -m simulator --repeats {repeats} compare {files}
"""


def pack_report(answers, repeats, records=None, title='Simulation report'):
    """The page, the tables and the settings in one archive, as a file in memory."""
    archive = io.BytesIO()
    files = [f'scenario_{number}.json' for number in range(1, len(answers) + 1)]
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as target:
        target.writestr('report.html', build_page(answers, repeats, records, title))
        for name, text in build_tables(answers).items():
            target.writestr(name, text)
        for name, answer in zip(files, answers):
            target.writestr(name, json.dumps(answer.scenario.to_dict(), indent=2, ensure_ascii=False))
        target.writestr('README.txt', README.format(version=VERSION, repeats=repeats, files=' '.join(files)))
    archive.seek(0)
    return archive
