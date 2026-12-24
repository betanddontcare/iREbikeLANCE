import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
import { getJson } from '../api';
import DayRuler from './DayRuler';
import ReplayMap, { createMapGroup } from './ReplayMap';
import { LOST_RAMP, MOST_LOST, drawAverage, drawDay, lostShareOf } from './drawing';
import { DAY, bikesAt, clockText, dateText, prepareReplay, statsAt } from './dayModel';
import { LETTERS, colorOf } from './scenarios';

const SPEEDS = [10, 30, 60, 120]; // simulated minutes in a second
const START = 8 * 60;

export const Letter = ({ index }) => (
  <span
    className="inline-flex items-center justify-center w-6 h-6 rounded-sm text-white text-sm font-bold shrink-0"
    style={{ background: colorOf(index) }}
  >
    {LETTERS[index] ?? index + 1}
  </span>
);

const Figure = ({ label, value, tone = 'text-ink' }) => (
  <div>
    <dd className={`text-lg leading-tight font-bold tabular-nums ${tone}`}>{value.toLocaleString('en-US')}</dd>
    <dt className="text-xs text-quiet">{label}</dt>
  </div>
);

const DayLegend = () => (
  <ul className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-quiet">
    <li className="flex items-center gap-1.5">
      <svg width="36" height="16" aria-hidden="true">
        <circle cx="6" cy="8" r="3.7" fill="#0b2f5b" opacity="0.8" /><circle cx="23" cy="8" r="7.4" fill="#0b2f5b" opacity="0.8" />
      </svg>
      stations with 1 and 10 bikes
    </li>
    <li className="flex items-center gap-1.5">
      <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4" fill="#fff" stroke="#d4213d" strokeWidth="2" /></svg>
      station without bikes
    </li>
    <li className="flex items-center gap-1.5">
      <svg width="18" height="18" aria-hidden="true">
        <circle cx="9" cy="9" r="5" fill="none" stroke="#d4213d" strokeWidth="1.5" opacity="0.8" />
        <circle cx="9" cy="9" r="8" fill="none" stroke="#d4213d" strokeWidth="1.2" opacity="0.35" />
      </svg>
      someone finds no bike
    </li>
    <li className="flex items-center gap-1.5"><span className="inline-block w-1.5 h-1.5 bg-[#257de0]" />bike on the road</li>
    <li className="flex items-center gap-1.5">
      <span className="inline-flex items-center justify-center w-4 h-4 rounded-sm bg-truck text-ink text-[10px] font-bold">9</span>
      truck with its load
    </li>
  </ul>
);

const AverageLegend = () => (
  <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-quiet">
    <span>The larger the circle, the more people come.</span>
    <span className="flex items-center gap-1.5">
      People who find no bike: 0%
      <span className="inline-flex">{LOST_RAMP.map(color => <span key={color} className="w-4 h-3" style={{ background: color }} />)}</span>
      {MOST_LOST * 100}% or more
    </span>
  </div>
);

// The first scenario next to the best other one
const chooseMaps = (answers) => {
  const others = answers.map((_, index) => index).slice(1)
    .sort((one, other) => answers[other].table.served_share[0] - answers[one].table.served_share[0]);
  return [0, ...others.slice(0, 1)];
};

// One or two maps of finished scenarios, always at the same place and minute. A new run needs a new component (key)
const Replay = ({ run, info }) => {
  const { answers } = run;
  const [shown, setShown] = useState(() => chooseMaps(answers)); // indexes of the scenarios on the maps
  const [day, setDay] = useState(0);
  const [mode, setMode] = useState('day');
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(30);
  const [minute, setMinute] = useState(START);
  const [replays, setReplays] = useState({});
  const [error, setError] = useState(null);
  const minuteRef = useRef(START);
  const maps = useRef([]);
  const group = useMemo(createMapGroup, []);

  const keyOf = useCallback((index) => `${index}/${day}`, [day]);
  useEffect(() => {
    let isCurrent = true;
    shown.filter(index => !replays[keyOf(index)]).forEach(async (index) => {
      try {
        const replay = prepareReplay(await getJson(`simulator/runs/${run.id}/replay?scenario=${index}&day=${day}`));
        if (isCurrent) setReplays(all => ({ ...all, [keyOf(index)]: replay }));
      } catch (problem) {
        if (isCurrent) setError(problem.message);
      }
    });
    return () => { isCurrent = false; };
    // The replays themselves are left out: they change when one of them comes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.id, shown, day, keyOf]);

  const days = answers[0].scenario.days;
  const current = shown.map(index => replays[keyOf(index)]);
  const isReady = current.length > 0 && current.every(Boolean);

  const moveTo = useCallback((moment) => {
    minuteRef.current = moment;
    setMinute(moment);
    maps.current.forEach(map => map?.draw(moment));
  }, []);

  useEffect(() => {
    if (!isPlaying || !isReady) return undefined;
    let frame;
    let last = performance.now();
    let written = last;
    const step = (now) => {
      const moment = Math.min(DAY, minuteRef.current + ((now - last) / 1000) * speed);
      last = now;
      if (moment === DAY && day + 1 < days) {
        moveTo(0);
        setDay(day + 1);
        return;
      }
      minuteRef.current = moment;
      maps.current.forEach(map => map?.draw(moment));
      if (now - written > 90 || moment === DAY) { // numbers need not change with every frame
        written = now;
        setMinute(moment);
      }
      if (moment === DAY) setIsPlaying(false);
      else frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [isPlaying, isReady, speed, day, days, moveTo]);

  const views = shown.map((index, place) => {
    const { scenario, stations: results } = answers[index];
    const stations = [...info.stations, ...scenario.added];
    const closed = scenario.closed.map(name => info.stations.findIndex(station => station.name === name || station.id === name));
    return { index, place, scenario, results, stations, closed, replay: current[place] };
  });
  const most = Math.max(...views.flatMap(view => view.results.requests_a_day), 1);
  const showAll = (list) => setShown(list.filter(index => index !== null));

  return (
    <section aria-label="Maps" className="bg-white border-y border-line">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
        <div className="inline-flex rounded border border-plate overflow-hidden text-sm font-semibold" role="group" aria-label="What the maps show">
          {[['day', 'Replay of a day'], ['average', 'All days together']].map(([id, name]) => (
            <button
              key={id} type="button" aria-pressed={mode === id} onClick={() => setMode(id)}
              className={`px-3 pt-1.5 pb-1 ${mode === id ? 'bg-plate text-white' : 'text-plate hover:bg-plate-soft'}`}
            >
              {name}
            </button>
          ))}
        </div>
        {mode === 'day' ? <DayLegend /> : <AverageLegend />}
      </div>
      {error && <p role="alert" className="mx-4 mb-3 text-sm text-lost font-semibold">{error}</p>}

      <div className={`grid gap-px bg-line ${views.length > 1 ? 'md:grid-cols-2' : ''}`}>
        {views.map(view => (
          <SceneMap
            key={view.place} ref={(map) => { maps.current[view.place] = map; }} view={view} mode={mode} most={most} group={group}
            minute={minute} answers={answers} other={shown[1 - view.place] ?? null} isSecond={view.place === 1}
            onChoose={(index) => showAll(view.place ? [shown[0], index] : [index, ...shown.slice(1)])}
          />
        ))}
      </div>
      {shown.length === 1 && answers.length > 1 && (
        <button
          type="button" className="m-4 text-sm font-semibold text-plate underline underline-offset-4 hover:no-underline"
          onClick={() => showAll([shown[0], answers.findIndex((_, index) => index !== shown[0])])}
        >
          Show another scenario next to it
        </button>
      )}

      {mode === 'day' && (
        <div className="px-4 pt-4 pb-5">
          <div className="flex flex-wrap items-center gap-x-5 gap-y-3 mb-3">
            <button
              type="button" onClick={() => {
                if (minuteRef.current >= DAY) moveTo(0);
                setIsPlaying(!isPlaying);
              }}
              className="inline-flex items-center gap-2 bg-plate text-white font-bold rounded px-4 pt-2 pb-1.5 hover:bg-[#143f75]"
            >
              {isPlaying ? <Pause className="w-4 h-4 -mt-0.5" /> : <Play className="w-4 h-4 -mt-0.5" />}
              {isPlaying ? 'Pause' : 'Play the day'}
            </button>
            <p className="text-2xl font-extrabold tabular-nums leading-none pt-1 w-[5.2rem]">{clockText(minute)}</p>
            <label className="flex items-center gap-2 text-sm">
              <span className="text-quiet">Day</span>
              <select
                value={day} onChange={(event) => setDay(Number(event.target.value))}
                className="border border-line rounded px-2 pt-1.5 pb-1 bg-white font-semibold"
              >
                {Array.from({ length: days }, (_, index) => (
                  <option key={index} value={index}>{dateText(dayAfter(answers[0].scenario.start, index))}</option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2 text-sm">
              <span className="text-quiet">One second shows</span>
              <select
                value={speed} onChange={(event) => setSpeed(Number(event.target.value))}
                className="border border-line rounded px-2 pt-1.5 pb-1 bg-white font-semibold"
              >
                {SPEEDS.map(value => <option key={value} value={value}>{value} minutes</option>)}
              </select>
            </label>
          </div>
          <DayRuler replays={current} minute={minute} onMove={moveTo} />
          <p className="text-xs text-quiet mt-2">
            Every bar is a quarter of an hour: all people who come (grey) and those who find no bike (red)
            {current.length > 1 ? `, for ${LETTERS[shown[0]]} above the hours and for ${LETTERS[shown[1]]} below them.` : '.'}
            {' '}Drag along the ruler to move in time.
          </p>
        </div>
      )}
    </section>
  );
};

export const dayAfter = (date, days) => {
  const moment = new Date(`${date}T12:00:00Z`);
  moment.setUTCDate(moment.getUTCDate() + days);
  return moment.toISOString().slice(0, 10);
};

// One map with the name of its scenario and the numbers for the shown moment
const SceneMap = React.forwardRef(({ view, mode, most, group, minute, answers, other, isSecond, onChoose }, ref) => {
  const { index, scenario, results, stations, replay } = view;
  const closedKey = view.closed.join();
  const paint = useCallback((context, screen, moment) => {
    const closed = closedKey ? closedKey.split(',').map(Number) : [];
    if (mode === 'average') drawAverage(context, screen, { stations: results, most, closed });
    else if (replay) drawDay(context, screen, { replay, minute: moment, closed });
  }, [mode, results, most, closedKey, replay]);
  const describe = (station, moment) => mode === 'average' || !replay ? [
    `${Math.round(results.requests_a_day[station])} people a day`,
    `${Math.round(lostShareOf(results, station) * 100)}% find no bike`,
    `without bikes ${Math.round(results.empty_share[station] * 100)}% of the time`
  ] : [`${Math.round(bikesAt(replay, station, moment))} bikes`, `${stations[station].racks} racks`];
  const stats = replay && statsAt(replay, minute);
  // The same list for every step of the clock, so that the map is not prepared again
  const places = useRef(stations);
  if (places.current.length !== stations.length || places.current.some((place, number) => place.lat !== stations[number].lat
      || place.lon !== stations[number].lon)) places.current = stations;

  return (
    <div className="bg-white min-w-0">
      <div className="px-4 py-3 flex flex-wrap items-center gap-x-6 gap-y-2 min-h-[4.5rem]">
        <label className="flex items-center gap-2 min-w-0 flex-1 basis-56">
          <Letter index={index} />
          <select
            aria-label={isSecond ? 'Scenario on the second map' : 'Scenario on the first map'} value={index}
            onChange={(event) => onChoose(event.target.value === '' ? null : Number(event.target.value))}
            className="min-w-0 flex-1 font-bold bg-white border-b border-line pt-1.5 pb-1 truncate"
          >
            {answers.map((answer, number) => number !== other && (
              <option key={number} value={number}>{answer.scenario.name}</option>
            ))}
            {isSecond && <option value="">Only one map</option>}
          </select>
        </label>
        {mode === 'day' ? stats && (
          <dl className="flex gap-5">
            <Figure label="got a bike today" value={stats.served} />
            <Figure label="found no bike" value={stats.lost} tone="text-lost" />
            <Figure label="empty stations" value={stats.empty} />
          </dl>
        ) : (
          <dl className="flex gap-5">
            <Figure label="get a bike a day" value={Math.round(answers[index].table.served_a_day[0])} />
            <Figure label="find no bike a day" value={Math.round(answers[index].table.lost[0] / scenario.days)} tone="text-lost" />
          </dl>
        )}
      </div>
      <div className="h-[380px] lg:h-[clamp(320px,calc(100vh-490px),620px)] relative bg-[#eef1f4]">
        <ReplayMap
          ref={ref} stations={places.current} depot={replay?.depot} group={group} minute={minute} paint={paint} describe={describe}
          label={`Map: ${scenario.name}`}
        />
        {mode === 'day' && !replay && (
          <p className="absolute inset-x-0 top-1/2 text-center text-sm text-quiet z-[2]">Loading the day…</p>
        )}
      </div>
    </div>
  );
});

export default Replay;
