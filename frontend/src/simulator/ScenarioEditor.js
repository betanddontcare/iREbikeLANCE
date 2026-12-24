import React, { useState } from 'react';
import { ChevronRight, MapPin, X } from 'lucide-react';
import NumberInput from '../components/NumberInput';
import { nameOf, strategyOptions, strategyValue, usesTrucks, withStrategy } from './scenarios';
import { dayAfter } from './Replay';

const INPUT = 'w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white text-sm focus:outline-none focus-visible:ring-2 '
  + 'focus-visible:ring-plate disabled:bg-paper disabled:text-quiet';

export const Field = ({ label, unit, hint, children, wide = false }) => (
  <label className={`block text-sm min-w-0 ${wide ? 'col-span-2' : ''}`}>
    <span className="block mb-1">{label}{unit && <span className="text-quiet"> [{unit}]</span>}</span>
    {children}
    {hint && <span className="block text-xs text-quiet mt-1">{hint}</span>}
  </label>
);

export const NumberField = ({ label, unit, hint, wide, ...input }) => (
  <Field {...{ label, unit, hint, wide }}><NumberInput {...input} className={INPUT} /></Field>
);

export const SelectField = ({ label, hint, wide, children, ...select }) => (
  <Field {...{ label, hint, wide }}><select {...select} className={INPUT}>{children}</select></Field>
);

const Part = ({ title, summary, children, isOpen = false }) => (
  <details open={isOpen} className="border-t border-line group">
    <summary className="py-2.5 cursor-pointer list-none [&::-webkit-details-marker]:hidden flex items-center gap-1.5 text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-plate rounded">
      <ChevronRight aria-hidden="true" className="w-4 h-4 -ml-1 -mt-0.5 shrink-0 text-quiet transition-transform group-open:rotate-90" />
      <span className="font-bold shrink-0">{title}</span>
      <span className="ml-auto text-quiet text-right truncate group-open:hidden">{summary}</span>
    </summary>
    <div className="pb-4 grid grid-cols-2 gap-x-3 gap-y-3">{children}</div>
  </details>
);

export const StrategyField = ({ scenario, info, strategies, onChange }) => {
  const options = strategyOptions(strategies).filter(option => info.has_relocations || option.value !== 'operator');
  const chosen = options.find(option => option.value === strategyValue(scenario));
  return (
    <SelectField
      wide label="Who moves bikes" hint={chosen?.text} value={strategyValue(scenario)}
      onChange={(event) => onChange(withStrategy(scenario, event.target.value))}
    >
      {!chosen && <option value={strategyValue(scenario)}>{scenario.agent ?? scenario.strategy} (missing)</option>}
      {[...new Set(options.map(option => option.group))].map(group => (
        <optgroup key={group} label={group}>
          {options.filter(option => option.group === group).map(option => (
            <option key={option.value} value={option.value} disabled={option.disabled}>{option.label}</option>
          ))}
        </optgroup>
      ))}
    </SelectField>
  );
};

export const FleetPart = ({ fleet, currency, onChange, isOpen }) => {
  const set = (name) => (value) => onChange({ ...fleet, [name]: value });
  const [first, last] = fleet.shift;
  return (
    <Part title="Trucks" isOpen={isOpen} summary={`${fleet.trucks} for ${fleet.capacity} bikes, ${first}–${last}`}>
      <NumberField label="Trucks" integer min="0" max="100" value={fleet.trucks} onChange={set('trucks')} />
      <NumberField label="Capacity" unit="bikes" integer min="1" max="100" value={fleet.capacity} onChange={set('capacity')} />
      <NumberField
        label="Work from" unit="hour" integer min="0" max="24" value={first} onChange={(hour) => set('shift')([hour, last])}
      />
      <NumberField label="Work to" unit="hour" integer min="0" max="24" value={last} onChange={(hour) => set('shift')([first, hour])} />
      <NumberField label="Speed" unit="km/h" min="1" step="1" value={fleet.speed_kmh} onChange={set('speed_kmh')} />
      <NumberField label="Time per stop" unit="min" min="0" step="0.5" value={fleet.stop_minutes} onChange={set('stop_minutes')} />
      <NumberField label="Time per bike" unit="min" min="0" step="0.25" value={fleet.bike_minutes} onChange={set('bike_minutes')} />
      <NumberField label="Truck with driver" unit={`${currency}/h`} min="0" value={fleet.hour_cost} onChange={set('hour_cost')} />
      <NumberField label="Driving" unit={`${currency}/km`} min="0" step="0.1" value={fleet.km_cost} onChange={set('km_cost')} />
    </Part>
  );
};

// Chosen stations with a field to add another one
const StationList = ({ id, stations, chosen, onChange, label }) => {
  const [text, setText] = useState('');
  const add = (name) => {
    setText(name);
    if (stations.some(station => station.name === name) && !chosen.includes(name)) {
      onChange([...chosen, name]);
      setText('');
    }
  };
  return (
    <div className="col-span-2">
      <Field label={label}>
        <input
          list={id} value={text} onChange={(event) => add(event.target.value)} placeholder="Type a name" className={INPUT}
        />
      </Field>
      <datalist id={id}>{stations.map(station => <option key={station.id} value={station.name} />)}</datalist>
      {chosen.map(name => (
        <Chosen key={name} name={name} onRemove={() => onChange(chosen.filter(other => other !== name))} />
      ))}
    </div>
  );
};

const Chosen = ({ name, onRemove }) => (
  <p className="flex items-center justify-between gap-2 text-sm font-semibold mt-1.5">
    <span className="truncate">{name}</span>
    <button type="button" aria-label={`Remove ${name}`} onClick={onRemove} className="p-1 text-quiet hover:text-lost">
      <X className="w-4 h-4" />
    </button>
  </p>
);

const replaceAt = (list, index, change) => list.map((item, number) => number === index ? { ...item, ...change } : item);

const NewStations = ({ added, onChange, isPlacing, onPlacing }) => (
  <div className="col-span-2">
    <p className="text-sm mb-1">New stations</p>
    <button
      type="button" onClick={onPlacing} aria-pressed={isPlacing}
      className={`w-full inline-flex items-center justify-center gap-2 text-sm font-semibold rounded border px-3 pt-2 pb-1.5 ${
        isPlacing ? 'bg-plate text-white border-plate' : 'text-plate border-plate hover:bg-plate-soft'}`}
    >
      <MapPin className="w-4 h-4 -mt-0.5" />{isPlacing ? 'Click the place on the map' : 'Add a station on the map'}
    </button>
    {added.map((station, index) => (
      <div key={index} className="mt-3 pt-1 border-t border-line grid grid-cols-3 gap-2">
        <div className="col-span-3">
          <Chosen name={station.name} onRemove={() => onChange(added.filter((_, number) => number !== index))} />
        </div>
        <NumberField
          label="Racks" integer min="0" value={station.racks} onChange={(racks) => onChange(replaceAt(added, index, { racks }))}
        />
        <NumberField
          label="Bikes" integer min="0" value={station.bikes} onChange={(bikes) => onChange(replaceAt(added, index, { bikes }))}
        />
        <NumberField
          label="Demand" unit="%" min="0" step="10" value={Math.round(station.demand * 100)}
          onChange={(share) => onChange(replaceAt(added, index, { demand: share / 100 }))}
        />
      </div>
    ))}
    {added.length > 0 && (
      <p className="text-xs text-quiet mt-2">The demand follows from the neighbours; 100% means as many people as at stations nearby.</p>
    )}
  </div>
);

const Events = ({ events, stations, common, onChange }) => {
  const [text, setText] = useState('');
  const add = (name) => {
    setText(name);
    if (!stations.some(station => station.name === name)) return;
    const day = dayAfter(common.start, Math.min(5, common.days - 1));
    onChange([...events, { station: name, start: `${day} 18:00`, end: `${day} 21:00`, visitors: 500 }]);
    setText('');
  };
  const forInput = (moment) => moment.replace(' ', 'T');
  return (
    <div className="col-span-2">
      <Field label="Event at a station" hint="People come by bike in the two hours before it and leave after it.">
        <input list="stations-of-events" value={text} onChange={(event) => add(event.target.value)} placeholder="Type a name" className={INPUT} />
      </Field>
      <datalist id="stations-of-events">{stations.map(station => <option key={station.id} value={station.name} />)}</datalist>
      {events.map((event, index) => (
        <div key={index} className="mt-3 pt-1 border-t border-line grid grid-cols-1 gap-2">
          <Chosen name={event.station} onRemove={() => onChange(events.filter((_, number) => number !== index))} />
          <NumberField
            label="Visitors on bikes" integer min="0" value={event.visitors}
            onChange={(visitors) => onChange(replaceAt(events, index, { visitors }))}
          />
          {[['start', 'Starts'], ['end', 'Ends']].map(([name, label]) => (
            <Field key={name} label={label}>
              <input
                type="datetime-local" value={forInput(event[name])} className={INPUT}
                onChange={(change) => change.target.value && onChange(replaceAt(events, index, { [name]: change.target.value.replace('T', ' ') }))}
              />
            </Field>
          ))}
        </div>
      ))}
    </div>
  );
};

const ScenarioEditor = ({ scenario, info, common, strategies, onChange, isPlacing, onPlacing }) => {
  const set = (name) => (value) => onChange({ ...scenario, [name]: value });
  const setWeather = (change) => {
    const weather = { like: null, temperature: 0, rain: 0, ...scenario.weather, ...change };
    set('weather')(weather.like || weather.temperature || weather.rain ? weather : null);
  };
  const setGoal = (name) => (value) => set('goals')({ ...scenario.goals, [name]: value });
  const isRecorded = common.demand === 'recorded';
  const { goals, weather } = scenario;
  const percent = (scale) => Math.round(scale * 1000) / 10;

  const systemChanges = [
    scenario.bikes_scale !== 1 && `bikes ${percent(scenario.bikes_scale)}%`, scenario.rack_limit !== info.scenario.rack_limit && (scenario.rack_limit === null ? 'also next to racks' : 'racks only'),
    scenario.closed.length > 0 && `${scenario.closed.length} closed`, scenario.added.length > 0 && `${scenario.added.length} new`
  ].filter(Boolean).join(', ');
  const demandChanges = [
    scenario.demand_scale !== 1 && `${percent(scenario.demand_scale)}%`, weather && 'other weather',
    scenario.events.length > 0 && `${scenario.events.length} event${scenario.events.length > 1 ? 's' : ''}`
  ].filter(Boolean).join(', ');

  return (
    <div className="pt-1">
      <div className="grid grid-cols-2 gap-x-3 gap-y-3 pb-4">
        <Field wide label="Name">
          <input
            value={scenario.name} maxLength={80} placeholder={nameOf({ ...scenario, name: '' }, strategies, info.scenario)}
            onChange={(event) => set('name')(event.target.value)} className={INPUT}
          />
        </Field>
        <StrategyField scenario={scenario} info={info} strategies={strategies} onChange={onChange} />
      </div>
      {usesTrucks(scenario) && <FleetPart fleet={scenario.fleet} currency={info.currency} onChange={set('fleet')} isOpen />}

      <Part title="People and weather" summary={isRecorded ? 'as recorded' : demandChanges || 'as recorded'}>
        {isRecorded ? (
          <p className="col-span-2 text-sm text-quiet">
            Recorded trips cannot change. Choose random days above to change the demand and the weather.
          </p>
        ) : (
          <>
            <NumberField
              wide label="People who want a bike" unit="% of the usual number" min="0" max="1000" step="5" value={percent(scenario.demand_scale)}
              onChange={(value) => set('demand_scale')(value / 100)}
            />
            {info.has_weather && (
              <>
                <NumberField
                  label="Warmer by" unit="°C" step="1" value={weather?.temperature ?? 0}
                  onChange={(temperature) => setWeather({ temperature })}
                />
                <NumberField
                  label="More rain" unit="mm/h" min="0" step="0.5" value={weather?.rain ?? 0} onChange={(rain) => setWeather({ rain })}
                />
                <Field wide label="Weather like on" hint="Every simulated day gets the weather of this day.">
                  <input
                    type="date" min={info.first_day} max={info.last_day} value={weather?.like ?? ''} className={INPUT}
                    onChange={(event) => setWeather({ like: event.target.value || null })}
                  />
                </Field>
              </>
            )}
            <Events events={scenario.events} stations={info.stations} common={common} onChange={set('events')} />
          </>
        )}
      </Part>

      <Part title="Bikes and stations" summary={systemChanges || 'as recorded'}>
        <NumberField
          wide label="Bikes in the system" unit="% of the real number" min="10" max="1000" step="5" value={percent(scenario.bikes_scale)}
          onChange={(value) => set('bikes_scale')(value / 100)}
        />
        <label className="col-span-2 flex items-start gap-2 text-sm">
          <input
            type="checkbox" checked={scenario.rack_limit === null} className="mt-1 accent-[#0b2f5b]"
            onChange={(event) => set('rack_limit')(event.target.checked ? null : 1)}
          />
          <span>Bikes may also stand next to full racks{info.scenario.rack_limit === null && ', as in Warsaw'}</span>
        </label>
        <StationList
          id="stations-to-close" label="Close a station" stations={info.stations} chosen={scenario.closed} onChange={set('closed')}
        />
        {!isRecorded && (
          <NewStations added={scenario.added} onChange={set('added')} isPlacing={isPlacing} onPlacing={onPlacing} />
        )}
      </Part>

      {!['none', 'operator', 'random', 'rule', 'agent'].includes(scenario.strategy) && (
        <Part title="What counts" summary={goals.km_cost || goals.bike_cost || goals.crowding_cost || goals.weather_factors ? 'changed' : 'trips only'}>
          <p className="col-span-2 text-sm text-quiet">
            Trucks go only where a tour brings more than it costs. Use one unit for all numbers, for example {info.currency}.
          </p>
          <NumberField label="Trip saved" min="0" step="0.5" value={goals.trip_value} onChange={setGoal('trip_value')} />
          <NumberField label="Kilometre" min="0" step="0.1" value={goals.km_cost} onChange={setGoal('km_cost')} />
          <NumberField label="Bike moved" min="0" step="0.1" value={goals.bike_cost} onChange={setGoal('bike_cost')} />
          <NumberField
            label="Bike above racks" unit="an hour" min="0" step="0.01" value={goals.crowding_cost} onChange={setGoal('crowding_cost')}
          />
          <label className="col-span-2 flex items-start gap-2 text-sm">
            <input
              type="checkbox" checked={goals.weather_factors} className="mt-1 accent-[#0b2f5b]"
              onChange={(event) => setGoal('weather_factors')(event.target.checked)}
            />
            <span>In bad weather a trip counts less and a kilometre more (factors α and β)</span>
          </label>
        </Part>
      )}
    </div>
  );
};

export default ScenarioEditor;
