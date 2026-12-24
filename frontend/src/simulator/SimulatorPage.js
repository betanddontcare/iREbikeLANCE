import React, { useRef, useState } from 'react';
import { Copy, Plus, Square, Trash2, Upload } from 'lucide-react';
import NumberInput from '../components/NumberInput';
import { Letter } from './Replay';
import ReplayMap from './ReplayMap';
import Results from './Results';
import ScenarioEditor from './ScenarioEditor';
import { drawSystem } from './drawing';
import useScrollTo from './useScrollTo';
import { COLORS, LETTERS, fromBackend, nameOf, newId, newScenario, toBackend } from './scenarios';

const INPUT = 'w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-plate';

export const Progress = ({ progress, onStop }) => (
  <div role="status" className="space-y-2">
    <div className="h-2 bg-plate-soft rounded-sm overflow-hidden">
      <div
        className="h-full bg-plate transition-[width] duration-300"
        style={{ width: `${progress.total ? Math.max(3, (progress.done / progress.total) * 100) : 3}%` }}
      />
    </div>
    <div className="flex items-center justify-between text-sm">
      <span>{progress.done > 0 ? `${progress.done} of ${progress.total} simulations are ready` : 'Preparing the demand model…'}</span>
      <button type="button" onClick={onStop} className="inline-flex items-center gap-1.5 font-semibold text-plate hover:underline">
        <Square className="w-3.5 h-3.5" />Stop
      </button>
    </div>
  </div>
);

export const PeriodFields = ({ common, info, onChange }) => {
  const set = (name) => (value) => onChange({ ...common, [name]: value });
  return (
    <div className="grid grid-cols-3 gap-x-3 gap-y-3 text-sm">
      <label className="col-span-2"><span className="block mb-1">First day</span>
        <input
          type="date" value={common.start} min={info.first_day} max={info.last_day} className={INPUT}
          onChange={(event) => event.target.value && set('start')(event.target.value)}
        />
      </label>
      <label><span className="block mb-1">Days</span>
        <NumberInput integer min="1" max="200" value={common.days} onChange={set('days')} className={INPUT} />
      </label>
      <label className="col-span-2"><span className="block mb-1">People</span>
        <select value={common.demand} onChange={(event) => set('demand')(event.target.value)} className={INPUT}>
          <option value="generated">Random days</option>
          <option value="recorded">Recorded trips</option>
        </select>
      </label>
      <label title="Simulations of each scenario. More of them give smaller margins of error">
        <span className="block mb-1">Repeats</span>
        <NumberInput
          integer min="1" max="30" value={common.repeats} onChange={set('repeats')} disabled={common.demand === 'recorded'}
          className={`${INPUT} disabled:bg-paper disabled:text-quiet`}
        />
      </label>
      <p className="col-span-3 text-xs text-quiet -mt-1">
        {common.demand === 'recorded' ? 'Exactly the trips that took place, without the people who found no bike.'
          : info.known_bikes ? 'Drawn from a model of the city, also with the people who found no bike.'
            : 'Drawn from a model of recorded trips. These data do not show how many people found no bike.'}
      </p>
    </div>
  );
};

const ScenarioRow = ({ scenario, index, strategies, defaults, isOpen, onOpen, onCopy, onRemove, children }) => (
  <li className={`border-b border-line ${isOpen ? 'bg-white' : ''}`}>
    <div className="flex items-center gap-1 pr-2">
      <button
        type="button" onClick={onOpen} aria-expanded={isOpen}
        className="flex items-center gap-2.5 flex-1 min-w-0 text-left pl-4 py-3 focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-plate"
      >
        <Letter index={index} />
        <span className={`pt-0.5 leading-snug ${isOpen ? 'font-bold' : 'font-semibold'}`}>{nameOf(scenario, strategies, defaults)}</span>
      </button>
      <button type="button" aria-label={`Copy scenario ${LETTERS[index] ?? index + 1}`} title="Copy" onClick={onCopy} className="p-2 text-quiet hover:text-plate">
        <Copy className="w-4 h-4" />
      </button>
      {onRemove && (
        <button type="button" aria-label={`Remove scenario ${LETTERS[index] ?? index + 1}`} title="Remove" onClick={onRemove} className="p-2 text-quiet hover:text-lost">
          <Trash2 className="w-4 h-4" />
        </button>
      )}
    </div>
    {isOpen && <div className="px-4 pb-2">{children}</div>}
  </li>
);

// The system before the first simulation, and the place for new stations
const SystemMap = ({ info, scenario, isPlacing, onPlace }) => {
  const stations = [...info.stations, ...scenario.added];
  const closed = scenario.closed.map(name => info.stations.findIndex(station => station.name === name || station.id === name));
  const paint = (context, view) => drawSystem(context, view, { racks: stations.map(station => station.racks), closed });
  return (
    <div className="h-[520px] lg:h-[calc(100vh-9.5rem)] min-h-[420px] relative bg-[#eef1f4]">
      <ReplayMap
        stations={stations} paint={paint} isPlacing={isPlacing} onPlace={onPlace} label={`Map of ${info.name}`}
        describe={(station) => [`${stations[station].racks} racks`, ...(closed.includes(station) ? ['closed'] : [])]}
      />
    </div>
  );
};

const SimulatorPage = ({ info, strategies, common, onCommon, scenarios, onScenarios, simulation }) => {
  const [openId, setOpenId] = useState(scenarios[scenarios.length - 1].id);
  const [isPlacing, setIsPlacing] = useState(false);
  const [fileError, setFileError] = useState(null);
  const [simulated, setSimulated] = useState(null); // settings of the shown results
  const fileRef = useRef(null);
  const { run, progress, error, start, stop } = simulation;
  const open = scenarios.find(scenario => scenario.id === openId) ?? scenarios[scenarios.length - 1];
  const resultsRef = useScrollTo(run);

  const change = (changed) => onScenarios(scenarios.map(scenario => scenario.id === changed.id ? changed : scenario));
  const add = (scenario) => {
    onScenarios([...scenarios, scenario]);
    setOpenId(scenario.id);
  };
  const place = ({ lat, lon }) => {
    const digits = (value) => Math.round(value * 1e5) / 1e5;
    const number = open.added.length + 1;
    change({ ...open, added: [...open.added, { name: `New station ${number}`, lat: digits(lat), lon: digits(lon), racks: 15, bikes: 5, demand: 1 }] });
    setIsPlacing(false);
  };
  const read = async (event) => {
    const [file] = event.target.files;
    event.target.value = '';
    if (!file) return;
    setFileError(null);
    try {
      const data = JSON.parse(await file.text());
      const read_ = (Array.isArray(data) ? data : [data]).slice(0, LETTERS.length).map(item => fromBackend(item, info.scenario));
      if (!read_.length) throw new Error('This file has no scenario');
      onScenarios(read_);
      setOpenId(read_[read_.length - 1].id);
      onCommon({ ...common, start: read_[0].start, days: read_[0].days, demand: read_[0].demand });
    } catch (problem) {
      setFileError(problem instanceof SyntaxError ? 'This file is not a JSON file with scenarios' : problem.message);
    }
  };
  const request = { scenarios: scenarios.map(scenario => toBackend(scenario, common, strategies, info.scenario)), repeats: common.repeats };
  const simulate = () => {
    setIsPlacing(false);
    setSimulated(JSON.stringify(request));
    start(request);
  };

  return (
    <div className="lg:grid lg:grid-cols-[360px_minmax(0,1fr)] lg:items-start">
      <aside className="bg-paper lg:border-r border-line lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto" aria-label="Scenarios">
        <div className="p-4 border-b border-line"><PeriodFields common={common} info={info} onChange={onCommon} /></div>
        <ul>
          {scenarios.map((scenario, index) => (
            <ScenarioRow
              key={scenario.id} scenario={scenario} index={index} strategies={strategies} defaults={info.scenario} isOpen={scenario === open}
              onOpen={() => { setOpenId(scenario.id); setIsPlacing(false); }}
              onCopy={() => add({ ...scenario, name: '', id: newId() })}
              onRemove={scenarios.length > 1 && (() => onScenarios(scenarios.filter(other => other !== scenario)))}
            >
              <ScenarioEditor
                scenario={scenario} info={info} common={common} strategies={strategies} onChange={change}
                isPlacing={isPlacing} onPlacing={() => setIsPlacing(!isPlacing)}
              />
            </ScenarioRow>
          ))}
        </ul>
        <div className="p-4 flex flex-wrap items-center gap-x-5 gap-y-2 text-sm font-semibold text-plate">
          {scenarios.length < LETTERS.length && (
            <button type="button" onClick={() => add(newScenario(info.scenario))} className="inline-flex items-center gap-1.5 hover:underline underline-offset-4">
              <Plus className="w-4 h-4" />Add a scenario
            </button>
          )}
          <button type="button" onClick={() => fileRef.current.click()} className="inline-flex items-center gap-1.5 hover:underline underline-offset-4">
            <Upload className="w-4 h-4" />Open a file
          </button>
          <input ref={fileRef} type="file" accept=".json,application/json" onChange={read} className="hidden" aria-label="File with scenarios" />
        </div>
        {fileError && <p role="alert" className="px-4 pb-3 text-sm text-lost font-semibold">{fileError}</p>}
        {scenarios.length > COLORS.length && <p className="px-4 pb-3 text-xs text-quiet">Charts show the first {COLORS.length} scenarios; tables show all.</p>}
        <div className="sticky bottom-0 bg-paper border-t border-line p-4 space-y-2">
          {progress ? <Progress progress={progress} onStop={stop} /> : (
            <button type="button" onClick={simulate} className="w-full bg-plate text-white font-bold text-lg rounded pt-3 pb-2 hover:bg-[#143f75]">
              Simulate
            </button>
          )}
          {error && <p role="alert" className="text-sm text-lost font-semibold">{error}</p>}
        </div>
      </aside>

      <div ref={resultsRef} className="min-w-0 bg-white">
        {run && !isPlacing ? (
          <div className="py-6">
            {!progress && simulated && simulated !== JSON.stringify(request) && (
              <p className="mx-4 mb-4 px-3 pt-2 pb-1.5 bg-plate-soft text-sm font-semibold">
                The scenarios have changed since these results. Simulate again to see the effect.
              </p>
            )}
            <Results run={run} info={info} />
          </div>
        ) : (
          <>
            <div className="px-4 py-4">
              <h2 className="text-2xl leading-tight font-extrabold max-w-[46ch]">
                {isPlacing ? 'Click the place of the new station' : 'What would change with other trucks, stations or weather?'}
              </h2>
              {!isPlacing && (
                <p className="mt-1 max-w-[70ch] text-quiet">
                  Every scenario meets the same people, minute by minute. Describe the scenarios on the left and simulate them;
                  the first one is the point of reference for the others.
                </p>
              )}
            </div>
            <SystemMap info={info} scenario={open} isPlacing={isPlacing} onPlace={place} />
          </>
        )}
      </div>
    </div>
  );
};

export default SimulatorPage;
