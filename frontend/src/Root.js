import React, { useCallback, useEffect, useState } from 'react';
import '@fontsource/overpass/400.css';
import '@fontsource/overpass/600.css';
import '@fontsource/overpass/700.css';
import '@fontsource/overpass/800.css';
import ArticleMode from './App';
import { getJson } from './api';
import ErrorBoundary from './components/ErrorBoundary';
import AgentsPage, { isTraining } from './simulator/AgentsPage';
import SimulatorPage from './simulator/SimulatorPage';
import SweepPage from './simulator/SweepPage';
import { LETTERS, defaultScenarios, newId, newScenario, withStrategy } from './simulator/scenarios';
import useRun from './simulator/useRun';

const PAGES = [
  { id: 'simulator', name: 'Simulator' }, { id: 'sweep', name: 'What pays off' }, { id: 'agents', name: 'Agents' },
  { id: 'article', name: 'Article mode' }
];
const MEMORY = 'irebikelance-scenarios';

const pageFromAddress = () => {
  const id = window.location.hash.replace(/^#\/?/, '');
  return PAGES.some(page => page.id === id) ? id : PAGES[0].id;
};

// Scenarios stay after the page is opened again; a browser that does not allow it starts from the default ones
const remember = (data) => {
  try {
    window.localStorage.setItem(MEMORY, JSON.stringify(data));
  } catch { /* nothing is lost now */ }
};
const recall = (info) => {
  try {
    const saved = JSON.parse(window.localStorage.getItem(MEMORY));
    // Settings of another system or of an older version do not fit
    if (saved?.system !== info.name || !saved.scenarios.length) return null;
    const names = Object.keys(info.scenario);
    if (!saved.scenarios.every(scenario => names.every(name => name in scenario))) return null;
    return { common: saved.common, scenarios: saved.scenarios.map(scenario => ({ ...scenario, id: newId() })) };
  } catch {
    return null;
  }
};

const Simulator = ({ page, onPage, onSystem }) => {
  const [info, setInfo] = useState(null);
  const [strategies, setStrategies] = useState(null);
  const [problem, setProblem] = useState(null);
  const [common, setCommon] = useState(null);
  const [scenarios, setScenarios] = useState([]);
  const comparison = useRun();
  const sweep = useRun();

  const load = useCallback(async () => {
    setProblem(null);
    try {
      const system = await getJson('simulator/info');
      const saved = recall(system);
      setCommon(saved?.common ?? { start: system.scenario.start, days: system.scenario.days, demand: 'generated', repeats: 5 });
      setScenarios(saved?.scenarios ?? defaultScenarios(system.scenario));
      setInfo(system);
      onSystem(system.name);
    } catch (error) {
      setProblem(error.message);
    }
  }, [onSystem]);
  const refresh = useCallback(async () => setStrategies(await getJson('simulator/strategies')), []);

  useEffect(() => { load(); }, [load]);
  useEffect(() => { if (info) refresh().catch(() => {}); }, [info, page, refresh]);

  // The progress of a training
  const isLearning = Boolean(strategies?.agents.some(isTraining));
  useEffect(() => {
    if (!isLearning) return undefined;
    const timer = setInterval(() => refresh().catch(() => {}), 3000);
    return () => clearInterval(timer);
  }, [isLearning, refresh]);

  useEffect(() => {
    if (info) remember({ system: info.name, common, scenarios });
  }, [info, common, scenarios]);

  if (problem) {
    return (
      <div className="px-4 py-10 max-w-[70ch] mx-auto">
        <h1 className="text-2xl font-extrabold">The backend does not answer</h1>
        <p className="mt-2">Start it in the folder “backend” with <code className="bg-paper px-1.5 py-0.5 rounded">python app.py</code> and try again.</p>
        <p className="mt-2 text-sm text-quiet">{problem}</p>
        <button type="button" onClick={load} className="mt-4 bg-plate text-white font-bold rounded px-4 pt-2 pb-1.5 hover:bg-[#143f75]">Try again</button>
      </div>
    );
  }
  if (!info) return <p role="status" className="px-4 py-10 text-center text-quiet">Loading the city…</p>;

  const shared = { info, strategies, common, onCommon: setCommon, scenarios };
  if (page === 'sweep') return <SweepPage {...shared} simulation={sweep} />;
  if (page === 'agents') {
    return (
      <AgentsPage
        info={info} strategies={strategies} onRefresh={refresh}
        onUse={(agent) => {
          const scenario = withStrategy(newScenario(info.scenario), `agent:${agent.id}`);
          setScenarios(all => [...all.slice(0, LETTERS.length - 1), scenario]);
          onPage('simulator');
        }}
      />
    );
  }
  return <SimulatorPage {...shared} onScenarios={setScenarios} simulation={comparison} />;
};

// The heading is a Warsaw street sign: the district in a red strip and the street in white on navy
const Root = () => {
  const [page, setPage] = useState(pageFromAddress);
  const [system, setSystem] = useState('');

  useEffect(() => {
    const follow = () => setPage(pageFromAddress());
    window.addEventListener('hashchange', follow);
    return () => window.removeEventListener('hashchange', follow);
  }, []);
  const open = (id) => {
    window.location.hash = `/${id}`;
    setPage(id);
    window.scrollTo?.(0, 0);
  };

  return (
    <div className="font-sign text-ink min-h-screen bg-white">
      <header className="bg-plate text-white">
        <p className="bg-[#d4213d] px-4 pt-1 pb-0.5 text-sm font-semibold">{system || 'Simulator of bike-sharing systems'}</p>
        <div className="px-4 flex flex-wrap items-end justify-between gap-x-10">
          <p className="text-3xl font-extrabold tracking-tight pt-3.5 pb-1.5 leading-none">iREbikeLANCE</p>
          <nav aria-label="Pages">
            <ul className="flex flex-wrap gap-x-1">
              {PAGES.map(({ id, name }) => (
                <li key={id}>
                  <a
                    href={`#/${id}`} aria-current={page === id ? 'page' : undefined}
                    onClick={(event) => { event.preventDefault(); open(id); }}
                    className={`block px-3 pt-2.5 pb-1.5 font-semibold rounded-t focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-white ${
                      page === id ? 'bg-white text-plate' : 'text-white/85 hover:text-white hover:bg-white/10'}`}
                  >
                    {name}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>
      </header>
      {/* The article mode asks the backend on its own, so it is there only when opened */}
      {page === 'article' ? <ArticleMode /> : (
        <ErrorBoundary><Simulator page={page} onPage={open} onSystem={setSystem} /></ErrorBoundary>
      )}
    </div>
  );
};

export default Root;
