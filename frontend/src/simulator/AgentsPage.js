import React, { useState } from 'react';
import { Square, Trash2 } from 'lucide-react';
import { deleteJson, postJson } from '../api';
import Chart, { Legend } from './Chart';
import { Field, FleetPart, NumberField, SelectField } from './ScenarioEditor';

export const isTraining = (agent) => ['starting', 'training'].includes(agent.status);
const share = (value, margin) => `${(value * 100).toFixed(margin === undefined ? 0 : 1)}%`;
const thousands = (steps) => steps >= 1e6 ? `${steps / 1e6}M` : steps >= 1000 ? `${Math.round(steps / 1000)}k` : String(steps);

const STATUS = {
  starting: 'Preparing the data', training: 'Learning', done: 'Ready', cancelled: 'Stopped', error: 'Failed'
};

const APPROACHES = {
  tours: ['Best tours of the planner', 'The agent starts from a sensible plan and learns when to choose another tour.'],
  stations: ['Any stations', 'The agent sees simple facts about stations and learns everything from the beginning.']
};

const durationText = (seconds) => seconds < 90 ? `${seconds} s` : `${Math.round(seconds / 60)} min`;

const AgentCard = ({ agent, onStop, onRemove, onUse }) => {
  const { training, tests } = agent;
  const last = tests[tests.length - 1];
  const line = (name, color, title) => ({ name: title, color, points: tests.map(test => ({ x: test.steps, y: test[name] })) });
  const series = [line('agent', '#257de0', 'Agent'), line('planner', '#6a4ce2', 'Planner'), line('rule', '#7a8594', 'Simple rule')];
  return (
    <li className="py-6 border-b border-line">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <h3 className="text-xl font-extrabold">{agent.name}</h3>
        <p className={`text-sm font-semibold ${agent.status === 'error' ? 'text-lost' : 'text-quiet'}`}>
          {STATUS[agent.status]}{agent.status === 'training' && `: ${thousands(agent.steps)} of ${thousands(training.steps)} decisions`}
        </p>
      </div>
      <p className="text-sm text-quiet mt-1">
        {APPROACHES[training.approach][0]}, {training.algorithm}, {thousands(training.steps)} decisions of trucks,
        {' '}{training.fleet ? `a fleet of ${training.fleet.trucks}` : 'fleets of any size'}
        {agent.seconds ? `, ${durationText(agent.seconds)}` : ''}
      </p>
      {agent.error && <p role="alert" className="text-sm text-lost mt-2">{agent.error}</p>}
      {last && (
        <>
          <p className="mt-3 max-w-[70ch]">
            On {training.test_days} days from {training.test_start}, which it has not seen, the agent serves{' '}
            <strong>{(last.agent * 100).toFixed(1)}%</strong> of people; the planner {(last.planner * 100).toFixed(1)}% and the simple
            rule {(last.rule * 100).toFixed(1)}%.
          </p>
          {tests.length > 1 && (
            <div className="mt-3 max-w-[760px]">
              <Legend series={series} />
              <Chart
                label={`People served by ${agent.name} during the training`} series={series} format={share} formatX={thousands} height={210}
                xLabel="Decisions" xTicks={[0.25, 0.5, 0.75, 1].map(part => tests[Math.ceil(part * tests.length) - 1].steps)}
              />
            </div>
          )}
        </>
      )}
      <p className="mt-3 flex flex-wrap gap-x-6 gap-y-2 text-sm font-semibold text-plate">
        {agent.usable && <button type="button" onClick={onUse} className="underline underline-offset-4 hover:no-underline">Use in a scenario</button>}
        {isTraining(agent)
          ? <button type="button" onClick={onStop} className="inline-flex items-center gap-1.5 hover:underline"><Square className="w-3.5 h-3.5" />Stop the training</button>
          : <button type="button" onClick={onRemove} className="inline-flex items-center gap-1.5 text-quiet hover:text-lost"><Trash2 className="w-4 h-4" />Delete</button>}
      </p>
    </li>
  );
};

const TrainingForm = ({ defaults, fleet, currency, isBusy, onTrain }) => {
  const [name, setName] = useState('My agent');
  const [training, setTraining] = useState(defaults);
  const set = (key) => (value) => setTraining({ ...training, [key]: value });
  const chooseApproach = (approach) => setTraining({
    ...training, approach, ...(approach === 'stations' && training.algorithm === 'DQN' ? { algorithm: 'PPO', policy: 'scorer' } : {})
  });
  // DQN works only with a plain network
  const chooseAlgorithm = (algorithm) => setTraining({ ...training, algorithm, policy: algorithm === 'DQN' ? 'mlp' : training.policy });
  const [[first, last]] = training.periods;

  return (
    <form className="grid grid-cols-2 gap-x-3 gap-y-3 text-sm" onSubmit={(event) => { event.preventDefault(); onTrain(name, training); }}>
      <Field wide label="Name">
        <input value={name} maxLength={60} onChange={(event) => setName(event.target.value)} className="w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white" />
      </Field>
      <SelectField wide label="What it chooses from" hint={APPROACHES[training.approach][1]} value={training.approach} onChange={(event) => chooseApproach(event.target.value)}>
        {Object.entries(APPROACHES).map(([id, [title]]) => <option key={id} value={id}>{title}</option>)}
      </SelectField>
      <SelectField
        wide label="Reward" value={training.reward} onChange={(event) => set('reward')(event.target.value)}
        hint={training.reward === 'expected' ? 'A good tour is rewarded at once, with the trips it should save later.' : 'Only trips really lost since the last decision; harder to learn from.'}
      >
        <option value="expected">Trips saved now and expected later</option>
        <option value="lost">Lost trips only</option>
      </SelectField>
      <SelectField label="Algorithm" value={training.algorithm} onChange={(event) => chooseAlgorithm(event.target.value)}>
        <option>PPO</option><option>A2C</option>{training.approach === 'tours' && <option>DQN</option>}
      </SelectField>
      <SelectField label="Network" value={training.policy} onChange={(event) => set('policy')(event.target.value)} disabled={training.algorithm === 'DQN'}>
        <option value="scorer">Scores each option</option><option value="mlp">Plain (MLP)</option>
      </SelectField>
      <NumberField label="Decisions" integer min="1000" step="50000" value={training.steps} onChange={set('steps')} />
      <NumberField label="Learning rate" min="0.00001" step="0.0001" value={training.learning_rate} onChange={set('learning_rate')} />
      <NumberField label="Discount γ" min="0.5" max="1" step="0.01" value={training.gamma} onChange={set('gamma')} />
      <NumberField label="Simulations at once" integer min="1" max="64" value={training.n_envs} onChange={set('n_envs')} />
      <NumberField label="Seed" integer min="0" value={training.seed} onChange={set('seed')} />
      <span />
      {[[0, 'Learns from'], [1, 'Learns to']].map(([place, label]) => (
        <Field key={place} label={label}>
          <input
            type="date" value={[first, last][place]} className="w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white"
            onChange={(event) => event.target.value && set('periods')([place ? [first, event.target.value] : [event.target.value, last]])}
          />
        </Field>
      ))}
      <Field label="Test from">
        <input
          type="date" value={training.test_start} className="w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white"
          onChange={(event) => event.target.value && set('test_start')(event.target.value)}
        />
      </Field>
      <NumberField label="Test days" integer min="1" max="60" value={training.test_days} onChange={set('test_days')} />
      <label className="col-span-2 flex items-start gap-2">
        <input
          type="checkbox" className="mt-1 accent-[#0b2f5b]" checked={training.fleet === null}
          onChange={(event) => set('fleet')(event.target.checked ? null : fleet)}
        />
        <span>Learn with many different fleets, so that the agent can work with any</span>
      </label>
      {training.fleet && <div className="col-span-2"><FleetPart fleet={training.fleet} currency={currency} onChange={set('fleet')} isOpen /></div>}
      <button
        type="submit" disabled={isBusy}
        className="col-span-2 bg-plate text-white font-bold text-lg rounded pt-3 pb-2 hover:bg-[#143f75] disabled:bg-[#9aa8ba]"
      >
        {isBusy ? 'Another agent is learning' : 'Start the training'}
      </button>
    </form>
  );
};

const AgentsPage = ({ info, strategies, onRefresh, onUse }) => {
  const [error, setError] = useState(null);
  const agents = strategies?.agents ?? [];
  const attempt = async (action) => {
    setError(null);
    try {
      await action();
      await onRefresh();
    } catch (problem) {
      setError(problem.message);
    }
  };

  return (
    <div className="lg:grid lg:grid-cols-[360px_minmax(0,1fr)] lg:items-start">
      <aside className="bg-paper lg:border-r border-line lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto p-4" aria-label="New agent">
        <h2 className="text-lg font-extrabold mb-3">Train a new agent</h2>
        <TrainingForm
          defaults={info.training} fleet={info.scenario.fleet} currency={info.currency} isBusy={agents.some(isTraining)}
          onTrain={(name, training) => attempt(() => postJson('simulator/agents', { name, training }))}
        />
        {error && <p role="alert" className="mt-3 text-sm text-lost font-semibold">{error}</p>}
      </aside>
      <div className="min-w-0 bg-white px-4 py-6">
        <h2 className="text-2xl leading-tight font-extrabold max-w-[48ch]">Can a learning agent do better than the planner?</h2>
        <p className="mt-2 text-quiet max-w-[70ch]">
          Whenever a truck is free, the agent decides where it goes next. It learns from random days of the season and is tested on days
          that it has not seen. The training goes on when this page is closed.
        </p>
        <ul>
          {agents.map(agent => (
            <AgentCard
              key={agent.id} agent={agent} onUse={() => onUse(agent)}
              onStop={() => attempt(() => postJson(`simulator/agents/${agent.id}/stop`, {}))}
              onRemove={() => window.confirm(`Delete the agent “${agent.name}” for good?`) && attempt(() => deleteJson(`simulator/agents/${agent.id}`))}
            />
          ))}
        </ul>
        {strategies && agents.length === 0 && <p className="mt-6">There are no agents yet. Start the first training on the left.</p>}
      </div>
    </div>
  );
};

export default AgentsPage;
