import React, { useState } from 'react';
import NumberInput from '../components/NumberInput';
import { Download } from 'lucide-react';
import { downloadFile } from '../api';
import Chart from './Chart';
import { PeriodFields, Progress } from './SimulatorPage';
import { formatNumber, nameOf, shareText, toBackend, usesTrucks } from './scenarios';
import useScrollTo from './useScrollTo';
import { SETTINGS, balances, bestValue, listText, parseValues } from './sweeps';

const INPUT = 'w-full border border-line rounded px-2 pt-1.5 pb-1 bg-white text-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-plate';

const SweepResults = ({ run, currency, tripValue, onTripValue }) => {
  const money = (value) => `${formatNumber([value, null])} ${currency}`;
  const [error, setError] = useState(null);
  const setting = SETTINGS.find(item => item.name === run.setting);
  const values = run.values.map(setting.toPage);
  const results = balances(run.answers, tripValue);
  const { best, similar } = bestValue(run.answers, tripValue);
  const hasCosts = Boolean(setting.trucks);
  const isTrucks = setting.name === 'fleet.trucks';
  const text = (index) => `${values[index]}${isTrucks ? (values[index] === 1 ? ' truck' : ' trucks') : ''}`;
  const color = '#257de0';
  const top = run.answers.reduce((one, answer, index) =>
    answer.table.served_share[0] > run.answers[one].table.served_share[0] ? index : one, 0);

  return (
    <div className="space-y-8 px-4 py-6">
      <div>
        <h2 className="text-2xl lg:text-[1.7rem] leading-tight font-extrabold max-w-[48ch]">
          {hasCosts
            ? `When a trip is worth ${tripValue} ${currency}, the best choice is ${text(best)}${isTrucks ? '' : ` (${setting.label.toLowerCase()})`}.`
            : `${setting.label}: with ${values[top]} most people get a bike, ${shareText(run.answers[top].table.served_share)}.`}
        </h2>
        {hasCosts && (
          <div className="mt-3 flex flex-wrap items-end gap-x-8 gap-y-3 text-sm">
            <label>
              <span className="block mb-1">Value of one trip for the city <span className="text-quiet">[{currency}]</span></span>
              <NumberInput min="0" step="0.5" value={tripValue} onChange={onTripValue} className={`${INPUT} max-w-[8rem]`} />
            </label>
            <p className="max-w-[60ch] text-quiet">
              {best > 0 && `It gives ${money(results[best].mean)} a day more than ${text(0)}, after the costs of trucks. `}
              {similar.length > 0 && `${listText(similar.map(index => values[index]))} may be as good: the difference is within the margin of error. `}
              The value of a trip is your assumption: nobody measured it.
            </p>
          </div>
        )}
      </div>
      <div className="grid gap-x-10 gap-y-8 xl:grid-cols-2">
        <figure className="m-0 min-w-0">
          <figcaption className="text-lg font-bold mb-2">People who get a bike</figcaption>
          <Chart
            label={`Share of people who get a bike against: ${setting.label}`} dots xLabel={setting.label}
            series={[{
              name: 'get a bike', color,
              points: run.answers.map((answer, index) => ({ x: values[index], y: answer.table.served_share[0], margin: answer.table.served_share[1] }))
            }]}
            format={(share, margin) => `${(share * 100).toFixed(margin === undefined ? 0 : 1)}%${margin ? ` ± ${(margin * 100).toFixed(1)}` : ''}`}
            reference={run.records ? { y: run.records.served_share, label: 'what really happened (estimate)' } : undefined}
          />
        </figure>
        {hasCosts && (
          <figure className="m-0 min-w-0">
            <figcaption className="text-lg font-bold mb-2">Balance a day against {text(0)}</figcaption>
            <Chart
              label={`Value of additional trips minus costs of trucks against: ${setting.label}`} dots xLabel={setting.label}
              series={[{ name: 'balance', color: '#00b894', points: results.map(({ mean, margin }, index) => ({ x: values[index], y: mean, margin })) }]}
              format={(value) => `${formatNumber([value, null])}`}
            />
            <p className="text-xs text-quiet">{currency} a day: value of additional trips minus additional costs of trucks.</p>
          </figure>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr className="text-right align-bottom border-b-2 border-plate">
              <th scope="col" className="py-2 pr-4 text-left">{setting.label}</th>
              <th scope="col" className="py-2 px-3">People who get a bike</th>
              <th scope="col" className="py-2 px-3">Trips a day</th>
              <th scope="col" className="py-2 px-3">Time without bikes</th>
              {hasCosts && <th scope="col" className="py-2 px-3">Cost of trucks a day</th>}
              {hasCosts && <th scope="col" className="py-2 px-3">Cost of one more trip than in the row above</th>}
              {hasCosts && <th scope="col" className="py-2 pl-3">Balance a day</th>}
            </tr>
          </thead>
          <tbody>
            {run.answers.map((answer, index) => (
              <tr key={index} className={`text-right whitespace-nowrap border-b border-line ${hasCosts && index === best ? 'bg-plate-soft font-semibold' : ''}`}>
                <th scope="row" className="py-2 pr-4 pl-1 text-left font-semibold">{values[index]}</th>
                <td className="py-2 px-3">{shareText(answer.table.served_share)}</td>
                <td className="py-2 px-3">{formatNumber(answer.table.served_a_day)}</td>
                <td className="py-2 px-3">{shareText(answer.table.empty_share)}</td>
                {hasCosts && <td className="py-2 px-3">{formatNumber(answer.table.cost_a_day)} {currency}</td>}
                {hasCosts && (
                  <td className="py-2 px-3">
                    {answer.against_previous ? `${formatNumber(answer.against_previous.cost_of_a_trip, { digits: 2 })}${answer.against_previous.cost_of_a_trip[0] === null ? '' : ` ${currency}`}` : '–'}
                  </td>
                )}
                {hasCosts && <td className="py-2 pl-3 pr-1">{money(results[index].mean)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        <button
          type="button" className="inline-flex items-center gap-2 text-sm font-semibold text-plate underline underline-offset-4 hover:no-underline"
          onClick={() => downloadFile(`simulator/runs/${run.id}/report`, `simulation_${run.created.replace(/:/g, '')}.zip`).catch(problem => setError(problem.message))}
        >
          <Download className="w-4 h-4" />Download the report
        </button>
      </p>
      {error && <p role="alert" className="text-sm text-lost font-semibold">{error}</p>}
    </div>
  );
};

// One setting with several values: how many trucks, bikes or stations pay off
const SweepPage = ({ info, strategies, common, onCommon, scenarios, simulation }) => {
  const suitable = scenarios.filter(usesTrucks);
  const [baseId, setBaseId] = useState((suitable[suitable.length - 1] ?? scenarios[0]).id);
  const [settingName, setSettingName] = useState(SETTINGS[0].name);
  const [text, setText] = useState(SETTINGS[0].values.join(', '));
  const [tripValue, setTripValue] = useState(5);
  const [mistake, setMistake] = useState(null);
  const { run, progress, error, start, stop } = simulation;
  const resultsRef = useScrollTo(run);
  const base = scenarios.find(scenario => scenario.id === baseId) ?? scenarios[0];
  const setting = SETTINGS.find(item => item.name === settingName);

  const choose = (name) => {
    setSettingName(name);
    setText(SETTINGS.find(item => item.name === name).values.join(', '));
    setMistake(null);
  };
  const simulate = () => {
    try {
      if (setting.trucks && !usesTrucks(base)) throw new Error('This scenario has no trucks. Choose another one or another setting');
      if (setting.generated && common.demand === 'recorded') throw new Error('Recorded trips cannot change with the demand. Choose random days');
      const values = parseValues(text, setting).map(setting.toBackend);
      setMistake(null);
      start({ scenario: toBackend(base, common, strategies, info.scenario), setting: setting.name, values, repeats: common.repeats });
    } catch (problem) {
      setMistake(problem.message);
    }
  };

  return (
    <div className="lg:grid lg:grid-cols-[360px_minmax(0,1fr)] lg:items-start">
      <aside className="bg-paper lg:border-r border-line lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto p-4 space-y-4 text-sm" aria-label="Settings">
        <PeriodFields common={common} info={info} onChange={onCommon} />
        <label className="block"><span className="block mb-1">Scenario to start from</span>
          <select value={base.id} onChange={(event) => setBaseId(event.target.value)} className={INPUT}>
            {scenarios.map(scenario => <option key={scenario.id} value={scenario.id}>{nameOf(scenario, strategies, info.scenario)}</option>)}
          </select>
          <span className="block text-xs text-quiet mt-1">Scenarios come from the page “Simulator”.</span>
        </label>
        <label className="block"><span className="block mb-1">What changes</span>
          <select value={settingName} onChange={(event) => choose(event.target.value)} className={INPUT}>
            {SETTINGS.map(item => <option key={item.name} value={item.name}>{item.label}</option>)}
          </select>
        </label>
        <label className="block"><span className="block mb-1">Values</span>
          <input value={text} onChange={(event) => setText(event.target.value)} className={INPUT} />
        </label>
        {progress ? <Progress progress={progress} onStop={stop} /> : (
          <button type="button" onClick={simulate} className="w-full bg-plate text-white font-bold text-lg rounded pt-3 pb-2 hover:bg-[#143f75]">
            Try all values
          </button>
        )}
        {(mistake ?? error) && <p role="alert" className="text-lost font-semibold">{mistake ?? error}</p>}
      </aside>
      <div ref={resultsRef} className="min-w-0 bg-white">
        {run ? <SweepResults key={run.id} run={run} currency={info.currency} tripValue={tripValue} onTripValue={setTripValue} /> : (
          <div className="px-4 py-6 max-w-[70ch]">
            <h2 className="text-2xl leading-tight font-extrabold">How many trucks pay off?</h2>
            <p className="mt-2 text-quiet">
              Every additional truck helps less than the one before and costs the same. Choose a setting and a few values: each of them
              is simulated with the same people, so you see how much the next step brings and what it costs.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default SweepPage;
