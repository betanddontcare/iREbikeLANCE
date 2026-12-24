import React, { useState } from 'react';
import { Download } from 'lucide-react';
import { downloadFile, saveFile } from '../api';
import Chart, { Legend } from './Chart';
import Replay, { Letter } from './Replay';
import { lostShareOf } from './drawing';
import { LETTERS, colorOf, formatNumber, headline } from './scenarios';

// Name in the results, title, unit and format; `better`: whether more is better, for the arrows of differences
const MEASURES = [
  { name: 'served_share', title: 'People who get a bike', unit: '%', factor: 100, digits: 1 },
  { name: 'served_a_day', title: 'Trips a day', digits: 0 },
  { name: 'empty_share', title: 'Time without bikes', unit: '%', factor: 100, digits: 1 },
  { name: 'relocated_a_day', title: 'Bikes moved a day', digits: 0 },
  { name: 'truck_km_a_day', title: 'Truck distance a day', unit: ' km', digits: 0 },
  { name: 'cost_a_day', title: 'Cost of trucks a day', unit: 'currency', digits: 0 }
];

const show = (pair, { unit = '', ...format }, sign = false) => {
  const text = formatNumber(pair, { ...format, sign });
  return text === '–' ? text : text.includes(' ± ') ? text.replace(' ± ', `${unit} ± `) : `${text}${unit}`;
};

export const ResultsTable = ({ run, currency }) => {
  const isCompared = run.answers.length > 1;
  const measures = MEASURES.map(measure => measure.unit === 'currency' ? { ...measure, unit: ` ${currency}` } : measure);
  const records = run.records && {
    served_share: [run.records.served_share, null], served_a_day: [run.records.rentals_a_day, null],
    empty_share: [run.records.empty_share, null], relocated_a_day: [run.records.relocated_a_day, null]
  };
  return (
    <div className="overflow-x-auto relative">
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left align-bottom border-b-2 border-plate">
            <th scope="col" className="py-2 pr-4 font-bold">Scenario</th>
            {measures.map(({ name, title }) => (
              <th key={name} scope="col" className="py-2 px-3 font-bold text-right max-w-[8.5rem]">{title}</th>
            ))}
            {isCompared && <th scope="col" className="py-2 pl-3 font-bold text-right max-w-[8.5rem]">Cost of one more trip</th>}
          </tr>
        </thead>
        <tbody>
          {run.answers.map((answer, index) => (
            <tr key={index} className="border-b border-line align-top">
              <th scope="row" className="py-3 pr-4 font-semibold text-left min-w-[13rem]">
                <span className="flex gap-2"><Letter index={index} /><span className="pt-0.5">{answer.scenario.name}</span></span>
              </th>
              {measures.map(measure => (
                <td key={measure.name} className="py-3 px-3 text-right tabular-nums whitespace-nowrap">
                  <span className="font-semibold">{show(answer.table[measure.name], measure)}</span>
                  {answer.against_first && (
                    <span className="block text-xs text-quiet mt-0.5">
                      {show(answer.against_first[measure.name], { ...measure, unit: measure.unit === '%' ? ' pp' : measure.unit }, true)}
                    </span>
                  )}
                </td>
              ))}
              {isCompared && (
                <td className="py-3 pl-3 text-right tabular-nums whitespace-nowrap font-semibold">
                  {answer.against_first ? show(answer.against_first.cost_of_a_trip, { unit: ` ${currency}`, digits: 2 }) : '–'}
                </td>
              )}
            </tr>
          ))}
          {records && (
            <tr className="align-top text-quiet">
              <th scope="row" className="py-3 pr-4 font-normal text-left">
                What really happened on these days
                <span className="block text-xs">The first number is an estimate: nobody recorded people who left.</span>
              </th>
              {measures.map(measure => (
                <td key={measure.name} className="py-3 px-3 text-right tabular-nums whitespace-nowrap">
                  {records[measure.name] ? show(records[measure.name], measure) : '–'}
                </td>
              ))}
              {isCompared && <td className="py-3 pl-3 text-right">–</td>}
            </tr>
          )}
        </tbody>
      </table>
      <p className="text-xs text-quiet mt-2 max-w-[75ch]">
        {run.repeats > 1 && '± is half of the 95% confidence interval. '}
        {isCompared && `Small numbers are differences to ${LETTERS[0]}. Scenarios with the same demand and weather meet the same people, so differences are more certain than the results themselves. `}
        Costs use the rates from the settings, not real prices of an operator.
      </p>
    </div>
  );
};

const HourChart = ({ run }) => {
  const series = run.answers.slice(0, 5).map((answer, index) => ({
    name: answer.scenario.name, letter: LETTERS[index], color: colorOf(index),
    points: answer.by_clock.requests.map((people, hour) => ({ x: hour, y: people > 0 ? answer.by_clock.served[hour] / people : NaN }))
  }));
  return (
    <figure className="m-0 min-w-0">
      <figcaption className="text-lg font-bold mb-2">People who get a bike, by hour</figcaption>
      <Legend series={series} />
      <Chart
        label="Share of people who get a bike in every hour of the day" series={series} format={(share) => `${Math.round(share * 100)}%`}
        formatX={(hour) => `${hour}:00`} xTicks={[0, 4, 8, 12, 16, 20]}
      />
    </figure>
  );
};

const WorstStations = ({ run, info }) => {
  const [index, setIndex] = useState(run.answers.length - 1);
  const { scenario, stations } = run.answers[Math.min(index, run.answers.length - 1)];
  const names = [...info.stations, ...scenario.added].map(station => station.name);
  const lost = stations.requests_a_day.map((people, station) => [people - stations.served_a_day[station], station])
    .sort((one, other) => other[0] - one[0]).slice(0, 8);
  return (
    <div className="min-w-0">
      <h3 className="text-lg font-bold mb-2">Where most people find no bike</h3>
      {run.answers.length > 1 && (
        <select
          aria-label="Scenario for the list of stations" value={index} onChange={(event) => setIndex(Number(event.target.value))}
          className="w-full mb-2 text-sm font-semibold border-b border-line bg-white pt-1.5 pb-1 truncate"
        >
          {run.answers.map((answer, number) => (
            <option key={number} value={number}>{LETTERS[number] ? `${LETTERS[number]}: ` : ''}{answer.scenario.name}</option>
          ))}
        </select>
      )}
      <table className="w-full text-sm">
        <thead>
          <tr className="text-left text-quiet">
            <th scope="col" className="py-1 font-normal">Station</th>
            <th scope="col" className="py-1 font-normal text-right">People a day</th>
            <th scope="col" className="py-1 font-normal text-right">Without a bike</th>
          </tr>
        </thead>
        <tbody>
          {lost.map(([, station]) => (
            <tr key={station} className="border-t border-line">
              <th scope="row" className="py-1.5 pr-2 font-semibold text-left">{names[station]}</th>
              <td className="py-1.5 text-right tabular-nums">{Math.round(stations.requests_a_day[station])}</td>
              <td className="py-1.5 text-right tabular-nums text-lost font-semibold">{Math.round(lostShareOf(stations, station) * 100)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

const Results = ({ run, info }) => {
  const [error, setError] = useState(null);
  const saveReport = async () => {
    setError(null);
    try {
      await downloadFile(`simulator/runs/${run.id}/report`, `simulation_${run.created.replace(/:/g, '')}.zip`);
    } catch (problem) {
      setError(problem.message);
    }
  };
  const saveScenarios = () => saveFile(
    new Blob([JSON.stringify(run.answers.map(answer => answer.scenario), null, 2)], { type: 'application/json' }), 'scenarios.json'
  );
  const link = 'inline-flex items-center gap-2 text-sm font-semibold text-plate underline underline-offset-4 hover:no-underline';

  return (
    <div className="space-y-8">
      <div className="px-4">
        <h2 className="text-2xl lg:text-[1.7rem] leading-tight font-extrabold max-w-[46ch]">{headline(run)}</h2>
        <p className="mt-2 flex flex-wrap gap-x-6 gap-y-2">
          <button type="button" className={link} onClick={saveReport}><Download className="w-4 h-4" />Download the report</button>
          <button type="button" className={link} onClick={saveScenarios}><Download className="w-4 h-4" />Save the scenarios</button>
        </p>
        {error && <p role="alert" className="mt-2 text-sm text-lost font-semibold">{error}</p>}
      </div>
      <Replay key={run.id} run={run} info={info} />
      <section className="px-4" aria-label="Results"><ResultsTable run={run} currency={info.currency} /></section>
      <section className="px-4 grid gap-x-10 gap-y-8 xl:grid-cols-[3fr_2fr]" aria-label="Details">
        <HourChart run={run} />
        <WorstStations key={run.id} run={run} info={info} />
      </section>
    </div>
  );
};

export default Results;
