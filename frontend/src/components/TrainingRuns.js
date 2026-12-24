import React from 'react';
import { BarChart3, Download, FlaskConical } from 'lucide-react';
import { approachName, describeApproach, describeWeights } from '../approach';

const formatTime = (isoTime) => isoTime.replace('T', ' ').slice(0, 16);

// All finished trainings with their settings and results on the selected testing period
const TrainingRuns = ({ runs, presets, optimalWeights, period, testing, onTestAll, onCompare, onDownload }) => {
  const testOf = (run) => run.tests[`${period.start} to ${period.end}`]?.strategies;
  const untested = runs.filter(run => !testOf(run));
  const best = Math.max(...runs.map(run => testOf(run)?.user.success_rate ?? 0));
  const headerStyle = "px-3 py-2 font-semibold text-gray-700 align-bottom";

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-xl font-semibold flex items-center text-gray-800">
            <FlaskConical className="h-5 w-5 mr-2 text-indigo-600" /> Experiments
          </h3>
          <p className="text-sm text-gray-500">
            Finished trainings, tested on {period.start} to {period.end} (the Testing Period above)
          </p>
        </div>
        <button
          onClick={() => onTestAll(untested)}
          disabled={testing !== null || untested.length === 0}
          className="bg-indigo-600 text-white px-3 py-1.5 rounded-md text-sm hover:bg-indigo-700 shadow-sm disabled:opacity-50"
        >
          {testing !== null ? `Testing... ${testing.done + 1} of ${testing.all}`
            : untested.length === 0 ? 'All Tested'
            : `Test ${untested.length} Not Tested`}
        </button>
      </div>

      <div className="relative overflow-x-auto">
        <table className="w-full text-sm text-gray-700" style={{ fontVariantNumeric: 'tabular-nums' }}>
          <thead>
            <tr className="bg-gray-50 text-left">
              <th className={headerStyle}>Training</th>
              <th className={headerStyle}>Settings</th>
              <th className={`${headerStyle} text-right`}>Success Rate<br /><span className="font-normal text-gray-500">in the test</span></th>
              <th className={`${headerStyle} text-right`}>vs No Moves</th>
              <th className={`${headerStyle} text-right`}>Bikes Moved<br /><span className="font-normal text-gray-500">per day</span></th>
              <th className={headerStyle}><span className="sr-only">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {runs.map(run => {
              const { setup, results } = run;
              const test = testOf(run);
              const gain = test && test.user.success_rate - test.no_moves.success_rate;
              return (
                <tr key={run.id} className="border-t border-gray-200 align-top">
                  <td className="px-3 py-2 whitespace-nowrap">
                    <div className="font-medium text-gray-900">{approachName(setup.approach, presets)}</div>
                    <div className="text-xs text-gray-500">{formatTime(run.created)}</div>
                  </td>
                  <td className="px-3 py-2">
                    <div>
                      {setup.total_timesteps.toLocaleString('en-US')} steps, {setup.stations} stations, seed {setup.seed}, {setup.start_date} to {setup.end_date}
                    </div>
                    <div className="text-xs text-gray-500">
                      {describeApproach(setup.approach)} · {describeWeights(setup.reward_weights, optimalWeights)}
                      {setup.max_bikes_users && ` · ${setup.max_bikes_users} bikes`}
                    </div>
                  </td>
                  <td className="px-3 py-2 text-right whitespace-nowrap">
                    {test ? (
                      <>
                        {test.user.success_rate === best && <span className="mr-2 text-xs bg-green-100 text-green-800 px-2 py-0.5 rounded-full">BEST</span>}
                        <span className="font-medium text-gray-900">{test.user.success_rate.toFixed(1)}%</span>
                      </>
                    ) : <span className="text-gray-400">not tested</span>}
                    <div className="text-xs text-gray-500">training {results.success_rate.toFixed(1)}%</div>
                  </td>
                  <td className="px-3 py-2 text-right whitespace-nowrap">{test ? `${gain >= 0 ? '+' : ''}${gain.toFixed(1)} pp` : '–'}</td>
                  <td className="px-3 py-2 text-right">{test ? test.user.bikes_per_day.toFixed(0) : '–'}</td>
                  <td className="px-3 py-2 whitespace-nowrap text-right">
                    <button
                      onClick={() => onCompare(run)}
                      disabled={testing !== null}
                      className="text-purple-700 hover:underline disabled:opacity-50 inline-flex items-center mr-3"
                    >
                      <BarChart3 className="h-4 w-4 mr-1" /> Compare
                    </button>
                    <button onClick={() => onDownload(run.id)} className="text-green-700 hover:underline inline-flex items-center">
                      <Download className="h-4 w-4 mr-1" /> Download
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default TrainingRuns;
