import React from 'react';
import { BarChart3, CheckCircle, MapPin, X } from 'lucide-react';

const STRATEGIES = ['no_moves', 'baseline', 'rule', 'rule_forecast', 'user'];

const points = (difference) => `${difference >= 0 ? '+' : ''}${difference.toFixed(1)} pp`;

// What the numbers mean: the agent is useful only if it does better than leaving the bikes alone
const verdict = ({ user, no_moves: noMoves, rule, rule_forecast: ruleForecast }) => {
  if (user.success_rate > Math.max(rule.success_rate, ruleForecast.success_rate)) {
    return 'The agent found a better strategy than the simple rules.';
  }
  if (user.success_rate > noMoves.success_rate) {
    return 'The agent helps the users, but a simple rule serves more trips.';
  }
  return 'The agent does not help: leaving the bikes alone serves as many trips or more. Try another learning approach, more training steps or other reward weights.';
};

const Decisions = ({ strategy, stationNames }) => {
  const nameOf = (id) => stationNames[id] || id;
  return (
    <div className="bg-gray-50 rounded-lg p-4 border min-w-0">
      <h5 className="font-medium text-gray-800 mb-3 text-center">{strategy.name}</h5>
      <div className="bg-white rounded border h-64 p-3 overflow-y-auto">
        <div className="text-xs text-gray-600 mb-2">First Decisions:</div>
        {strategy.decisions.length > 0 ? (
          <div className="space-y-2">
            {strategy.decisions.map((decision, i) => (
              <div key={i} className="text-xs bg-gray-50 p-2 rounded">
                <div className="text-gray-800">{nameOf(decision.from_station)} → {nameOf(decision.to_station)}</div>
                <div className="text-gray-600">{decision.bikes_moved} bikes, {decision.distance.toFixed(1)} km</div>
              </div>
            ))}
          </div>
        ) : (
          <div className="text-gray-500 text-center py-8">No bikes were moved</div>
        )}
      </div>
    </div>
  );
};

// Results of the trained agent next to strategies that do not learn, all on the same days
const StrategyComparison = ({ comparison, configuration, title, stationNames, onClose }) => {
  const strategies = STRATEGIES.map(key => ({ key, ...comparison[key] }));
  const { user, baseline, no_moves: noMoves, rule_forecast: ruleForecast } = comparison;
  const best = Math.max(...strategies.map(strategy => strategy.success_rate));
  const headerStyle = "border border-gray-200 px-4 py-3 text-center font-semibold text-gray-700";
  const cellStyle = "border border-gray-200 px-4 py-3 text-center text-gray-700";

  return (
    <div className="bg-white rounded-lg shadow-xl p-6">
      <div className="flex items-center justify-between mb-6">
        <h3 className="text-xl font-semibold text-gray-800">
          <span className="flex items-center"><BarChart3 className="h-6 w-6 mr-2 text-purple-600" /> Model Comparison</span>
          <span className="text-sm font-normal text-gray-500">{title}</span>
        </h3>
        <button onClick={onClose} aria-label="Close comparison" className="text-gray-500 hover:text-gray-700">
          <X className="h-5 w-5" />
        </button>
      </div>

      <div className="mb-6 p-3 bg-blue-50 rounded-lg border border-blue-200 text-blue-800 text-sm flex items-start">
        <CheckCircle className="h-4 w-4 mr-2 mt-0.5 flex-shrink-0" />
        <span>
          <strong className="font-medium">Same conditions for all:</strong> {configuration.start_date} to {configuration.end_date}, days
          tested: {configuration.days}, stations: {configuration.n_stations}
        </span>
      </div>

      <div className="overflow-x-auto mb-6">
        <table className="w-full border-collapse border border-gray-200" style={{ fontVariantNumeric: 'tabular-nums' }}>
          <thead>
            <tr className="bg-gray-50">
              <th className="border border-gray-200 px-4 py-3 text-left font-semibold text-gray-700">Strategy</th>
              <th className={headerStyle}>Success Rate ⭐</th>
              <th className={headerStyle}>Avg Reward</th>
              <th className={headerStyle}>Bikes Moved per Day</th>
              <th className={headerStyle}>Moves per Day</th>
              <th className={headerStyle}>Avg Distance</th>
            </tr>
          </thead>
          <tbody>
            {strategies.map(strategy => (
              <tr key={strategy.key} className={strategy.key === 'user' ? 'bg-blue-50' : ''}>
                <td className="border border-gray-200 px-4 py-3">
                  <div className="font-medium text-gray-900">{strategy.name}</div>
                  <div className="text-sm text-gray-500">{strategy.description}</div>
                </td>
                <td className={cellStyle}>
                  <span className="text-lg font-medium text-gray-900">{strategy.success_rate.toFixed(1)}%</span>
                  {strategy.success_rate === best && <span className="ml-2 text-xs bg-green-100 text-green-800 px-2 py-1 rounded-full">BEST</span>}
                </td>
                <td className={cellStyle}>{strategy.avg_reward.toFixed(1)}</td>
                <td className={cellStyle}>{strategy.avg_relocations_per_episode.toFixed(0)}</td>
                <td className={cellStyle}>{strategy.moves_per_episode.toFixed(0)}</td>
                <td className={cellStyle}>{strategy.moves_per_episode > 0 ? `${strategy.avg_distance.toFixed(2)} km` : '–'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mb-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
        <h5 className="font-medium text-blue-800 mb-2">Test Results Summary</h5>
        <ul className="text-sm text-blue-700 space-y-1 list-disc list-inside">
          <li><strong>{verdict(comparison)}</strong></li>
          <li>
            Success rate {user.success_rate.toFixed(1)}%: {points(user.success_rate - noMoves.success_rate)} vs no
            moves, {points(user.success_rate - baseline.success_rate)} vs random
            decisions, {points(user.success_rate - ruleForecast.success_rate)} vs the simple rule with forecast
          </li>
          <li>
            Effort: {user.avg_relocations_per_episode.toFixed(0)} bikes per day
            in {user.moves_per_episode.toFixed(0)} moves; the simple rule with forecast needs {ruleForecast.avg_relocations_per_episode.toFixed(0)} bikes
          </li>
        </ul>
      </div>

      <h4 className="text-lg font-semibold text-gray-800 flex items-center mb-4">
        <MapPin className="h-5 w-5 mr-2 text-indigo-600" />
        Performance Analysis
      </h4>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {[baseline, ruleForecast, user].map(strategy => (
          <Decisions key={strategy.name} strategy={strategy} stationNames={stationNames} />
        ))}
      </div>
    </div>
  );
};

export default StrategyComparison;
