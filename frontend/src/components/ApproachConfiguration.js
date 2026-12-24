import React from 'react';
import { Brain } from 'lucide-react';
import NumberInput from './NumberInput';
import { findPreset, withAlgorithm, withSimulations } from '../approach';

const inputStyle = "w-full border-gray-300 rounded-md shadow-sm text-sm p-2 focus:ring-indigo-500 focus:border-indigo-500";

const Field = ({ label, hint, children }) => (
  <label className="block text-sm font-medium text-gray-700">
    {label}
    {hint && <span className="text-xs text-gray-500 font-normal block">{hint}</span>}
    <div className="mt-1 font-normal">{children}</div>
  </label>
);

// How the agent learns: ready-made sets and the single settings, to be combined freely
const ApproachConfiguration = ({ approach, presets, onChange, onPreset }) => {
  const activePreset = findPreset(approach, presets);
  const change = (settings) => onChange({ ...approach, ...settings });
  const numberField = (name, props) => (
    <NumberInput value={approach[name]} onChange={(value) => change({ [name]: value })} className={inputStyle} {...props} />
  );

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h3 className="text-lg font-semibold mb-4 flex items-center">
        <Brain className="h-5 w-5 mr-2 text-indigo-600" />
        Learning Approach
      </h3>

      <div className="grid grid-cols-2 gap-2 mb-2">
        {Object.entries(presets).map(([key, preset]) => (
          <button
            key={key}
            onClick={() => onPreset(key)}
            aria-pressed={key === activePreset}
            className={`text-sm px-3 py-2 rounded border transition-colors ${key === activePreset
              ? 'bg-indigo-600 border-indigo-600 text-white'
              : 'bg-white border-indigo-200 text-indigo-700 hover:bg-indigo-50'}`}
          >
            {preset.name}
          </button>
        ))}
      </div>
      <p className="text-xs text-gray-500 mb-4">
        {activePreset ? presets[activePreset].description : 'Your own combination of settings.'}
      </p>

      <div className="space-y-4">
        <Field label="Stations to Choose From">
          <select value={approach.action_space} onChange={(e) => change({ action_space: e.target.value })} className={inputStyle}>
            <option value="all">All pairs of stations</option>
            <option value="candidates">Candidates only</option>
          </select>
        </Field>
        {approach.action_space === 'candidates' && (
          <Field label="Number of Candidates" hint="So many largest surpluses and so many largest shortages">
            {numberField('n_candidates', { integer: true, min: 2, max: 50 })}
          </Field>
        )}

        <Field label="Reward in Training" hint="The reward weights work in both cases">
          <select value={approach.reward_mode} onChange={(e) => change({ reward_mode: e.target.value })} className={inputStyle}>
            <option value="configured">As configured</option>
            <option value="gain">Gain over the same day without moves</option>
          </select>
        </Field>

        <div className="grid grid-cols-2 gap-4 items-end">
          <Field label="Algorithm">
            <select
              value={approach.algorithm}
              onChange={(e) => onChange(withAlgorithm(approach, e.target.value))}
              className={inputStyle}
            >
              <option value="PPO">PPO</option>
              <option value="A2C">A2C</option>
            </select>
          </Field>
          <Field label="Learning Rate">
            {numberField('learning_rate', { step: 0.0001, min: 0.000001, max: 1 })}
          </Field>
          <Field label="Discount Factor" hint="Gamma, for later effects">
            {numberField('gamma', { step: 0.01, min: 0, max: 1 })}
          </Field>
          <Field label="Simulations" hint="Running side by side">
            {numberField('n_envs', {
              integer: true, min: 1, max: 64, onChange: (value) => onChange(withSimulations(approach, value))
            })}
          </Field>
          <Field label="Steps per Update" hint="In all simulations">
            {numberField('rollout_steps', { integer: true, min: 2 })}
          </Field>
          {approach.algorithm === 'PPO' && (
            <Field label="Batch Size" hint="Steps used at once">
              {numberField('batch_size', { integer: true, min: 2 })}
            </Field>
          )}
        </div>

        <fieldset>
          <legend className="text-sm font-medium text-gray-700 mb-1">What the Agent Sees</legend>
          <div className="text-xs text-gray-500 mb-1">Besides stations, bikes and time</div>
          {[['use_weather', 'Weather'], ['use_forecast', 'Demand forecast']].map(([name, label]) => (
            <label key={name} className="flex items-center text-sm text-gray-700 py-0.5">
              <input
                type="checkbox"
                checked={approach[name]}
                onChange={(e) => change({ [name]: e.target.checked })}
                className="mr-2 rounded border-gray-300 text-indigo-600 focus:ring-indigo-500"
              />
              {label}
            </label>
          ))}
        </fieldset>
      </div>
    </div>
  );
};

export default ApproachConfiguration;
