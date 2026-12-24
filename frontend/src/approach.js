// A2C updates the policy after a few steps of every simulation and PPO after a longer series of them,
// so other settings have to follow the algorithm and the number of simulations
const A2C_STEPS = 5;

export const withAlgorithm = (approach, algorithm) => ({
  ...approach,
  algorithm,
  ...(algorithm === 'A2C'
    ? { learning_rate: 0.0007, rollout_steps: A2C_STEPS * approach.n_envs }
    : { learning_rate: 0.0003, rollout_steps: 2048 })
});

export const withSimulations = (approach, n_envs) => ({
  ...approach,
  n_envs,
  ...(approach.algorithm === 'A2C' && { rollout_steps: A2C_STEPS * n_envs })
});

const sameSettings = (a, b) => Object.keys(b).every(name => a[name] === b[name]);

// Key of the ready-made set with exactly these settings, if there is one
export const findPreset = (approach, presets) => (
  Object.keys(presets).find(key => sameSettings(approach, presets[key].settings))
);

export const describeApproach = (approach) => [
  approach.action_space === 'candidates'
    ? `${approach.n_candidates} + ${approach.n_candidates} candidate stations`
    : 'all pairs of stations',
  approach.reward_mode === 'gain' ? 'gain reward' : 'configured reward',
  `${approach.algorithm}, gamma ${approach.gamma}, learning rate ${approach.learning_rate}`,
  `${approach.n_envs} simulation${approach.n_envs > 1 ? 's' : ''}, ${approach.rollout_steps} steps per update`,
  approach.use_weather && approach.use_forecast ? 'weather and forecast'
    : approach.use_weather ? 'weather, no forecast'
    : approach.use_forecast ? 'forecast, no weather'
    : 'no weather, no forecast'
].join(' · ');

export const approachName = (approach, presets) => {
  const preset = findPreset(approach, presets);
  return preset ? presets[preset].name : 'Custom';
};

// Reward weights that differ from the optimal ones, as text
export const describeWeights = (weights, optimalWeights) => {
  const changed = Object.keys(weights).filter(name => weights[name] !== optimalWeights[name]);
  if (changed.length === 0) return 'optimal weights';
  return changed.map(name => `${name.replace(/_/g, ' ')} ${weights[name]}`).join(', ');
};
