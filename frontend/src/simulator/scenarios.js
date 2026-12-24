// Scenarios as the page keeps them: the same settings as in the backend (simulator/scenario.py), and `id`.
// An empty name means that the name follows from the settings.

export const LETTERS = 'ABCDEFGHIJ';
// Orange belongs to trucks and red to people without a bike, so scenarios do not use them
export const COLORS = ['#257de0', '#00b894', '#6a4ce2', '#ee7fac', '#008a17'];
export const colorOf = (index) => COLORS[index] ?? '#7a8594';

const BUILT_IN = {
  none: ['No trucks', 'Nobody moves bikes.'],
  operator: ['Recorded operator', 'Repeats the relocations found in the records.'],
  random: ['Random moves', 'Random loads between random stations.'],
  rule: ['Simple rule', 'From the station with the most spare bikes to the one that needs them most.'],
  planner: ['Planner', 'Chooses the tour that saves the most trips in an hour of work.'],
};

let lastId = 0;
export const newId = () => {
  lastId += 1;
  return `${Date.now().toString(36)}-${lastId}`;
};

export const usesTrucks = (scenario) => !['none', 'operator'].includes(scenario.strategy);

// Strategies to choose from, in groups: [{ value, group, label, text, disabled }]
export const strategyOptions = (strategies) => [
  ...(strategies?.built_in ?? Object.keys(BUILT_IN)).filter(id => BUILT_IN[id]) // the agent is listed by its names
    .map(id => ({ value: id, group: 'Built in', label: BUILT_IN[id][0], text: BUILT_IN[id][1] })),
  ...(strategies?.agents ?? []).filter(agent => agent.usable).map(agent => ({
    value: `agent:${agent.id}`, group: 'Trained agents', label: agent.name,
    text: `${agent.training.algorithm}, ${agent.steps.toLocaleString('en-US')} decisions of trucks in the training.`
  })),
  ...(strategies?.own ?? []).map(own => ({
    value: own.id, group: 'Own strategies', label: own.name, text: own.error ?? own.description, disabled: Boolean(own.error)
  }))
];

export const strategyValue = (scenario) =>
  scenario.strategy === 'agent' ? `agent:${scenario.agent}` : scenario.strategy;

export const withStrategy = (scenario, value) => value.startsWith('agent:')
  ? { ...scenario, strategy: 'agent', agent: value.slice('agent:'.length) }
  : { ...scenario, strategy: value, agent: null };

const strategyName = (scenario, strategies) =>
  strategyOptions(strategies).find(option => option.value === strategyValue(scenario))?.label
  ?? BUILT_IN[scenario.strategy]?.[0] ?? scenario.agent ?? scenario.strategy;

const signed = (number, unit = '') => `${number > 0 ? '+' : '−'}${Math.abs(number)}${unit}`;
const counted = (number, one, many) => `${number} ${number === 1 ? one : many}`;
const percent = (scale) => signed(Math.round((scale - 1) * 1000) / 10, '%');

// What makes the scenario different from the recorded system, in a few words each. In some systems (`defaults`) bikes
// stand only in racks, in others also next to them
export const changesOf = (scenario, defaults = {}) => {
  const changes = [];
  if (scenario.demand_scale !== 1) changes.push(`demand ${percent(scenario.demand_scale)}`);
  if (scenario.bikes_scale !== 1) changes.push(`bikes ${percent(scenario.bikes_scale)}`);
  if (scenario.weather?.like) changes.push(`weather of ${scenario.weather.like}`);
  if (scenario.weather?.temperature) changes.push(signed(scenario.weather.temperature, ' °C'));
  if (scenario.weather?.rain) changes.push(`rain ${signed(scenario.weather.rain, ' mm/h')}`);
  if (scenario.rack_limit !== (defaults.rack_limit ?? null)) {
    changes.push(scenario.rack_limit === null ? 'bikes also next to racks' : 'bikes only in racks');
  }
  if (scenario.closed.length) changes.push(counted(scenario.closed.length, 'station closed', 'stations closed'));
  if (scenario.added.length) changes.push(counted(scenario.added.length, 'new station', 'new stations'));
  if (scenario.events.length) changes.push(counted(scenario.events.length, 'event', 'events'));
  return changes;
};

export const nameOf = (scenario, strategies, defaults) => scenario.name || [
  strategyName(scenario, strategies),
  ...(usesTrucks(scenario) ? [counted(scenario.fleet.trucks, 'truck', 'trucks')] : []),
  ...changesOf(scenario, defaults)
].join(', ');

export const newScenario = (defaults, changes = {}) => ({ ...defaults, name: '', ...changes, id: newId() });

export const defaultScenarios = (defaults) => [
  newScenario(defaults, { strategy: 'none' }),
  newScenario(defaults, { strategy: 'planner' })
];

// Recorded trips cannot change with the demand, the weather, new stations or events
export const FIXED_WITH_RECORDS = { demand_scale: 1, weather: null, added: [], events: [] };

// A scenario as the backend expects it
export const toBackend = (scenario, common, strategies, defaults) => {
  const { id, ...settings } = scenario;
  return {
    ...settings,
    name: nameOf(scenario, strategies, defaults),
    start: common.start,
    days: common.days,
    demand: common.demand,
    ...(common.demand === 'recorded' ? FIXED_WITH_RECORDS : {})
  };
};

// Settings from a file: only known names, the rest from the default scenario
export const fromBackend = (data, defaults) => {
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('This file has no scenario');
  const unknown = Object.keys(data).filter(name => !(name in defaults));
  if (unknown.length) throw new Error(`Unknown settings in the file: ${unknown.join(', ')}`);
  return newScenario(defaults, {
    ...data,
    fleet: { ...defaults.fleet, ...data.fleet },
    goals: { ...defaults.goals, ...data.goals }
  });
};

// '84.4 ± 0.3' for a pair [mean, margin]
export const formatNumber = ([mean, margin] = [null, null], { factor = 1, digits = 0, sign = false } = {}) => {
  if (mean === null || mean === undefined) return '–';
  const show = (value) => Math.abs(value * factor)
    .toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const isZero = (value) => Number(show(value).replace(/,/g, '')) === 0;
  const start = isZero(mean) ? '' : mean < 0 ? '−' : sign ? '+' : '';
  // 0 ± 0 is simply nothing, for example the work of trucks where there are none
  const hasMargin = margin !== null && margin !== undefined && !(isZero(mean) && isZero(margin));
  return `${start}${show(mean)}${hasMargin ? ` ± ${show(margin)}` : ''}`;
};

export const shareText = (pair) => `${formatNumber(pair, { factor: 100, digits: 1 })}%`;

// The main result in one sentence
export const headline = (run) => {
  const [first] = run.answers;
  const best = run.answers.reduce((one, other) =>
    other.table.served_share[0] > one.table.served_share[0] ? other : one);
  if (best === first) {
    return `${first.scenario.name}: ${shareText(first.table.served_share)} of people get a bike.`
      + (run.answers.length > 1 ? ' No other scenario does better.' : '');
  }
  const [gain, margin] = best.against_first.served_share;
  const more = `${formatNumber([gain, margin], { factor: 100, digits: 1 })} percentage points more than with “${first.scenario.name}”`;
  const certain = margin === null || Math.abs(gain) > margin;
  return `${best.scenario.name}: ${shareText(best.table.served_share)} of people get a bike, ${certain ? more : 'about as many as with “' + first.scenario.name + '”'}.`;
};
