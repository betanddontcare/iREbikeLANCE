// Settings that can be tried with several values. The page shows shares as percent, the backend wants plain numbers

const asPercent = { toBackend: value => value / 100, toPage: value => Math.round(value * 1000) / 10 };
const same = { toBackend: value => value, toPage: value => value };

export const SETTINGS = [
  { name: 'fleet.trucks', label: 'Number of trucks', values: [0, 1, 2, 3, 5, 8, 12], trucks: true, integer: true, ...same },
  { name: 'fleet.capacity', label: 'Capacity of a truck', values: [5, 10, 15, 20, 30], trucks: true, integer: true, ...same },
  { name: 'fleet.speed_kmh', label: 'Speed of trucks in km/h', values: [15, 20, 25, 30], trucks: true, ...same },
  { name: 'fleet.stop_minutes', label: 'Minutes for a stop', values: [2, 5, 10, 20], trucks: true, ...same },
  { name: 'bikes_scale', label: 'Bikes in the system in %', values: [70, 85, 100, 115, 130], ...asPercent },
  { name: 'demand_scale', label: 'People who want a bike in %', values: [80, 100, 120, 150], generated: true, ...asPercent }
];

// Numbers from a text such as '0, 1, 2.5', in order and without repetitions
export const parseValues = (text, setting) => {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  const values = parts.map(Number);
  if (!parts.length || values.some(value => !Number.isFinite(value) || value < 0)) {
    throw new Error('Write numbers with commas between them, for example 0, 2, 5');
  }
  if (setting.integer && values.some(value => !Number.isInteger(value))) throw new Error('This setting needs whole numbers');
  const unique = [...new Set(values)].sort((one, other) => one - other);
  if (unique.length < 2) throw new Error('Write at least two different values');
  if (unique.length > 30) throw new Error('Write at most 30 values');
  return unique;
};

// Quantiles of Student's t distribution for 95% confidence intervals, by the number of simulations minus one
const T_95 = [NaN, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13];

// Mean of several simulations and half of its 95% confidence interval (null for a single one)
export const meanAndMargin = (values) => {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  if (values.length < 2) return { mean, margin: null };
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1);
  return { mean, margin: (T_95[values.length - 1] ?? 1.96) * Math.sqrt(variance / values.length) };
};

// What each value gives in a day: trips at the given worth minus the costs of trucks. Every simulation is compared with
// the same one of another value (`reference`), because both met the same people
export const balances = (answers, tripValue, reference = 0) => {
  const worth = answers.map(({ runs }) => runs.served_a_day.map((trips, run) => trips * tripValue - runs.cost_a_day[run]));
  return worth.map(values => meanAndMargin(values.map((value, run) => value - worth[reference][run])));
};

// The value with the best balance, and others whose difference to it may be only luck
export const bestValue = (answers, tripValue) => {
  const results = balances(answers, tripValue);
  const best = results.reduce((top, { mean }, index) => mean > results[top].mean ? index : top, 0);
  const similar = balances(answers, tripValue, best)
    .map(({ mean, margin }, index) => index !== best && margin !== null && mean + margin >= 0 ? index : null)
    .filter(index => index !== null);
  return { best, similar };
};

// '2, 3 and 8'
export const listText = (items) => items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
