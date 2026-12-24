import {
  changesOf, formatNumber, fromBackend, headline, nameOf, newScenario, strategyOptions, strategyValue, toBackend, withStrategy
} from './scenarios';
import { defaults } from './testData';

const strategies = {
  built_in: ['none', 'operator', 'random', 'rule', 'planner', 'agent'],
  own: [{ id: 'mine', name: 'Mine', description: 'My rules.' }, { id: 'broken', name: 'broken', error: 'SyntaxError in line 3' }],
  agents: [
    { id: 'tours', name: 'Tours', usable: true, steps: 300000, training: { algorithm: 'PPO' } },
    { id: 'young', name: 'Young', usable: false, steps: 0, training: { algorithm: 'PPO' } }
  ]
};
const common = { start: '2023-07-01', days: 7, demand: 'generated', repeats: 5 };

describe('names', () => {
  test('follow from the settings until the user gives another one', () => {
    const scenario = newScenario(defaults);
    expect(nameOf(scenario, strategies)).toBe('Planner, 5 trucks');
    expect(nameOf({ ...scenario, fleet: { ...scenario.fleet, trucks: 1 } }, strategies)).toBe('Planner, 1 truck');
    expect(nameOf({ ...scenario, strategy: 'none' }, strategies)).toBe('No trucks');
    expect(nameOf(withStrategy(scenario, 'agent:tours'), strategies)).toBe('Tours, 5 trucks');
    expect(nameOf({ ...scenario, name: 'Night shift' }, strategies)).toBe('Night shift');
  });

  test('say what is different from the recorded system', () => {
    expect(changesOf({
      ...defaults, demand_scale: 1.2, bikes_scale: 0.855, weather: { like: null, temperature: -5, rain: 1.5 }, rack_limit: 1,
      closed: ['Arkadia'], added: [{}, {}], events: [{}]
    })).toEqual([
      'demand +20%', 'bikes −14.5%', '−5 °C', 'rain +1.5 mm/h', 'bikes only in racks', '1 station closed', '2 new stations', '1 event'
    ]);
    expect(changesOf(defaults)).toEqual([]);
    const racksOnly = { ...defaults, rack_limit: 1 };
    expect(changesOf(racksOnly, racksOnly)).toEqual([]);
    expect(changesOf(defaults, racksOnly)).toEqual(['bikes also next to racks']);
  });
});

describe('strategies', () => {
  test('are listed in groups; agents without a network are left out and broken files cannot be chosen', () => {
    const options = strategyOptions(strategies);
    expect(options.map(option => option.value)).toEqual(['none', 'operator', 'random', 'rule', 'planner', 'agent:tours', 'mine', 'broken']);
    expect(options[7]).toMatchObject({ disabled: true, text: 'SyntaxError in line 3' });
  });

  test('chosen and read back', () => {
    const scenario = withStrategy(defaults, 'agent:tours');
    expect(scenario).toMatchObject({ strategy: 'agent', agent: 'tours' });
    expect(strategyValue(scenario)).toBe('agent:tours');
    expect(withStrategy(scenario, 'rule')).toMatchObject({ strategy: 'rule', agent: null });
  });
});

describe('exchange with the backend', () => {
  test('a scenario gets its name and the common days, and loses what only the page needs', () => {
    const sent = toBackend(newScenario(defaults, { demand_scale: 1.2 }), common, strategies);
    expect(sent).toMatchObject({ name: 'Planner, 5 trucks, demand +20%', start: '2023-07-01', days: 7, demand_scale: 1.2 });
    expect(sent).not.toHaveProperty('id');
  });

  test('recorded trips are sent without changes that they do not allow', () => {
    const scenario = newScenario(defaults, { demand_scale: 1.2, weather: { rain: 1 }, added: [{}], events: [{}], closed: ['Arkadia'] });
    expect(toBackend(scenario, { ...common, demand: 'recorded' }, strategies))
      .toMatchObject({ demand: 'recorded', demand_scale: 1, weather: null, added: [], events: [], closed: ['Arkadia'] });
  });

  test('a scenario from a file is completed with default settings', () => {
    const scenario = fromBackend({ name: 'Old', fleet: { trucks: 2 } }, defaults);
    expect(scenario).toMatchObject({ name: 'Old', strategy: 'planner', fleet: { trucks: 2, capacity: 20 } });
    expect(() => fromBackend({ trucks: 2 }, defaults)).toThrow('Unknown settings in the file: trucks');
    expect(() => fromBackend([1], defaults)).toThrow('This file has no scenario');
  });
});

test('numbers with margins', () => {
  expect(formatNumber([0.8437, 0.0031], { factor: 100, digits: 1 })).toBe('84.4 ± 0.3');
  expect(formatNumber([-1234.5, null])).toBe('−1,235');
  expect(formatNumber([1234.4, 12], { sign: true })).toBe('+1,234 ± 12');
  expect(formatNumber([-0.0001, null], { digits: 1, sign: true })).toBe('0.0');
  expect(formatNumber([0, 0])).toBe('0');
  expect(formatNumber([0, 5])).toBe('0 ± 5');
  expect(formatNumber([null, null])).toBe('–');
  expect(formatNumber(undefined)).toBe('–');
});

describe('the main result in one sentence', () => {
  const answer = (name, share, difference) => ({
    scenario: { name }, table: { served_share: [share, 0.003] }, against_first: difference && { served_share: difference }
  });

  test('compares the best scenario with the first one', () => {
    expect(headline({ answers: [answer('No trucks', 0.62), answer('Rule', 0.76, [0.14, 0.01]), answer('Planner', 0.845, [0.225, 0.004])] }))
      .toBe('Planner: 84.5 ± 0.3% of people get a bike, 22.5 ± 0.4 percentage points more than with “No trucks”.');
  });

  test('does not call luck a difference', () => {
    expect(headline({ answers: [answer('A', 0.8), answer('B', 0.801, [0.001, 0.004])] })).toContain('about as many as with “A”');
  });

  test('says when nothing is better than the first scenario', () => {
    expect(headline({ answers: [answer('Planner', 0.84), answer('Rule', 0.76, [-0.08, 0.01])] }))
      .toBe('Planner: 84.0 ± 0.3% of people get a bike. No other scenario does better.');
    expect(headline({ answers: [answer('Planner', 0.84)] })).toBe('Planner: 84.0 ± 0.3% of people get a bike.');
  });
});
