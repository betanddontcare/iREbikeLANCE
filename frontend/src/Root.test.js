import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import Root from './Root';
import { defaults } from './simulator/testData';

// The map needs a real browser; here it only says what it would show
jest.mock('./simulator/ReplayMap', () => {
  const { forwardRef, useImperativeHandle } = jest.requireActual('react');
  const drawn = [];
  const ReplayMap = forwardRef(({ label, isPlacing, onPlace, stations }, ref) => {
    useImperativeHandle(ref, () => ({ draw: (minute) => drawn.push([label, minute]) }), [label]);
    return (
      <div aria-label={label} role="group">
        {stations.length} stations
        {isPlacing && <button type="button" onClick={() => onPlace({ lat: 52.2300001, lon: 21.0100001 })}>a place on the map</button>}
      </div>
    );
  });
  return { __esModule: true, default: ReplayMap, createMapGroup: () => ({}), drawn };
});
const { drawn } = jest.requireMock('./simulator/ReplayMap');

const stations = ['Arkadia', 'Metro Młociny'].map((name, index) => ({ id: String(index), name, lat: 52.2 + index / 10, lon: 21, racks: 15 }));
const training = {
  approach: 'tours', reward: 'expected', algorithm: 'PPO', policy: 'scorer', steps: 500000, learning_rate: 0.0003, gamma: 0.98, n_envs: 8,
  seed: 1, fleet: null, goals: defaults.goals, periods: [['2023-05-15', '2023-09-10']], test_start: '2023-09-11', test_days: 7
};
const info = {
  name: 'Warsaw, Veturilo 2023', first_day: '2023-05-06', last_day: '2023-11-29', has_weather: true, has_relocations: true, known_bikes: true,
  currency: 'PLN', stations, scenario: defaults, training
};
const agent = (changes = {}) => ({
  id: 'tours', name: 'Tours', created: '2026-12-24T14:00:00', training: { ...training, steps: 300000 }, usable: true, status: 'done',
  steps: 300000, seconds: 800, tests: [
    { steps: 150000, agent: 0.842, planner: 0.843, rule: 0.759 }, { steps: 300000, agent: 0.844, planner: 0.843, rule: 0.759 }
  ], ...changes
});

const measures = ['served_share', 'served_a_day', 'empty_share', 'relocated_a_day', 'truck_km_a_day', 'cost_a_day'];
const makeAnswer = (scenario, share, index) => {
  const trips = share * 20000;
  const cost = scenario.strategy === 'none' ? 0 : scenario.fleet.trucks * 1500;
  const table = { served_share: [share, 0.003], served_a_day: [trips, 60], empty_share: [0.05, 0.001], relocated_a_day: [900, 5],
    truck_km_a_day: [500, 4], cost_a_day: [cost, 0], lost: [(20000 - trips) * scenario.days, 9] };
  const difference = Object.fromEntries(measures.map(name => [name, [table[name][0] / 4, table[name][1]]]));
  return {
    scenario, table, against_first: index ? { ...difference, cost_of_a_trip: [1.75, null] } : null,
    against_previous: index ? { ...difference, cost_of_a_trip: [2.5, null] } : null,
    by_clock: { requests: Array(24).fill(100), served: Array(24).fill(100 * share) },
    stations: { requests_a_day: [120, 40], served_a_day: [60, 30], empty_share: [0.2, 0.1], mean_bikes: [3, 6] },
    runs: { served_a_day: [trips - 50, trips + 50], cost_a_day: [cost, cost] }
  };
};
const replay = {
  date: '2023-06-12', frame_minutes: 10, bikes: Array(145).fill([3, 0]), depot: [52.2, 21], trucks: [],
  trips: { from: [0], to: [1], start: [100], end: [120] }, lost: { station: [1], minute: [200] },
  relocations: { start: [], end: [], from: [], to: [], bikes: [] }
};

let requests;
let backend; // what the backend answers: may be changed in a test

beforeEach(() => {
  requests = [];
  drawn.length = 0;
  window.localStorage.clear();
  window.location.hash = '';
  window.scrollTo = jest.fn();
  backend = { info, agents: [agent()], own: [], state: 'done', polls: 0 };
  global.fetch = jest.fn(async (url, options = {}) => {
    const path = url.replace(/^.*\/api\//, '');
    const method = options.method ?? 'GET';
    const body = options.body && JSON.parse(options.body);
    requests.push({ path, method, body });
    const reply = (data, status = 200) => ({ ok: status < 400, status, json: async () => data, blob: async () => new Blob(['zip']) });
    if (path === 'simulator/info') return backend.info ? reply(backend.info) : Promise.reject(new TypeError('Failed to fetch'));
    if (path === 'simulator/strategies') {
      return reply({ built_in: ['none', 'operator', 'random', 'rule', 'planner', 'agent'], own: backend.own, agents: backend.agents });
    }
    if (path === 'simulator/runs' && method === 'POST') {
      if (backend.refusal) return reply({ error: backend.refusal }, 400);
      backend.request = body;
      return reply({ id: 'run1' }, 202);
    }
    if (path.startsWith('simulator/runs/run1/replay')) return reply(replay);
    if (path === 'simulator/runs/run1/report') return reply({});
    if (path === 'simulator/runs/run1' && method === 'DELETE') {
      backend.state = 'cancelled';
      return reply({ id: 'run1' });
    }
    if (path === 'simulator/runs/run1') {
      const { setting, values, repeats } = backend.request;
      const scenarios = backend.request.scenarios
        ?? values.map(value => ({ ...backend.request.scenario, name: `${setting} = ${value}`, fleet: { ...backend.request.scenario.fleet, trucks: value } }));
      const run = { id: 'run1', created: '2026-12-24T15:00:00', status: backend.state, done: 3, total: 10, error: backend.error ?? null, repeats, setting, values };
      return reply(backend.state !== 'done' ? run : {
        ...run, records: { served_share: 0.72, rentals_a_day: 14000, empty_share: 0.055, relocated_a_day: 900 },
        answers: scenarios.map((scenario, index) => makeAnswer(scenario, 0.62 + 0.1 * Math.min(2, index), index))
      });
    }
    if (path === 'simulator/agents' && method === 'POST') return reply({ id: 'my_agent' }, 202);
    if (path.startsWith('simulator/agents/')) return reply({});
    throw new Error(`Unexpected address: ${path}`);
  });
});

const open = async () => {
  render(<Root />);
  await screen.findByRole('button', { name: 'Simulate' });
};
const simulate = async () => {
  fireEvent.click(screen.getByRole('button', { name: 'Simulate' }));
  await screen.findByRole('button', { name: 'Play the day' });
};

test('two scenarios are simulated and compared', async () => {
  await open();
  expect(screen.getByText('Warsaw, Veturilo 2023')).toBeInTheDocument();
  expect(screen.getByRole('group', { name: /Map of Warsaw/ })).toHaveTextContent('2 stations');
  await simulate();
  const { body } = requests.find(request => request.method === 'POST');
  expect(body.repeats).toBe(5);
  expect(body.scenarios.map(({ name, strategy }) => [name, strategy])).toEqual([['No trucks', 'none'], ['Planner, 5 trucks', 'planner']]);

  expect(screen.getByRole('heading', { level: 2 }))
    .toHaveTextContent('Planner, 5 trucks: 72.0 ± 0.3% of people get a bike, 18.0 ± 0.3 percentage points more than with “No trucks”.');
  expect(screen.getByRole('group', { name: 'Map: No trucks' })).toBeInTheDocument();
  expect(screen.getByRole('group', { name: 'Map: Planner, 5 trucks' })).toBeInTheDocument();
  const table = within(screen.getByRole('region', { name: 'Results' }));
  expect(table.getByText('What really happened on these days')).toBeInTheDocument();
  expect(table.getByText('1.75 PLN')).toBeInTheDocument();
});

test('both maps follow the clock', async () => {
  await open();
  await simulate();
  const clock = screen.getByRole('slider', { name: 'Time of the day' });
  await waitFor(() => expect(screen.getAllByText('found no bike')).toHaveLength(2));
  expect(clock).toHaveAttribute('aria-valuetext', '08:00');
  fireEvent.keyDown(clock, { key: 'ArrowRight' });
  expect(clock).toHaveAttribute('aria-valuetext', '08:10');
  expect(drawn.slice(-2)).toEqual([['Map: No trucks', 490], ['Map: Planner, 5 trucks', 490]]);
  fireEvent.keyDown(clock, { key: 'Home' });
  expect(clock).toHaveAttribute('aria-valuetext', '00:00');

  fireEvent.change(screen.getByLabelText('Day'), { target: { value: '1' } });
  await waitFor(() => expect(requests.filter(({ path }) => path.endsWith('day=1'))).toHaveLength(2));
  fireEvent.change(screen.getByLabelText('Scenario on the second map'), { target: { value: '' } });
  expect(screen.queryByRole('group', { name: 'Map: Planner, 5 trucks' })).not.toBeInTheDocument();
});

test('a changed scenario is sent with the changes and named after them', async () => {
  await open();
  fireEvent.change(screen.getByLabelText(/^Trucks/), { target: { value: '8' } });
  fireEvent.change(screen.getByLabelText(/People who want a bike/), { target: { value: '120' } });
  fireEvent.change(screen.getByLabelText(/More rain/), { target: { value: '0.5' } });
  fireEvent.change(screen.getByLabelText('Close a station'), { target: { value: 'Arkadia' } });
  fireEvent.click(screen.getByLabelText(/Bikes may also stand next to full racks/));
  fireEvent.click(screen.getByRole('button', { name: 'Add a station on the map' }));
  fireEvent.click(screen.getByRole('button', { name: 'a place on the map' }));
  fireEvent.change(screen.getByLabelText(/^Demand/), { target: { value: '150' } });
  await simulate();
  const [, scenario] = requests.find(request => request.method === 'POST').body.scenarios;
  expect(scenario).toMatchObject({
    name: 'Planner, 8 trucks, demand +20%, rain +0.5 mm/h, bikes only in racks, 1 station closed, 1 new station', demand_scale: 1.2,
    weather: { like: null, temperature: 0, rain: 0.5 }, closed: ['Arkadia'], rack_limit: 1,
    added: [{ name: 'New station 1', lat: 52.23, lon: 21.01, racks: 15, bikes: 5, demand: 1.5 }]
  });
  expect(scenario.fleet.trucks).toBe(8);

  // Results of old settings are marked
  expect(screen.queryByText(/have changed since these results/)).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Remove Arkadia' }));
  expect(screen.getByText(/have changed since these results/)).toBeInTheDocument();
});

test('scenarios can be copied, removed and opened from a file, and stay for the next visit', async () => {
  await open();
  fireEvent.click(screen.getByRole('button', { name: 'Copy scenario B' }));
  fireEvent.click(screen.getByRole('button', { name: 'Remove scenario A' }));
  fireEvent.change(screen.getByLabelText('Who moves bikes', { exact: false }), { target: { value: 'rule' } });
  expect(screen.getAllByText(/, 5 trucks$/).map(name => name.textContent)).toEqual(['Planner, 5 trucks', 'Simple rule, 5 trucks']);

  const file = new File([JSON.stringify([{ name: 'From a file', days: 3, fleet: { trucks: 2 } }])], 'scenarios.json');
  file.text = async () => JSON.stringify([{ name: 'From a file', days: 3, fleet: { trucks: 2 } }]);
  await act(async () => { fireEvent.change(screen.getByLabelText('File with scenarios'), { target: { files: [file] } }); });
  expect(screen.getByRole('button', { name: /From a file/ })).toBeInTheDocument();
  expect(screen.getByLabelText('Days')).toHaveValue(3);

  const wrong = new File(['?'], 'wrong.json');
  wrong.text = async () => '?';
  await act(async () => { fireEvent.change(screen.getByLabelText('File with scenarios'), { target: { files: [wrong] } }); });
  expect(screen.getByRole('alert')).toHaveTextContent('not a JSON file');

  document.body.innerHTML = '';
  await open();
  expect(screen.getByRole('button', { name: /From a file/ })).toBeInTheDocument();
});

test('a simulation can be stopped, and a refusal is explained', async () => {
  backend.state = 'running';
  await open();
  fireEvent.click(screen.getByRole('button', { name: 'Simulate' }));
  expect(await screen.findByText('3 of 10 simulations are ready')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Stop' }));
  expect(await screen.findByRole('button', { name: 'Simulate' })).toBeInTheDocument();
  expect(requests).toContainEqual({ path: 'simulator/runs/run1', method: 'DELETE', body: undefined });

  backend.refusal = 'The data cover 2023-05-06 - 2023-11-29';
  fireEvent.click(screen.getByRole('button', { name: 'Simulate' }));
  expect(await screen.findByRole('alert')).toHaveTextContent('The data cover 2023-05-06');
});

test('sweep: how many trucks pay off', async () => {
  window.location.hash = '/sweep';
  render(<Root />);
  const button = await screen.findByRole('button', { name: 'Try all values' });
  fireEvent.change(screen.getByLabelText('Values'), { target: { value: 'two' } });
  fireEvent.click(button);
  expect(screen.getByRole('alert')).toHaveTextContent('Write numbers');
  fireEvent.change(screen.getByLabelText('Values'), { target: { value: '0, 2, 5' } });
  fireEvent.click(button);
  expect(await screen.findByRole('heading', { name: 'When a trip is worth 5 PLN, the best choice is 5 trucks.' })).toBeInTheDocument();
  expect(requests.find(request => request.method === 'POST').body)
    .toMatchObject({ setting: 'fleet.trucks', values: [0, 2, 5], scenario: { strategy: 'planner' } });
  // 2 trucks: 2,000 more trips for 3,000 PLN; 5 trucks: 4,000 more trips for 7,500 PLN
  expect(screen.getByRole('row', { name: /^2 / })).toHaveTextContent('7,000 PLN');
  fireEvent.change(screen.getByLabelText(/Value of one trip/), { target: { value: '2' } });
  expect(screen.getByRole('heading', { name: 'When a trip is worth 2 PLN, the best choice is 2 trucks.' })).toBeInTheDocument();
});

describe('agents', () => {
  beforeEach(() => { window.location.hash = '/agents'; });

  test('results of the training and use in a scenario', async () => {
    render(<Root />);
    expect(await screen.findByText(/On 7 days from 2023-09-11, which it has not seen, the agent serves/)).toHaveTextContent('84.4%');
    fireEvent.click(screen.getByRole('button', { name: 'Use in a scenario' }));
    expect(await screen.findByRole('button', { name: /Tours, 5 trucks/ })).toBeInTheDocument();
    await simulate();
    expect(requests.find(request => request.path === 'simulator/runs').body.scenarios[2]).toMatchObject({ strategy: 'agent', agent: 'tours' });
  });

  test('a new training with chosen settings', async () => {
    render(<Root />);
    fireEvent.change(await screen.findByLabelText('Algorithm'), { target: { value: 'DQN' } });
    expect(screen.getByLabelText('Network')).toHaveValue('mlp');
    fireEvent.change(screen.getByLabelText(/What it chooses from/), { target: { value: 'stations' } });
    expect(screen.getByLabelText('Algorithm')).toHaveValue('PPO');
    fireEvent.click(screen.getByLabelText(/Learn with many different fleets/));
    fireEvent.change(screen.getByLabelText(/^Trucks/), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText('Learns to'), { target: { value: '2023-08-31' } });
    fireEvent.click(screen.getByRole('button', { name: 'Start the training' }));
    await waitFor(() => expect(requests.find(request => request.path === 'simulator/agents')).toBeTruthy());
    const { body } = requests.find(request => request.path === 'simulator/agents');
    expect(body).toMatchObject({
      name: 'My agent', training: { approach: 'stations', algorithm: 'PPO', policy: 'scorer', periods: [['2023-05-15', '2023-08-31']] }
    });
    expect(body.training.fleet.trucks).toBe(3);
  });

  test('a working training shows its progress and can be stopped', async () => {
    backend.agents = [agent({ status: 'training', usable: false, steps: 75000, tests: [] })];
    render(<Root />);
    expect(await screen.findByText('Learning: 75k of 300k decisions')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Another agent is learning' })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Stop the training' }));
    await waitFor(() => expect(requests).toContainEqual({ path: 'simulator/agents/tours/stop', method: 'POST', body: {} }));
  });
});

test('a backend that does not answer', async () => {
  backend.info = null;
  render(<Root />);
  expect(await screen.findByRole('heading', { name: 'The backend does not answer' })).toBeInTheDocument();
  backend.info = info;
  fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  expect(await screen.findByRole('button', { name: 'Simulate' })).toBeInTheDocument();
});
