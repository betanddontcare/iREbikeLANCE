import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';

const idleStatus = {
  isTraining: false, status: 'idle', error: null, progress: 0, results: null,
  logs: [], metrics: {}, training_metrics: {}, has_valid_metrics: false
};

let trainingStatus;
let requests;

// Stand-in for the backend: answers by address and remembers what was sent
const mockBackend = (url, options = {}) => {
  const path = url.replace(/^.*\/api\//, '').replace(/\?.*$/, '');
  requests.push({ path, url, body: options.body && JSON.parse(options.body) });
  const answers = {
    data_info: { static_data_loaded: true, loading_in_progress: false, load_errors: [], stations_count: 1 },
    available_timestamps: [{ timestamp: '2023-11-16 09:02:00' }],
    weather: [{ timestamp: '2023-11-16 09:00:00', temperature: 4.2, condition: 'Partly cloudy', wind_speed: 7.2 }],
    stations: { stations: [], requested_timestamp: '', loaded_timestamp: '2023-11-16 09:02:00' },
    'training/status': trainingStatus,
    train: { message: 'Training started' },
    'training/compare_models': {
      comparison: {
        baseline: { name: 'Baseline (Random)', success_rate: 50, avg_reward: -9, total_relocations: 9, avg_distance: 4, decisions: [] },
        user: { name: 'Your Trained Model', success_rate: 70, avg_reward: -5, total_relocations: 5, avg_distance: 3, decisions: [] }
      },
      test_configuration: { start_date: '2023-11-16', end_date: '2023-11-20', days: 5 }
    }
  };
  return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(answers[path]) });
};

const openApp = async (status = idleStatus) => {
  trainingStatus = status;
  render(<App />);
  await screen.findByText('Reward Function Configuration');
  await waitFor(() => expect(requests.some(r => r.path === 'training/status')).toBe(true));
};

const nextPoll = () => act(async () => { jest.advanceTimersByTime(2000); });

beforeEach(() => {
  jest.useFakeTimers();
  requests = [];
  global.fetch = jest.fn(mockBackend);
  window.alert = jest.fn();
  jest.spyOn(console, 'log').mockImplementation(() => {});
});

afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
});

test('a negative weight can be typed key by key without losing the field', async () => {
  await openApp();
  const input = screen.getByDisplayValue('-1.5'); // Trip Failure Penalty

  act(() => input.focus());
  fireEvent.change(input, { target: { value: '' } }); // the text is deleted before typing a new one
  fireEvent.change(input, { target: { value: '-2' } });
  fireEvent.change(input, { target: { value: '-2.5' } });

  expect(screen.getByDisplayValue('-2.5')).toBe(input);
  expect(input).toHaveFocus();
  expect(screen.getByText(/Main penalty: 2.500/)).toBeInTheDocument();
});

test('a field left empty returns to its last value', async () => {
  await openApp();
  const input = screen.getByDisplayValue('100'); // Number of Stations

  fireEvent.change(input, { target: { value: '' } });
  expect(input).toHaveDisplayValue('');
  expect(screen.getByText(/100 stations will be analyzed/)).toBeInTheDocument();

  fireEvent.blur(input);
  expect(input).toHaveDisplayValue('100');
});

test('weather is requested for the selected time only', async () => {
  await openApp();

  expect(await screen.findByText('4.2°C')).toBeInTheDocument();
  expect(screen.getByText('7.2 km/h')).toBeInTheDocument();
  expect(requests.find(r => r.path === 'weather').url).toContain(encodeURIComponent('2023-11-16 09:00:00'));
});

test('a failed training shows its reason and keeps the console', async () => {
  await openApp();
  trainingStatus = { ...idleStatus, isTraining: true, status: 'training', progress: 10, logs: ['loading data'] };
  fireEvent.click(screen.getByText('Start Training with Custom Rewards'));
  await nextPoll();
  expect(await screen.findByText(/loading data/)).toBeInTheDocument();

  trainingStatus = {
    ...idleStatus, status: 'failed', error: 'Out of memory', progress: 10, logs: ['loading data', 'ERROR: Out of memory']
  };
  await nextPoll();

  expect(await screen.findByText('Training failed:')).toBeInTheDocument();
  expect(screen.getByText(/ERROR: Out of memory/)).toBeInTheDocument();
  expect(screen.getByText('Start Training with Custom Rewards')).toBeInTheDocument();
});

test('a running training is back after opening the page again; its log is in order and can be cleared', async () => {
  const lines = Array.from({ length: 150 }, (_, i) => `line ${i + 1};`);
  await openApp({ ...idleStatus, isTraining: true, status: 'training', progress: 42, logs: lines });
  const shownLines = () => screen.queryAllByText(/line \d+;/).map(e => Number(e.textContent.match(/line (\d+);/)[1]));

  expect(await screen.findByText(/Training\.\.\. 42%/)).toBeInTheDocument();
  const newestFirst = Array.from({ length: 100 }, (_, i) => 150 - i);
  expect(shownLines()).toEqual(newestFirst);
  await nextPoll();
  expect(shownLines()).toEqual(newestFirst);

  fireEvent.click(screen.getByTitle('Clear logs'));
  expect(shownLines()).toEqual([]);
  trainingStatus = { ...trainingStatus, logs: [...lines, 'line 151;'] };
  await nextPoll();
  expect(shownLines()).toEqual([151]);
});

test('the comparison uses the dates from the Testing Period fields', async () => {
  await openApp({ ...idleStatus, status: 'completed', progress: 100, results: { model_path: 'final_model.zip', success_rate: 70 } });
  fireEvent.change(screen.getByDisplayValue('2023-11-22'), { target: { value: '2023-11-20' } });

  fireEvent.click(await screen.findByText('Compare vs Baseline'));

  expect(await screen.findByText(/2023-11-16 to 2023-11-20, days tested: 5/)).toBeInTheDocument();
  expect(requests.find(r => r.path === 'training/compare_models').body).toEqual({
    testPeriod: { start: '2023-11-16', end: '2023-11-20' }
  });
});

test('a backend that stops answering is reported', async () => {
  await openApp({ ...idleStatus, isTraining: true, status: 'training', progress: 5, logs: [] });
  await screen.findByText(/Training\.\.\. 5%/);
  jest.spyOn(console, 'error').mockImplementation(() => {});

  global.fetch.mockImplementation(() => Promise.reject(new Error('connection refused')));
  await nextPoll();
  await nextPoll();
  expect(screen.queryByText(/No answer from the backend/)).not.toBeInTheDocument();
  await nextPoll();
  expect(screen.getByText(/No answer from the backend/)).toBeInTheDocument();
});
