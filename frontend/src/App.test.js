import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import App from './App';

const idleStatus = {
  isTraining: false, status: 'idle', error: null, progress: 0, results: null,
  logs: [], metrics: {}, training_metrics: {}, has_valid_metrics: false
};

const article = {
  action_space: 'all', n_candidates: 10, reward_mode: 'configured', algorithm: 'PPO', learning_rate: 0.0003,
  gamma: 0.99, n_envs: 1, rollout_steps: 2048, batch_size: 64, use_weather: true, use_forecast: true
};
const candidates = {
  ...article, action_space: 'candidates', reward_mode: 'gain', gamma: 0.9, n_envs: 8, rollout_steps: 8192, batch_size: 512
};
const optimalWeights = { step_penalty: -0.003, trip_failure_penalty: -1.5 };

const dataInfo = {
  static_data_loaded: true, loading_in_progress: false, load_errors: [], stations_count: 1,
  optimal_config: { num_stations: 100, reward_weights: optimalWeights },
  approach_presets: {
    article: { name: 'Article', description: 'The method from the article.', steps: 100000, settings: article },
    candidates: { name: 'Candidate stations', description: 'The most promising ones.', steps: 500000, settings: candidates }
  }
};

const completedStatus = {
  ...idleStatus, status: 'completed', progress: 100,
  results: {
    run: 'training_run_1', model_path: 'final_model.zip', success_rate: 73.5, avg_evaluation_reward: 5.2,
    std_evaluation_reward: 21, total_relocations: 83, training_time_seconds: 210, total_timesteps_run: 100000,
    num_eval_episodes: 10, approach: article, reward_weights_used: optimalWeights
  }
};

const strategy = (name, successRate, bikes = 0, decisions = []) => ({
  name, description: '', success_rate: successRate, avg_reward: -9, avg_relocations_per_episode: bikes,
  moves_per_episode: bikes / 2, avg_distance: 4, decisions
});
const comparisonWith = (agentSuccess) => ({
  no_moves: strategy('No Moves', 65.2),
  baseline: strategy('Baseline (Random)', 61.8, 163),
  rule: strategy('Simple Rule', 72.6, 105),
  rule_forecast: strategy('Simple Rule + Forecast', 74, 129),
  user: strategy('Your Trained Model', agentSuccess, 88, [
    { from_station: '1', to_station: '999', bikes_moved: 5, distance: 1.25, efficiency: 'Trained' }
  ])
});

const savedRun = (id, successRate, changes = {}) => ({
  id, created: '2026-12-24T09:15:00',
  setup: {
    stations: 100, approach: article, reward_weights: optimalWeights, total_timesteps: 100000, seed: 42,
    max_bikes_users: null, start_date: '2023-05-15', end_date: '2023-11-15', ...changes
  },
  results: { success_rate: 73.5, avg_reward: 5, bikes_per_day: 83, training_time_seconds: 210 },
  tests: successRate === null ? {} : {
    '2023-11-16 to 2023-11-22': {
      days: 7, strategies: { user: { success_rate: successRate, bikes_per_day: 41 }, no_moves: { success_rate: 65.2 } }
    }
  }
});

let trainingStatus;
let savedRuns;
let agentSuccess;
let requests;

// Stand-in for the backend: answers by address and remembers what was sent
const mockBackend = (url, options = {}) => {
  const path = url.replace(/^.*\/api\//, '').replace(/\?.*$/, '');
  const body = options.body && JSON.parse(options.body);
  requests.push({ path, url, body });
  const answers = {
    data_info: dataInfo,
    available_timestamps: [{ timestamp: '2023-11-16 09:02:00' }],
    weather: [{ timestamp: '2023-11-16 09:00:00', temperature: 4.2, condition: 'Partly cloudy', wind_speed: 7.2 }],
    stations: {
      stations: [{ id: '1', name: 'Metro Młociny', bikes: 5, capacity: 10 }],
      requested_timestamp: '', loaded_timestamp: '2023-11-16 09:02:00'
    },
    'training/status': trainingStatus,
    'training/runs': { runs: savedRuns },
    train: { message: 'Training started' },
    'training/compare_models': body && {
      comparison: comparisonWith(agentSuccess),
      test_configuration: { start_date: body.testPeriod?.start, end_date: body.testPeriod?.end, days: 5, n_stations: 100 }
    }
  };
  return Promise.resolve({
    ok: true, status: 200, json: () => Promise.resolve(answers[path]), blob: () => Promise.resolve(new Blob())
  });
};
const requestsTo = (path) => requests.filter(r => r.path === path);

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
  savedRuns = [];
  agentSuccess = 63.5;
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
  expect(screen.getByText(/Main penalty: 2.500 \(trip failure penalty\)/)).toBeInTheDocument();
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
  await openApp(completedStatus);
  fireEvent.change(screen.getByDisplayValue('2023-11-22'), { target: { value: '2023-11-20' } });

  fireEvent.click(await screen.findByText('Compare vs Baseline'));

  expect(await screen.findByText(/2023-11-16 to 2023-11-20, days tested: 5/)).toBeInTheDocument();
  expect(requestsTo('training/compare_models')[0].body).toEqual({
    run: 'training_run_1', testPeriod: { start: '2023-11-16', end: '2023-11-20' }
  });
});

test.each([
  [63.5, /The agent does not help/, 'Simple Rule + Forecast'],
  [72.9, /The agent helps the users, but a simple rule serves more trips/, 'Simple Rule + Forecast'],
  [75.1, /The agent found a better strategy than the simple rules/, 'Your Trained Model']
])('the comparison says plainly what a success rate of %s%% means', async (successRate, verdict, best) => {
  agentSuccess = successRate;
  await openApp(completedStatus);
  fireEvent.click(await screen.findByText('Compare vs Baseline'));

  expect(await screen.findByText(verdict)).toBeInTheDocument();
  const rows = screen.getAllByRole('row').map(row => within(row).queryAllByRole('cell').map(cell => cell.textContent));
  const strategies = rows.filter(cells => cells.length === 6);
  expect(strategies.map(cells => cells[0])).toEqual([
    'No Moves', 'Baseline (Random)', 'Simple Rule', 'Simple Rule + Forecast', 'Your Trained Model'
  ]);
  expect(strategies.filter(cells => cells[1].includes('BEST')).map(cells => cells[0])).toEqual([best]);
  // Stations have names; one that is not on the map keeps its number
  expect(screen.getByText('Metro Młociny → 999')).toBeInTheDocument();
});

test('the training gets the selected approach', async () => {
  await openApp();
  expect(await screen.findByText('Learning Approach')).toBeInTheDocument();
  const started = async () => {
    fireEvent.click(screen.getByText(/Start Training with Custom Rewards/));
    await screen.findByText(/Training started/);
    const { approach, steps } = requestsTo('train')[0].body;
    return { approach, steps };
  };

  fireEvent.click(screen.getByText('Candidate stations'));
  expect(screen.getByLabelText(/Number of Candidates/)).toHaveDisplayValue('10');
  fireEvent.change(screen.getByLabelText(/Discount Factor/), { target: { value: '0.95' } });
  fireEvent.click(screen.getByLabelText('Weather'));
  expect(screen.getByText('Your own combination of settings.')).toBeInTheDocument();

  expect(await started()).toEqual({ steps: 500000, approach: { ...candidates, gamma: 0.95, use_weather: false } });
});

test('the approach from the article is the default one', async () => {
  await openApp();
  expect(await screen.findByText('The method from the article.')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Article' })).toHaveAttribute('aria-pressed', 'true');

  fireEvent.click(screen.getByText('Candidate stations'));
  fireEvent.click(screen.getByText('Article'));
  fireEvent.click(screen.getByText(/Start Training with Custom Rewards/));
  await screen.findByText(/Training started/);
  expect(requestsTo('train')[0].body).toMatchObject({ steps: 100000, approach: article });
});

test('changing the algorithm brings settings that suit it', async () => {
  await openApp();
  fireEvent.change(await screen.findByLabelText('Algorithm'), { target: { value: 'A2C' } });
  expect(screen.getByLabelText(/Steps per Update/)).toHaveDisplayValue('5');
  expect(screen.queryByLabelText(/Batch Size/)).not.toBeInTheDocument();
  fireEvent.change(screen.getByLabelText(/Running side by side/), { target: { value: '4' } });
  expect(screen.getByLabelText(/Steps per Update/)).toHaveDisplayValue('20');

  fireEvent.change(screen.getByLabelText('Algorithm'), { target: { value: 'PPO' } });
  expect(screen.getByLabelText(/Steps per Update/)).toHaveDisplayValue('2048');
  expect(screen.getByLabelText(/Batch Size/)).toHaveDisplayValue('64');
});

test('charts grow during the training and show the level without any moves', async () => {
  const chartsAfter = (...steps) => ({
    ...idleStatus, isTraining: true, status: 'training', has_valid_metrics: true,
    training_metrics: {
      timesteps: steps, trip_success_rate: steps.map(step => 70 + step / 5000), rewards: steps.map(() => -4),
      bikes_moved: steps.map(() => 80), distribution_error: steps.map(() => 0.1),
      references: { trip_success_rate: 74.7, rewards: 8.4, bikes_moved: 0, distribution_error: 0.12 }
    }
  });
  await openApp(chartsAfter(5000));
  expect(await screen.findByLabelText('Trip Success Rate: 71.0% at step 5,000, 71.0% at step 5,000')).toBeInTheDocument();
  expect(screen.getByText('No moves 74.7%')).toBeInTheDocument();

  trainingStatus = chartsAfter(5000, 10000);
  await nextPoll();
  const chart = screen.getByLabelText('Trip Success Rate: 71.0% at step 5,000, 72.0% at step 10,000');

  // The same values are available with the keyboard
  fireEvent.focus(chart);
  expect(screen.getByText('at step 10,000')).toBeInTheDocument();
  fireEvent.keyDown(chart, { key: 'ArrowLeft' });
  expect(screen.getByText('at step 5,000')).toBeInTheDocument();
});

test('finished trainings are listed with their results in the test', async () => {
  savedRuns = [
    savedRun('b', 72.9, { approach: candidates, total_timesteps: 500000 }),
    savedRun('a', 63.5, { reward_weights: { ...optimalWeights, trip_failure_penalty: -3 } })
  ];
  await openApp();

  const rowOf = async (name) => (await screen.findAllByRole('row')).find(row => within(row).queryByText(name));
  expect(await screen.findByText('Experiments')).toBeInTheDocument();
  const better = await rowOf('Candidate stations');
  expect(better).toHaveTextContent('500,000 steps, 100 stations, seed 42');
  expect(better).toHaveTextContent('optimal weights');
  expect(better).toHaveTextContent('BEST72.9%');
  expect(better).toHaveTextContent('+7.7 pp');
  const worse = await rowOf('Article');
  expect(worse).toHaveTextContent('trip failure penalty -3');
  expect(worse).toHaveTextContent('-1.7 pp');
  expect(worse).not.toHaveTextContent('BEST');
  expect(screen.getByText('All Tested')).toBeDisabled();
});

test('trainings without results for the testing period can be tested together', async () => {
  savedRuns = [savedRun('c', null), savedRun('b', 72.9), savedRun('a', null)];
  await openApp();
  fireEvent.click(await screen.findByText('Test 2 Not Tested'));
  savedRuns = [savedRun('c', 64.1), savedRun('b', 72.9), savedRun('a', 63.5)];

  expect(await screen.findByText('All Tested')).toBeInTheDocument();
  expect(requestsTo('training/compare_models').map(r => r.body)).toEqual(['c', 'a'].map(run => ({
    run, testPeriod: { start: '2023-11-16', end: '2023-11-22' }
  })));
  expect(screen.getByText('64.1%')).toBeInTheDocument();
});

test('a trained agent is downloaded with everything needed to use it', async () => {
  window.URL.createObjectURL = jest.fn(() => 'blob:agent');
  window.URL.revokeObjectURL = jest.fn();
  const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
  await openApp(completedStatus);

  fireEvent.click(await screen.findByText('Download Model'));
  await waitFor(() => expect(click).toHaveBeenCalled());
  expect(requestsTo('model/download')[0].url).toContain('run=training_run_1');
  expect(click.mock.instances[0].download).toBe('training_run_1.zip');
});

test('details of the last training show how it was made', async () => {
  await openApp(completedStatus);
  expect(screen.queryByText(/10 days of the training period/)).not.toBeInTheDocument();
  fireEvent.click(await screen.findByText(/Show Details/));
  expect(screen.getByText(/10 days of the training period, reward 5.2 ± 21.0 per day/)).toBeInTheDocument();
  expect(screen.getByText('step penalty -0.003, trip failure penalty -1.5')).toBeInTheDocument();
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
