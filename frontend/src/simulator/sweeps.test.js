import { SETTINGS, balances, bestValue, listText, meanAndMargin, parseValues } from './sweeps';

const [trucks] = SETTINGS;
const bikes = SETTINGS.find(setting => setting.name === 'bikes_scale');
const answer = (trips, costs) => ({ runs: { served_a_day: trips, cost_a_day: costs } });

test('values from a text', () => {
  expect(parseValues('5, 0; 2 2', trucks)).toEqual([0, 2, 5]);
  expect(parseValues('90, 112.5', bikes).map(bikes.toBackend)).toEqual([0.9, 1.125]);
  expect(bikes.toPage(1.125)).toBe(112.5);
  expect(() => parseValues('1, two', trucks)).toThrow('Write numbers');
  expect(() => parseValues('', trucks)).toThrow('Write numbers');
  expect(() => parseValues('1.5, 2', trucks)).toThrow('whole numbers');
  expect(() => parseValues('3', trucks)).toThrow('at least two');
});

test('mean and margin agree with the backend', () => {
  // mean_and_margin([1, 2, 4]) in simulator/scenario.py
  const { mean, margin } = meanAndMargin([1, 2, 4]);
  expect(mean).toBeCloseTo(7 / 3);
  expect(margin).toBeCloseTo(4.30 * Math.sqrt((7 / 3) / 3));
  expect(meanAndMargin([5])).toEqual({ mean: 5, margin: null });
});

test('the balance counts trips and costs against the first value, simulation by simulation', () => {
  const answers = [answer([1000, 1200], [0, 0]), answer([1300, 1500], [900, 900])];
  // 300 more trips in both simulations, although the days themselves differ
  expect(balances(answers, 5)).toEqual([{ mean: 0, margin: 0 }, { mean: 600, margin: 0 }]);
  expect(balances(answers, 2)[1].mean).toBe(-300);
});

test('the best value and others that may be as good', () => {
  const answers = [answer([1000, 1010], [0, 0]), answer([1400, 1430], [800, 800]), answer([1590, 1575], [1600, 1600])];
  expect(bestValue(answers, 4)).toEqual({ best: 1, similar: [2] });
  expect(bestValue(answers, 100)).toEqual({ best: 2, similar: [1] });
  expect(bestValue(answers, 0.1).best).toBe(0);
});

test('lists in sentences', () => {
  expect([[], [2], [2, 3], [2, 3, 8]].map(listText)).toEqual(['', '2', '2 and 3', '2, 3 and 8']);
});
