import { bikesAt, clockText, dateText, prepareReplay, statsAt, truckAt } from './dayModel';

const replay = prepareReplay({
  frame_minutes: 10,
  bikes: Array.from({ length: 145 }, (_, frame) => [Math.max(0, 10 - frame), 4]),
  trips: { from: [0, 0, 1], to: [1, 1, 0], start: [-20, 5, 60], end: [10, 25, 61] },
  lost: { station: [0, 0], minute: [30, 1439] },
  trucks: [], relocations: { start: [], end: [], from: [], to: [], bikes: [] }
});

const truck = {
  from: [310, 4], to: [4, 7], departure: [300, 330], arrival: [310, 350], end: [320, 356], bikes: [8, -5], load: [8, 3]
};

test('totals of the day leave out trips from the day before', () => {
  expect(statsAt(replay, 5)).toMatchObject({ served: 0, lost: 0, onRoad: 2 });
  expect(statsAt(replay, 6)).toMatchObject({ served: 1, onRoad: 2 });
  expect(statsAt(replay, 60.7)).toMatchObject({ served: 1, lost: 1, onRoad: 1, empty: 0 });
  expect(statsAt(replay, 1440)).toMatchObject({ served: 2, lost: 2, onRoad: 0, empty: 1 });
  expect(replay.bins[0]).toEqual({ served: 1, lost: 0 });
  expect(replay.bins[95]).toEqual({ served: 0, lost: 1 });
});

test('the number of bikes changes evenly between two moments', () => {
  expect(bikesAt(replay, 0, 0)).toBe(10);
  expect(bikesAt(replay, 0, 15)).toBe(8.5);
  expect(bikesAt(replay, 1, 1440)).toBe(4);
});

test.each([
  [0, { from: 310, to: 310, load: 0, state: 'waiting' }],
  [305, { from: 310, to: 4, share: 0.5, load: 0, state: 'driving' }],
  [315, { from: 4, to: 4, load: 0, state: 'loading' }],
  [325, { to: 4, load: 8, state: 'waiting' }],
  [345, { from: 4, to: 7, share: 0.75, load: 8, state: 'driving' }],
  [352, { to: 7, load: 8, state: 'unloading' }],
  [1000, { to: 7, load: 3, state: 'waiting' }]
])('a truck at minute %d', (minute, expected) => {
  expect(truckAt(truck, minute)).toMatchObject(expected);
});

test('a truck without any work is not shown', () => {
  expect(truckAt({ from: [], to: [], departure: [], arrival: [], end: [], bikes: [], load: [] }, 100)).toBeNull();
});

test('times and dates', () => {
  expect([0, 61.9, 1439, 1440].map(clockText)).toEqual(['00:00', '01:01', '23:59', '24:00']);
  expect(dateText('2023-06-13')).toBe('Tuesday 13 June');
});
