// One simulated day at any minute: numbers and positions, without drawing

export const DAY = 1440;
export const BIN_MINUTES = 15;

// Running totals and requests by quarters of an hour, so that any minute can be shown at once
export const prepareReplay = (replay) => {
  const servedBy = new Uint32Array(DAY + 1);
  const lostBy = new Uint32Array(DAY + 1);
  const bins = Array.from({ length: DAY / BIN_MINUTES }, () => ({ served: 0, lost: 0 }));
  replay.trips.start.forEach(minute => {
    if (minute < 0) return; // started the day before
    servedBy[minute + 1] += 1;
    bins[Math.floor(minute / BIN_MINUTES)].served += 1;
  });
  replay.lost.minute.forEach(minute => {
    lostBy[minute + 1] += 1;
    bins[Math.floor(minute / BIN_MINUTES)].lost += 1;
  });
  for (let minute = 1; minute <= DAY; minute += 1) {
    servedBy[minute] += servedBy[minute - 1];
    lostBy[minute] += lostBy[minute - 1];
  }
  return { ...replay, servedBy, lostBy, bins };
};

// Bikes at a station; between two moments of the replay the number changes evenly
export const bikesAt = (replay, station, minute) => {
  const place = Math.min(minute / replay.frame_minutes, replay.bikes.length - 1);
  const row = Math.floor(place);
  const now = replay.bikes[row][station];
  const next = replay.bikes[Math.min(row + 1, replay.bikes.length - 1)][station];
  return now + (next - now) * (place - row);
};

// Number of values not greater than the limit, in a sorted list
const countUpTo = (sorted, limit) => {
  let low = 0;
  let high = sorted.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (sorted[middle] <= limit) low = middle + 1;
    else high = middle;
  }
  return low;
};

// Where a truck is: on the way `from` one place `to` another (`share` of the way) and with how many bikes
export const truckAt = (truck, minute) => {
  if (truck.departure.length === 0) return null;
  const stop = countUpTo(truck.departure, minute) - 1;
  if (stop < 0) {
    const [place] = truck.from;
    return { from: place, to: place, share: 1, load: truck.load[0] - truck.bikes[0], state: 'waiting' };
  }
  const before = truck.load[stop] - truck.bikes[stop];
  if (minute < truck.arrival[stop]) {
    const share = (minute - truck.departure[stop]) / (truck.arrival[stop] - truck.departure[stop]);
    return { from: truck.from[stop], to: truck.to[stop], share, load: before, state: 'driving' };
  }
  const place = { from: truck.to[stop], to: truck.to[stop], share: 1 };
  return minute < truck.end[stop]
    ? { ...place, load: before, state: truck.bikes[stop] < 0 ? 'unloading' : 'loading' }
    : { ...place, load: truck.load[stop], state: 'waiting' };
};

export const statsAt = (replay, minute) => {
  const whole = Math.min(DAY, Math.floor(minute));
  const { start, end } = replay.trips;
  let onRoad = 0;
  for (let trip = 0; trip < start.length; trip += 1) {
    if (start[trip] <= whole && whole < end[trip]) onRoad += 1;
  }
  const row = replay.bikes[Math.min(Math.floor(whole / replay.frame_minutes), replay.bikes.length - 1)];
  return {
    served: replay.servedBy[whole], lost: replay.lostBy[whole], onRoad, empty: row.filter(bikes => bikes === 0).length
  };
};

export const clockText = (minute) => {
  const whole = Math.min(DAY, Math.max(0, Math.floor(minute)));
  return `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`;
};

export const dateText = (date) =>
  new Date(`${date}T12:00:00`).toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' });
