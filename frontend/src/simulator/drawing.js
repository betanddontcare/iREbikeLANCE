// Everything that is drawn on the maps. `view` has positions of stations on the screen:
// { x, y, depot: { x, y }, zoom, width, height }

import { bikesAt, truckAt } from './dayModel';

const NAVY = '#0b2f5b';
const BLUE = '#257de0';
const RED = '#d4213d';
const ORANGE = '#f47230';
const INK = '#142033';
const LOST_SHOWN = 12; // minutes in which a lost trip can be seen
export const LOST_RAMP = ['#fbe3e6', '#f5b9c1', '#ec8794', '#df5468', '#d4213d', '#a3142b', '#6e0c1c'];
export const MOST_LOST = 0.7; // share of lost people with the darkest colour

const FULL = 2 * Math.PI;
const scaleOf = (view) => Math.min(2.2, Math.max(0.7, 2 ** ((view.zoom - 12) / 2)));
export const radiusOf = (bikes, scale = 1) => (2 + 1.7 * Math.sqrt(bikes)) * scale;

const isVisible = (view, x, y) => x > -30 && y > -30 && x < view.width + 30 && y < view.height + 30;

const circle = (context, x, y, radius) => {
  context.beginPath();
  context.arc(x, y, radius, 0, FULL);
};

const drawClosed = (context, view, closed) => {
  context.strokeStyle = '#7a8594';
  context.lineWidth = 2;
  closed.forEach(station => {
    const [x, y] = [view.x[station], view.y[station]];
    context.beginPath();
    context.moveTo(x - 4, y - 4);
    context.lineTo(x + 4, y + 4);
    context.moveTo(x + 4, y - 4);
    context.lineTo(x - 4, y + 4);
    context.stroke();
  });
};

// Stations before the simulation: the size shows the number of racks
export const drawSystem = (context, view, { racks, closed }) => {
  context.fillStyle = NAVY;
  context.strokeStyle = '#fff';
  context.lineWidth = 0.8;
  const isClosed = new Set(closed);
  racks.forEach((number, station) => {
    if (isClosed.has(station) || !isVisible(view, view.x[station], view.y[station])) return;
    context.globalAlpha = 0.8;
    circle(context, view.x[station], view.y[station], radiusOf(number, scaleOf(view) * 0.8));
    context.fill();
    context.stroke();
  });
  context.globalAlpha = 1;
  drawClosed(context, view, closed);
};

const drawTruck = (context, x, y, load, size) => {
  context.fillStyle = ORANGE;
  context.strokeStyle = '#fff';
  context.lineWidth = 1.5;
  context.beginPath();
  if (context.roundRect) context.roundRect(x - size / 2, y - size / 2, size, size, 3);
  else context.rect(x - size / 2, y - size / 2, size, size);
  context.fill();
  context.stroke();
  if (load > 0) {
    context.fillStyle = INK;
    context.fillText(load, x, y + 0.5);
  }
};

// The system at one minute of the replay
export const drawDay = (context, view, { replay, minute, closed }) => {
  const scale = scaleOf(view);
  const place = (station) => station < view.x.length ? [view.x[station], view.y[station]] : [view.depot.x, view.depot.y];

  // Stations: the size shows the number of bikes; red rings are empty
  const isClosed = new Set(closed);
  for (let station = 0; station < view.x.length; station += 1) {
    const [x, y] = place(station);
    if (isClosed.has(station) || !isVisible(view, x, y)) continue;
    const bikes = bikesAt(replay, station, minute);
    if (bikes < 0.5) {
      circle(context, x, y, 3.4 * scale);
      context.fillStyle = '#fff';
      context.fill();
      context.strokeStyle = RED;
      context.lineWidth = 1.8;
      context.stroke();
    } else {
      circle(context, x, y, radiusOf(bikes, scale));
      context.globalAlpha = 0.8;
      context.fillStyle = NAVY;
      context.fill();
      context.globalAlpha = 1;
      context.strokeStyle = '#fff';
      context.lineWidth = 0.8;
      context.stroke();
    }
  }
  drawClosed(context, view, closed);

  // Bikes on the road
  const { from, to, start, end } = replay.trips;
  context.fillStyle = BLUE;
  for (let trip = 0; trip < start.length; trip += 1) {
    if (start[trip] > minute || end[trip] <= minute) continue;
    const share = (minute - start[trip]) / (end[trip] - start[trip]);
    const [x1, y1] = place(from[trip]);
    const [x2, y2] = place(to[trip]);
    context.fillRect(x1 + (x2 - x1) * share - 1.4, y1 + (y2 - y1) * share - 1.4, 2.8, 2.8);
  }

  // People who have just found no bike
  context.strokeStyle = RED;
  context.lineWidth = 1.6;
  replay.lost.minute.forEach((moment, index) => {
    const age = minute - moment;
    if (age < 0 || age >= LOST_SHOWN) return;
    const [x, y] = place(replay.lost.station[index]);
    context.globalAlpha = 1 - age / LOST_SHOWN;
    circle(context, x, y, 4 + age * 1.1);
    context.stroke();
  });
  context.globalAlpha = 1;

  // Trucks, and relocations of the recorded operator
  context.font = '700 10px Overpass, system-ui, sans-serif';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  replay.trucks.map(truck => truckAt(truck, minute)).filter(Boolean).forEach(({ from: source, to: target, share, load, state }) => {
    const [x1, y1] = place(source);
    const [x2, y2] = place(target);
    const [x, y] = [x1 + (x2 - x1) * share, y1 + (y2 - y1) * share];
    if (state === 'driving') {
      context.strokeStyle = ORANGE;
      context.lineWidth = 2;
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(x, y);
      context.lineTo(x2, y2);
      context.stroke();
      context.setLineDash([]);
    }
    drawTruck(context, x, y, load, 17);
  });
  const moves = replay.relocations;
  moves.start.forEach((begin, index) => {
    if (begin > minute || moves.end[index] <= minute) return;
    const share = (minute - begin) / (moves.end[index] - begin);
    const [x1, y1] = place(moves.from[index]);
    const [x2, y2] = place(moves.to[index]);
    drawTruck(context, x1 + (x2 - x1) * share, y1 + (y2 - y1) * share, moves.bikes[index], 14);
  });
};

// Results of all days: the larger the circle the more people come, the darker the more of them find no bike
export const lostShareOf = (stations, station) => stations.requests_a_day[station] > 0
  ? 1 - stations.served_a_day[station] / stations.requests_a_day[station] : 0;

export const lostColor = (share) =>
  LOST_RAMP[Math.min(LOST_RAMP.length - 1, Math.max(0, Math.floor(share / MOST_LOST * LOST_RAMP.length)))];

export const drawAverage = (context, view, { stations, most, closed }) => {
  const scale = scaleOf(view);
  const order = stations.requests_a_day.map((people, station) => [people, station]).sort((one, other) => other[0] - one[0]);
  order.forEach(([people, station]) => {
    const [x, y] = [view.x[station], view.y[station]];
    if (people <= 0 || !isVisible(view, x, y)) return;
    circle(context, x, y, (1.5 + 10 * Math.sqrt(people / most)) * scale);
    context.fillStyle = lostColor(lostShareOf(stations, station));
    context.fill();
    context.strokeStyle = '#6e0c1c';
    context.lineWidth = 0.6;
    context.stroke();
  });
  drawClosed(context, view, closed);
};
