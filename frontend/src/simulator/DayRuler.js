import React, { useMemo, useRef } from 'react';
import { useWidth } from '../chartTools';
import { BIN_MINUTES, DAY, clockText } from './dayModel';

const HALF = 40;      // height of the bars of one map
const AXIS = 18;

const bars = (replay, most, x, up) => replay.bins.map(({ served, lost }, index) => {
  const [left, width] = [x(index * BIN_MINUTES) + 0.5, Math.max(1, x(BIN_MINUTES) - x(0) - 1)];
  const [redHeight, allHeight] = [lost, served + lost].map(number => (number / most) * (HALF - 4));
  const top = (height) => up ? HALF - height : HALF + AXIS;
  return (
    <g key={index}>
      <rect x={left} width={width} y={top(allHeight)} height={allHeight} fill="#c9d5e5" />
      <rect x={left} width={width} y={top(redHeight)} height={redHeight} fill="#d4213d" />
    </g>
  );
});

// The whole day as a ruler: how many people come (grey) and how many of them find no bike (red), above the hours
// for the first map and below them for the second one. Moving the pointer along it moves the maps in time.
const DayRuler = ({ replays, minute, onMove }) => {
  const containerRef = useRef(null);
  const width = useWidth(containerRef);
  const x = (moment) => (moment / DAY) * width;
  const height = HALF + AXIS + (replays.length > 1 ? HALF : 0);
  const [first, second] = replays;

  // The bars change only with the day, not with every step of the clock
  const drawn = useMemo(() => {
    const scale = (moment) => (moment / DAY) * width;
    const most = Math.max(1, ...replays.filter(Boolean).flatMap(replay => replay.bins.map(({ served, lost }) => served + lost)));
    return <>{first && bars(first, most, scale, true)}{second && bars(second, most, scale, false)}</>;
  }, [first, second, replays, width]);

  const moveTo = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    onMove(Math.min(DAY, Math.max(0, ((event.clientX - box.left) / box.width) * DAY)));
  };
  const keys = { ArrowLeft: -10, ArrowRight: 10, ArrowDown: -10, ArrowUp: 10, PageDown: -60, PageUp: 60 };
  const hours = width > 640 ? 2 : 4;

  return (
    <div
      ref={containerRef} role="slider" tabIndex={0} aria-label="Time of the day" aria-valuemin={0} aria-valuemax={DAY}
      aria-valuenow={Math.floor(minute)} aria-valuetext={clockText(minute)}
      className="relative cursor-ew-resize touch-none select-none focus:outline-none focus-visible:ring-2 focus-visible:ring-plate rounded-sm"
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture?.(event.pointerId);
        moveTo(event);
      }}
      onPointerMove={(event) => event.buttons > 0 && moveTo(event)}
      onKeyDown={(event) => {
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? DAY : event.key in keys ? minute + keys[event.key] : null;
        if (next === null) return;
        event.preventDefault();
        onMove(Math.min(DAY, Math.max(0, next)));
      }}
    >
      <svg width={width} height={height} className="block" aria-hidden="true">
        {drawn}
        <rect y={HALF} width={width} height={AXIS} fill="#0b2f5b" />
        {Array.from({ length: 24 / hours }, (_, index) => index * hours).map(hour => (
          <g key={hour}>
            <line x1={x(hour * 60)} x2={x(hour * 60)} y1={HALF} y2={HALF + 5} stroke="#fff" opacity="0.7" />
            <text x={x(hour * 60) + 4} y={HALF + 13.5} fill="#fff" className="text-[11px] font-semibold">{hour}</text>
          </g>
        ))}
        <line x1={x(minute)} x2={x(minute)} y1={0} y2={height} stroke="#142033" strokeWidth="2" />
        <rect x={x(minute) - 3} y={HALF} width="6" height={AXIS} fill="#fff" stroke="#142033" strokeWidth="1.5" />
      </svg>
    </div>
  );
};

export default DayRuler;
