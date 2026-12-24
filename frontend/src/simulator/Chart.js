import React, { useRef, useState } from 'react';
import { niceTicks, useWidth } from '../chartTools';

const MARGIN = { top: 12, right: 18, bottom: 40, left: 52 };

// Lines with 95% intervals. series: [{ name, color, points: [{ x, y, margin }] }], all with the same x.
// `reference`: { y, label } for a level to compare with
const Chart = ({ label, series, format, formatX = String, xLabel, xTicks, reference, low, height = 260, dots = false }) => {
  const containerRef = useRef(null);
  const width = useWidth(containerRef);
  const [active, setActive] = useState(null); // index of the points under the pointer

  const all = series.flatMap(line => line.points).filter(point => Number.isFinite(point.y));
  if (all.length === 0) return null;
  const xs = series[0].points.map(point => point.x);
  const bottoms = all.map(point => point.y - (point.margin ?? 0));
  const tops = all.map(point => point.y + (point.margin ?? 0));
  if (reference) [bottoms, tops].forEach(list => list.push(reference.y));
  const yTicks = niceTicks(Math.min(low ?? Infinity, ...bottoms), Math.max(...tops));
  const [lowest, highest] = [yTicks[0], yTicks[yTicks.length - 1]];
  const [first, last] = [Math.min(...xs), Math.max(...xs)];
  const inner = { width: width - MARGIN.left - MARGIN.right, height: height - MARGIN.top - MARGIN.bottom };
  const x = (value) => MARGIN.left + (last === first ? 0.5 : (value - first) / (last - first)) * inner.width;
  const y = (value) => MARGIN.top + (1 - (value - lowest) / (highest - lowest || 1)) * inner.height;
  const known = (points) => points.filter(point => Number.isFinite(point.y));

  const followPointer = (event) => {
    const position = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const distances = xs.map(value => Math.abs(x(value) - position));
    setActive(distances.indexOf(Math.min(...distances)));
  };
  const move = (change) => setActive(now => Math.max(0, Math.min(xs.length - 1, (now ?? xs.length - 1) + change)));

  return (
    <div ref={containerRef} className="relative">
      <svg
        width={width} height={height} role="img" aria-label={label} tabIndex={0}
        className="block focus:outline-none focus-visible:ring-2 focus-visible:ring-plate rounded"
        onPointerMove={followPointer} onPointerLeave={() => setActive(null)} onBlur={() => setActive(null)}
        onKeyDown={(event) => {
          if (event.key === 'ArrowLeft') move(-1);
          if (event.key === 'ArrowRight') move(1);
        }}
      >
        {yTicks.map(tick => (
          <g key={tick}>
            <line x1={MARGIN.left} x2={width - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke="#e4e8ee" />
            <text x={MARGIN.left - 8} y={y(tick) + 4} textAnchor="end" className="fill-quiet text-[12px]">{format(tick)}</text>
          </g>
        ))}
        {(xTicks ?? xs).map(tick => (
          <text key={tick} x={x(tick)} y={height - MARGIN.bottom + 18} textAnchor="middle" className="fill-quiet text-[12px]">
            {formatX(tick)}
          </text>
        ))}
        {xLabel && (
          <text x={MARGIN.left + inner.width / 2} y={height - 4} textAnchor="middle" className="fill-quiet text-[12px]">{xLabel}</text>
        )}
        {reference && (
          <g>
            <line
              x1={MARGIN.left} x2={width - MARGIN.right} y1={y(reference.y)} y2={y(reference.y)}
              stroke="#5b6675" strokeWidth="1.5" strokeDasharray="5 4"
            />
            <text x={width - MARGIN.right} y={y(reference.y) - 6} textAnchor="end" className="fill-quiet text-[12px]">
              {reference.label}
            </text>
          </g>
        )}
        {series.map(line => (
          <g key={line.name}>
            {known(line.points).some(point => point.margin) && (
              <path
                d={`M${known(line.points).map(point => `${x(point.x)},${y(point.y + (point.margin ?? 0))}`).join('L')}L${
                  [...known(line.points)].reverse().map(point => `${x(point.x)},${y(point.y - (point.margin ?? 0))}`).join('L')}Z`}
                fill={line.color} opacity="0.16"
              />
            )}
            <polyline
              points={known(line.points).map(point => `${x(point.x)},${y(point.y)}`).join(' ')}
              fill="none" stroke={line.color} strokeWidth="2.25" strokeLinejoin="round"
            />
            {dots && known(line.points).map(point => (
              <circle key={point.x} cx={x(point.x)} cy={y(point.y)} r="4.5" fill={line.color} stroke="#fff" strokeWidth="1.5" />
            ))}
          </g>
        ))}
        {active !== null && (
          <g pointerEvents="none">
            <line x1={x(xs[active])} x2={x(xs[active])} y1={MARGIN.top} y2={height - MARGIN.bottom} stroke="#8d98a7" />
            {series.map(line => Number.isFinite(line.points[active]?.y) && (
              <circle
                key={line.name} cx={x(xs[active])} cy={y(line.points[active].y)} r="4.5" fill={line.color} stroke="#fff"
                strokeWidth="1.5"
              />
            ))}
          </g>
        )}
      </svg>
      {active !== null && (
        <div
          className="absolute top-2 z-10 pointer-events-none bg-white border border-line rounded shadow-md px-3 py-2 text-xs text-ink"
          style={x(xs[active]) > width / 2 ? { right: width - x(xs[active]) + 10 } : { left: x(xs[active]) + 10 }}
        >
          <p className="font-bold mb-1">{formatX(xs[active])}{xLabel ? ` ${xLabel.toLowerCase()}` : ''}</p>
          {series.map(line => (
            <p key={line.name} className="flex items-center gap-2 whitespace-nowrap">
              <span className="inline-block w-3 h-[3px]" style={{ background: line.color }} />
              <span className="tabular-nums font-semibold">
                {Number.isFinite(line.points[active]?.y) ? format(line.points[active].y, line.points[active].margin) : '–'}
              </span>
              <span className="text-quiet truncate max-w-[180px]">{line.name}</span>
            </p>
          ))}
        </div>
      )}
    </div>
  );
};

// Names of lines, with the letter of the scenario where there is one
export const Legend = ({ series }) => series.length > 1 && (
  <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm mb-2">
    {series.map(line => (
      <li key={line.name} className="flex items-center gap-2 min-w-0">
        <span className="inline-block w-4 h-[3px] shrink-0" style={{ background: line.color }} />
        <span className="truncate">{line.letter && <strong className="mr-1">{line.letter}</strong>}{line.name}</span>
      </li>
    ))}
  </ul>
);

export default Chart;
