import React, { useEffect, useRef, useState } from 'react';
import { TrendingUp } from 'lucide-react';

const LINE = '#257de0';
const INK = '#374151';       // values
const MUTED = '#6b7280';     // axis labels and the reference line
const GRID = '#e5e7eb';
const SURFACE = '#ffffff';

const HEIGHT = 170;
const MARGIN = { top: 14, right: 56, bottom: 22, left: 46 };

// Round numbers that cover the range from low to high
const niceTicks = (low, high, count = 4) => {
  const rough = (high - low || Math.abs(high) || 1) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map(factor => factor * power).find(size => size >= rough);
  const first = Math.floor(low / step + 1e-9);
  const last = Math.ceil(high / step - 1e-9);
  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
};

const useWidth = (ref) => {
  const [width, setWidth] = useState(360);
  useEffect(() => {
    if (!window.ResizeObserver) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(240, entry.contentRect.width)));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, [ref]);
  return width;
};

// One measure during the training, with the level reached on the same days without any moves
const LineChart = ({ title, steps, values, reference, digits, unit = '' }) => {
  const containerRef = useRef(null);
  const width = useWidth(containerRef);
  const [active, setActive] = useState(null); // index of the point under the pointer

  const known = [...values, reference].filter(Number.isFinite);
  if (known.length === 0) return null;
  const format = (value) => `${value.toFixed(digits)}${unit}`;

  const yTicks = niceTicks(Math.min(...known), Math.max(...known));
  const [low, high] = [yTicks[0], yTicks[yTicks.length - 1]];
  const tickDigits = Math.max(0, -Math.floor(Math.log10(yTicks[1] - yTicks[0]) + 1e-9));
  const lastStep = steps[steps.length - 1];
  const x = (step) => MARGIN.left + (step / lastStep) * (width - MARGIN.left - MARGIN.right);
  const y = (value) => HEIGHT - MARGIN.bottom - ((value - low) / (high - low)) * (HEIGHT - MARGIN.top - MARGIN.bottom);
  const xTicks = niceTicks(0, lastStep, width > 420 ? 4 : 2).filter(step => step <= lastStep);

  const last = values.length - 1;
  const point = active ?? last;
  const moveTo = (index) => setActive(Math.max(0, Math.min(last, index)));
  const followPointer = (event) => {
    const position = event.clientX - event.currentTarget.getBoundingClientRect().left;
    const distances = steps.map(step => Math.abs(x(step) - position));
    moveTo(distances.indexOf(Math.min(...distances)));
  };

  return (
    <figure className="bg-white rounded-lg border border-gray-200 p-4 m-0 min-w-0">
      <figcaption className="font-medium text-gray-800 text-sm mb-1">{title}</figcaption>
      <div ref={containerRef} className="relative">
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          tabIndex={0}
          aria-label={`${title}: ${format(values[0])} at step ${steps[0].toLocaleString('en-US')}, ${format(values[last])} at step ${lastStep.toLocaleString('en-US')}`}
          className="block focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-300 rounded"
          onPointerMove={followPointer}
          onPointerLeave={() => setActive(null)}
          onFocus={() => moveTo(last)}
          onBlur={() => setActive(null)}
          onKeyDown={(event) => {
            if (event.key === 'ArrowLeft') moveTo(point - 1);
            if (event.key === 'ArrowRight') moveTo(point + 1);
          }}
        >
          {yTicks.map(tick => (
            <g key={tick}>
              <line x1={MARGIN.left} x2={width - MARGIN.right} y1={y(tick)} y2={y(tick)} stroke={GRID} strokeWidth="1" />
              <text x={MARGIN.left - 6} y={y(tick) + 4} textAnchor="end" fontSize="11" fill={MUTED}>{tick.toFixed(tickDigits)}</text>
            </g>
          ))}
          {xTicks.map(tick => (
            <text key={tick} x={x(tick)} y={HEIGHT - 6} textAnchor="middle" fontSize="11" fill={MUTED}>{tick.toLocaleString('en-US')}</text>
          ))}
          {Number.isFinite(reference) && (
            <g>
              <line x1={MARGIN.left} x2={width - MARGIN.right} y1={y(reference)} y2={y(reference)} stroke={MUTED} strokeWidth="1.5" strokeDasharray="6 4" />
              <text
                x={MARGIN.left + 4}
                y={y(reference) + (y(reference) < MARGIN.top + 16 ? 13 : -5)}
                fontSize="11"
                fill={MUTED}
                stroke={SURFACE}
                strokeWidth="3"
                paintOrder="stroke"
              >
                No moves {format(reference)}
              </text>
            </g>
          )}
          <polyline
            points={values.map((value, i) => `${x(steps[i])},${y(value)}`).join(' ')}
            fill="none"
            stroke={LINE}
            strokeWidth="2"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          {active !== null && (
            <line x1={x(steps[point])} x2={x(steps[point])} y1={MARGIN.top} y2={HEIGHT - MARGIN.bottom} stroke={MUTED} strokeWidth="1" />
          )}
          <circle cx={x(steps[point])} cy={y(values[point])} r="4" fill={LINE} stroke={SURFACE} strokeWidth="2" />
          <text x={width - MARGIN.right + 8} y={y(values[last]) + 4} fontSize="12" fontWeight="600" fill={INK}>{format(values[last])}</text>
        </svg>
        {active !== null && (
          <div
            className="absolute top-0 pointer-events-none bg-white border border-gray-300 rounded shadow px-2 py-1 text-xs whitespace-nowrap"
            style={x(steps[point]) > width / 2
              ? { right: width - x(steps[point]) + 8 }
              : { left: x(steps[point]) + 8 }}
          >
            <span className="font-semibold text-gray-900">{format(values[point])}</span>
            <span className="text-gray-500"> at step {steps[point].toLocaleString('en-US')}</span>
          </div>
        )}
      </div>
    </figure>
  );
};

const MEASURES = [
  { key: 'trip_success_rate', title: 'Trip Success Rate', digits: 1, unit: '%' },
  { key: 'rewards', title: 'Average Reward per Day', digits: 1 },
  { key: 'bikes_moved', title: 'Bikes Moved per Day', digits: 0 },
  { key: 'distribution_error', title: 'Distribution Error', digits: 3 }
];

// Progress of the agent, measured on the same days of the training period after every few thousand steps
const TrainingCharts = ({ charts }) => {
  const references = charts.references || {};
  const measures = MEASURES.filter(({ key }) => charts[key]?.every(Number.isFinite));

  return (
    <div className="bg-white rounded-lg shadow p-6">
      <h3 className="text-lg font-semibold mb-1 flex items-center">
        <TrendingUp className="h-5 w-5 mr-2 text-green-600" />
        Training Progress Charts
      </h3>
      <p className="text-sm text-gray-500 mb-4">By training step, on the same days of the training period every time</p>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {measures.map(({ key, ...props }) => (
          <LineChart key={key} steps={charts.timesteps} values={charts[key]} reference={references[key]} {...props} />
        ))}
      </div>
      <details className="mt-4 text-sm">
        <summary className="cursor-pointer text-gray-600">Show as table</summary>
        <div className="overflow-x-auto">
          <table className="mt-2 text-xs text-gray-700" style={{ fontVariantNumeric: 'tabular-nums' }}>
            <thead>
              <tr>
                <th className="text-left pr-6 py-1">Step</th>
                {measures.map(({ key, title }) => <th key={key} className="text-right pr-6 py-1">{title}</th>)}
              </tr>
            </thead>
            <tbody>
              {charts.timesteps.map((step, i) => (
                <tr key={i} className="border-t border-gray-100">
                  <td className="pr-6 py-1">{step.toLocaleString('en-US')}</td>
                  {measures.map(({ key, digits, unit = '' }) => (
                    <td key={key} className="text-right pr-6 py-1">{charts[key][i].toFixed(digits)}{unit}</td>
                  ))}
                </tr>
              ))}
              {charts.references && (
                <tr className="border-t border-gray-300 text-gray-500">
                  <td className="pr-6 py-1">No moves</td>
                  {measures.map(({ key, digits, unit = '' }) => (
                    <td key={key} className="text-right pr-6 py-1">{references[key].toFixed(digits)}{unit}</td>
                  ))}
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
};

export default TrainingCharts;
