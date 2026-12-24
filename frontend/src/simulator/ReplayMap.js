import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

// Maps of one group always show the same place
export const createMapGroup = () => {
  const maps = new Set();
  let isMoving = false;
  return {
    add(map) {
      const [other] = maps;
      if (other) map.setView(other.getCenter(), other.getZoom(), { animate: false });
      maps.add(map);
      map.on('move', () => {
        if (isMoving) return;
        isMoving = true;
        maps.forEach(one => one !== map && one.setView(map.getCenter(), map.getZoom(), { animate: false }));
        isMoving = false;
      });
      return () => maps.delete(map);
    },
    get size() { return maps.size; }
  };
};

// A map with stations. `paint(context, view, minute)` draws on a canvas above the streets, `describe(station, minute)`
// gives the text shown next to a station. `minute` matters only for new data; an animation calls draw(minute) of the ref.
const ReplayMap = forwardRef(({ stations, depot, group, minute = 0, paint, describe, label, isPlacing, onPlace }, ref) => {
  const containerRef = useRef(null);
  const canvasRef = useRef(null);
  const mapRef = useRef(null);
  const viewRef = useRef(null); // positions on the screen, until the map moves
  const minuteRef = useRef(minute);
  const [hint, setHint] = useState(null); // { x, y, station }

  // The newest functions and data for listeners that are added once
  const latest = useRef({});
  latest.current = { stations, depot, minute, paint, isPlacing, onPlace };

  const draw = (minute = minuteRef.current) => {
    minuteRef.current = minute;
    const [map, canvas] = [mapRef.current, canvasRef.current];
    const context = canvas?.getContext('2d');
    if (!map || !context) return;
    if (!viewRef.current) {
      const { x: width, y: height } = map.getSize();
      const ratio = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
      }
      const points = latest.current.stations.map(({ lat, lon }) => map.latLngToContainerPoint([lat, lon]));
      viewRef.current = {
        x: points.map(point => point.x), y: points.map(point => point.y),
        depot: map.latLngToContainerPoint(latest.current.depot ?? map.getCenter()), zoom: map.getZoom(), width, height, ratio
      };
    }
    const view = viewRef.current;
    context.setTransform(view.ratio, 0, 0, view.ratio, 0, 0);
    context.clearRect(0, 0, view.width, view.height);
    latest.current.paint(context, view, minute);
  };
  const drawRef = useRef(draw);
  drawRef.current = draw;

  useImperativeHandle(ref, () => ({ draw: (minute) => drawRef.current(minute) }), []);

  useEffect(() => {
    const map = L.map(containerRef.current, { zoomAnimation: false, zoomSnap: 0.5, attributionControl: true });
    map.attributionControl.setPrefix(false);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    mapRef.current = map;
    // The middle of the system rather than all far suburbs
    const middle = (values) => [...values].sort((one, other) => one - other);
    const lat = middle(latest.current.stations.map(station => station.lat));
    const lon = middle(latest.current.stations.map(station => station.lon));
    const at = (sorted, share) => sorted[Math.round(share * (sorted.length - 1))];
    map.fitBounds([[at(lat, 0.06), at(lon, 0.06)], [at(lat, 0.94), at(lon, 0.94)]], { animate: false });
    const leaveGroup = group?.add(map);

    const refresh = () => {
      viewRef.current = null;
      drawRef.current();
    };
    map.on('move zoom resize viewreset', refresh);
    const nearest = ({ containerPoint: { x, y } }) => {
      const view = viewRef.current;
      if (!view) return null;
      let [best, distance] = [null, 14];
      view.x.forEach((left, station) => {
        const away = Math.hypot(left - x, view.y[station] - y);
        if (away < distance) [best, distance] = [station, away];
      });
      return best === null ? null : { x: view.x[best], y: view.y[best], station: best };
    };
    map.on('mousemove', (event) => setHint(nearest(event)));
    map.on('mouseout movestart', () => setHint(null));
    map.on('click', (event) => {
      if (latest.current.isPlacing) latest.current.onPlace({ lat: event.latlng.lat, lon: event.latlng.lng });
      else setHint(nearest(event));
    });
    const observer = window.ResizeObserver && new ResizeObserver(() => map.invalidateSize({ pan: false }));
    observer?.observe(containerRef.current);
    refresh();
    return () => {
      observer?.disconnect();
      leaveGroup?.();
      map.remove();
      mapRef.current = null;
    };
  }, [group]);

  // Other data: the same map drawn again
  useEffect(() => {
    viewRef.current = null;
    drawRef.current(latest.current.minute);
  }, [stations, depot, paint]);

  return (
    <div className="relative h-full" role="group" aria-label={label}>
      <div ref={containerRef} className={`simulator-map absolute inset-0 z-0 ${isPlacing ? 'is-placing' : ''}`} />
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none z-[1]" />
      {hint && hint.station < stations.length && (
        <div
          className="absolute z-[2] pointer-events-none bg-white text-ink text-xs leading-snug px-2.5 py-1.5 rounded shadow-md max-w-[230px]"
          style={{
            left: hint.x, top: hint.y,
            transform: `translate(${hint.x > (containerRef.current?.clientWidth ?? 0) / 2 ? 'calc(-100% - 10px)' : '10px'}, -50%)`
          }}
        >
          <strong className="block font-bold">{stations[hint.station].name}</strong>
          {describe(hint.station, minuteRef.current).map(line => <span key={line} className="block">{line}</span>)}
        </div>
      )}
    </div>
  );
});

export default ReplayMap;
