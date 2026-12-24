// The default scenario of the backend, for tests
export const defaults = {
  name: 'My scenario', start: '2023-06-12', days: 14, demand: 'generated', demand_scale: 1, weather: null, closed: [], added: [],
  events: [], bikes_scale: 1, rack_limit: null, walking: { share: 0.3, scale_km: 0.5 }, strategy: 'planner', agent: null,
  fleet: {
    trucks: 5, capacity: 20, speed_kmh: 25, street_factor: 1.25, stop_minutes: 2, bike_minutes: 0.75, shift: [5, 23], depot: null,
    hour_cost: 70, km_cost: 1.2
  },
  goals: { trip_value: 1, km_cost: 0, bike_cost: 0, crowding_cost: 0, weather_factors: false }
};
