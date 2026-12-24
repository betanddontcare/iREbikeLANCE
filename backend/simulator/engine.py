"""
Simulation engine: users, bikes and trucks of a bike-sharing system, minute by minute.

The compiled part (`_advance`) knows nothing about data files or strategies. It moves bikes until a truck needs a
decision or the simulated time ends. The order within a minute is always the same: bikes come back, trucks finish
their work, the state is recorded, and only then users and trucks take bikes. This is also how the recorded readings
and trips fit together.
"""

from collections import namedtuple

import numpy as np
from numba import njit

# What happened to a request
WAITING, SERVED, SERVED_NEARBY, NO_BIKE, NO_WORKING_BIKE, WALKING = 0, 1, 2, 3, 4, 5

# What a truck is doing
IDLE, DRIVING, HANDLING = 0, 1, 2

NO_LIMIT = 1 << 30
FINISHED, LOG_FULL = -1, -2
MAX_STOPS = 12        # stops that can be planned for a truck in advance
NEARBY_STATIONS = 10  # stations considered when a bike or a free rack is missing
TRUCK_LOG_COLUMNS = ('truck', 'station', 'departure', 'arrival', 'end', 'bikes', 'load', 'km')

# Unchangeable description of the simulated system
World = namedtuple('World', [
    'horizon',          # minutes to simulate
    'most_bikes',       # bikes that fit at each station
    'usable',           # chance to rent when there are 0, 1, ... bikes at the station
    'nearby',           # neighbours of each station, from the nearest one (-1: none)
    'nearby_minutes',   # walking time to them
    'nearby_share',     # share of users ready to walk there when they cannot rent
    'log_minutes'       # when to record the state
])

# Requests of users sorted by time. `luck` holds random numbers drawn before the simulation, so every strategy
# meets exactly the same users
Requests = namedtuple('Requests', ['origin', 'destination', 'start', 'duration', 'luck'])

# What happens regardless of the strategy: [minute, station, bikes] and [start, end, from, to, bikes], sorted by time
Background = namedtuple('Background', ['back', 'away', 'moves', 'moves_by_end'])

Trucks = namedtuple('Trucks', [
    'place', 'load', 'status', 'until',         # the last station, bikes on board, activity and when it ends
    'stops', 'stop_bikes', 'n_stops',           # planned stops; bikes to take (+) or leave (-)
    'unloading', 'departure', 'arrival',        # the stop in progress
    'km', 'minutes',                            # work of the current day
    'capacity', 'stop_minutes', 'bike_minutes',
    'drive_km', 'drive_minutes',                # between stations; the last row and column is the depot
    'on_shift', 'max_km', 'max_minutes',        # [truck, hour of the simulation] and daily limits
    'returns_home'
])

State = namedtuple('State', [
    'bikes', 'outcome', 'rented_at', 'heading', 'redirected',
    'ride_list', 'walk_list', 'next_in_list',   # linked lists of users who reach a station in a given minute
    'loaded',                                   # bikes that each recorded relocation really took
    'log', 'truck_log', 'counters'
])

# Positions in State.counters
NOW, HANDLED, REQUEST, BACK, AWAY, MOVE_START, MOVE_END, LOG, TRUCK_LOG, STREET, OTHER_LOST = range(11)
N_COUNTERS = 11


@njit(cache=True, nogil=True)
def _nearest_with_bikes(world, state, station):
    for place in range(world.nearby.shape[1]):
        neighbour = world.nearby[station, place]
        if neighbour < 0:
            break
        if state.bikes[neighbour] > 0:
            return place
    return -1


@njit(cache=True, nogil=True)
def _rent(world, requests, state, request, station, minute, outcome):
    """Give a bike to the user if one works. Returns whether the ride started."""
    bikes = state.bikes[station]
    if bikes <= 0:
        state.outcome[request] = NO_BIKE
        return False
    attempt = 1 if outcome == SERVED_NEARBY else 0
    if requests.luck[request, attempt] >= world.usable[min(bikes, len(world.usable) - 1)]:
        state.outcome[request] = NO_WORKING_BIKE
        return False
    state.bikes[station] -= 1
    state.outcome[request] = outcome
    state.rented_at[request] = station
    state.heading[request] = requests.destination[request]
    end = minute + requests.duration[request]
    if end < world.horizon:
        state.next_in_list[request] = state.ride_list[end]
        state.ride_list[end] = request
    return True


@njit(cache=True, nogil=True)
def _return_bikes(world, state, minute):
    """Rides that end now. A user who finds no free rack rides on to the nearest station that has one."""
    request = state.ride_list[minute]
    while request >= 0:
        following = state.next_in_list[request]
        station = state.heading[request]
        if state.bikes[station] >= world.most_bikes[station]:
            for place in range(world.nearby.shape[1]):
                neighbour = world.nearby[station, place]
                if neighbour < 0:
                    break
                if state.bikes[neighbour] < world.most_bikes[neighbour]:
                    end = minute + max(1, world.nearby_minutes[station, place] // 3)  # three times faster than on foot
                    state.redirected[request] += 1
                    state.heading[request] = neighbour
                    if end < world.horizon:
                        state.next_in_list[request] = state.ride_list[end]
                        state.ride_list[end] = request
                    station = -1
                    break
        if station >= 0:
            state.bikes[station] += 1
        request = following


@njit(cache=True, nogil=True)
def _start_next_stop(trucks, truck):
    """Send the truck to its next planned stop."""
    place, station = trucks.place[truck], trucks.stops[truck, 0]
    trucks.departure[truck] = trucks.until[truck]
    trucks.until[truck] += trucks.drive_minutes[place, station]
    trucks.km[truck] += trucks.drive_km[place, station]
    trucks.minutes[truck] += trucks.drive_minutes[place, station]
    trucks.status[truck] = DRIVING


@njit(cache=True, nogil=True)
def _work(world, state, trucks, minute):
    """Finish everything that trucks were to finish by now and start what comes next."""
    depot = len(state.bikes)
    for truck in range(len(trucks.place)):
        while trucks.status[truck] != IDLE and trucks.until[truck] <= minute:
            station = trucks.stops[truck, 0]
            if trucks.status[truck] == DRIVING:
                planned = trucks.stop_bikes[truck, 0]
                moved = 0
                if station < depot:
                    if planned > 0:
                        moved = max(0, min(planned, state.bikes[station], trucks.capacity - trucks.load[truck]))
                        state.bikes[station] -= moved
                        trucks.load[truck] += moved
                    else:
                        space = max(0, world.most_bikes[station] - state.bikes[station])
                        moved = -min(-planned, trucks.load[truck], space)
                trucks.unloading[truck] = moved
                trucks.arrival[truck] = trucks.until[truck]
                work = trucks.stop_minutes + trucks.bike_minutes * abs(moved) if station < depot else 0.0
                trucks.until[truck] += work
                trucks.minutes[truck] += work
                trucks.status[truck] = HANDLING
            else:
                row = state.counters[TRUCK_LOG]
                if row == len(state.truck_log):
                    return False
                moved = trucks.unloading[truck]
                if moved < 0:
                    space = world.most_bikes[station] - state.bikes[station]
                    moved = -min(-moved, max(0, space))
                    state.bikes[station] -= moved
                    trucks.load[truck] += moved
                state.truck_log[row, 0] = truck
                state.truck_log[row, 1] = station
                state.truck_log[row, 2] = trucks.departure[truck]
                state.truck_log[row, 3] = trucks.arrival[truck]
                state.truck_log[row, 4] = trucks.until[truck]
                state.truck_log[row, 5] = moved
                state.truck_log[row, 6] = trucks.load[truck]
                state.truck_log[row, 7] = trucks.drive_km[trucks.place[truck], station]
                state.counters[TRUCK_LOG] += 1

                trucks.place[truck] = station
                trucks.n_stops[truck] -= 1
                for stop in range(trucks.n_stops[truck]):
                    trucks.stops[truck, stop] = trucks.stops[truck, stop + 1]
                    trucks.stop_bikes[truck, stop] = trucks.stop_bikes[truck, stop + 1]
                if trucks.n_stops[truck] > 0:
                    _start_next_stop(trucks, truck)
                else:
                    trucks.status[truck] = IDLE
    return True


@njit(cache=True, nogil=True)
def _advance(world, requests, background, trucks, state):
    """Simulate until a truck needs a decision. Returns its number, FINISHED or LOG_FULL."""
    counters = state.counters
    n_stations = len(state.bikes)
    while counters[NOW] < world.horizon:
        minute = counters[NOW]
        if counters[HANDLED] == 0:
            # Bikes come back
            _return_bikes(world, state, minute)
            while counters[BACK] < len(background.back) and background.back[counters[BACK], 0] <= minute:
                _, station, bikes = background.back[counters[BACK]]
                bikes = min(bikes, counters[STREET])
                counters[STREET] -= bikes
                state.bikes[station] += bikes
                counters[BACK] += 1
            while counters[MOVE_END] < len(background.moves):
                move = background.moves_by_end[counters[MOVE_END]]
                if background.moves[move, 1] > minute:
                    break
                state.bikes[background.moves[move, 3]] += state.loaded[move]
                counters[MOVE_END] += 1
            counters[HANDLED] = 1

        if counters[HANDLED] == 1:
            if not _work(world, state, trucks, minute):
                return LOG_FULL
            if counters[LOG] < len(world.log_minutes) and world.log_minutes[counters[LOG]] <= minute:
                state.log[counters[LOG]] = state.bikes
                counters[LOG] += 1

            # Users take bikes: first those who have walked from another station
            request = state.walk_list[minute]
            while request >= 0:
                following = state.next_in_list[request]
                _rent(world, requests, state, request, state.rented_at[request], minute, SERVED_NEARBY)
                request = following
            while counters[REQUEST] < len(requests.start) and requests.start[counters[REQUEST]] <= minute:
                request = counters[REQUEST]
                counters[REQUEST] += 1
                station = requests.origin[request]
                if _rent(world, requests, state, request, station, minute, SERVED):
                    continue
                place = _nearest_with_bikes(world, state, station)
                if place >= 0 and requests.luck[request, 2] < world.nearby_share[station, place]:
                    arrival = minute + max(1, world.nearby_minutes[station, place])
                    if arrival < world.horizon:
                        state.outcome[request] = WALKING
                        state.rented_at[request] = world.nearby[station, place]
                        state.next_in_list[request] = state.walk_list[arrival]
                        state.walk_list[arrival] = request
            while counters[AWAY] < len(background.away) and background.away[counters[AWAY], 0] <= minute:
                _, station, bikes = background.away[counters[AWAY]]
                taken = min(bikes, state.bikes[station])
                state.bikes[station] -= taken
                counters[STREET] += taken
                counters[OTHER_LOST] += bikes - taken
                counters[AWAY] += 1
            while counters[MOVE_START] < len(background.moves):
                move = counters[MOVE_START]
                if background.moves[move, 0] > minute:
                    break
                if background.moves[move, 2] >= 0:  # otherwise the bikes were on the road before the start
                    station = background.moves[move, 2]
                    state.loaded[move] = min(background.moves[move, 4], state.bikes[station])
                    state.bikes[station] -= state.loaded[move]
                counters[MOVE_START] += 1

            # A new day starts with full limits
            if minute % 1440 == 0:
                trucks.km[:] = 0
                trucks.minutes[:] = 0
            counters[HANDLED] = 2

        for truck in range(len(trucks.place)):
            if trucks.status[truck] != IDLE or trucks.until[truck] > minute:
                continue
            trucks.until[truck] = minute
            tired = trucks.km[truck] >= trucks.max_km or trucks.minutes[truck] >= trucks.max_minutes
            if trucks.on_shift[truck, minute // 60] and not tired:
                return truck
            if trucks.returns_home and trucks.place[truck] != n_stations and trucks.load[truck] == 0:
                trucks.stops[truck, 0], trucks.stop_bikes[truck, 0], trucks.n_stops[truck] = n_stations, 0, 1
                _start_next_stop(trucks, truck)
        counters[NOW] += 1
        counters[HANDLED] = 0
    return FINISHED
