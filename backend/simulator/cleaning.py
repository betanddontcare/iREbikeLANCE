"""
Preparation of raw records: frozen readings, trips rebuilt without them and bikes moved by the operator.
"""

import numpy as np
from numba import njit

# A reading that repeats an earlier one is suspicious when at least this many bikes should have moved meanwhile
EXPECTED_CHANGES = 8
# The state of the whole network cannot come back after a change of this many bikes
IMPOSSIBLE_RETURN = 50


def find_frozen_readings(reading_bikes, period):
    """Mark readings in which the source repeated an old state instead of the current one.

    With hundreds of stations two readings are the same only when nothing happened between them. So a repeated
    state is frozen when many bikes usually move at that time (`period` groups readings from similar hours), or
    when it comes back after a different one.
    """
    changes = np.concatenate([[0], np.abs(np.diff(reading_bikes.astype(np.int64), axis=0)).sum(axis=1)])
    expected = np.zeros(len(changes))
    for value in np.unique(period):
        expected[period == value] = np.median(changes[period == value])

    seen = set()
    frozen = np.zeros(len(changes), dtype=bool)
    for reading, bikes in enumerate(reading_bikes):
        state = bikes.tobytes()
        if state in seen:
            frozen[reading] = expected[reading] >= EXPECTED_CHANGES or changes[reading] >= IMPOSSIBLE_RETURN
        seen.add(state)

    # The same state right after a frozen reading is still frozen, also in the quiet hours
    for reading in range(1, len(changes)):
        if frozen[reading - 1] and changes[reading] == 0:
            frozen[reading] = True
    return frozen


@njit
def rebuild_trips(bike, origin, destination, start, end, good):
    """Build the trips again, only from the good readings.

    Trips are sorted by bike and time. `start` is the last reading with the bike at the origin and `end` the first
    one with the bike at the destination. A bike seen at a station only in bad readings was not there.
    Returns the rebuilt trips and the number of the raw trip that each of them ends with.
    """
    n_readings, n_trips = len(good), len(bike)
    previous_good = np.empty(n_readings, dtype=np.int64)
    last = -1
    for reading in range(n_readings):
        if good[reading]:
            last = reading
        previous_good[reading] = last
    next_good = np.empty(n_readings, dtype=np.int64)
    following = n_readings
    for reading in range(n_readings - 1, -1, -1):
        if good[reading]:
            following = reading
        next_good[reading] = following

    result = np.empty((n_trips, 5), dtype=np.int64)
    count = 0
    here, left = -1, -1  # the last certain station of the bike and the last good reading there
    for trip in range(n_trips):
        same_bike = trip > 0 and bike[trip] == bike[trip - 1]
        if not same_bike or origin[trip] != destination[trip - 1]:
            here, left = origin[trip], previous_good[start[trip]]
            if same_bike and left < end[trip - 1]:
                left = -1  # the good readings do not tell when the bike left

        stays_known = trip + 1 < n_trips and bike[trip + 1] == bike[trip] and origin[trip + 1] == destination[trip]
        seen = next_good[end[trip]]
        if stays_known:
            certain = seen <= previous_good[start[trip + 1]]
        else:
            certain = good[end[trip]]
        if not certain:
            continue

        if here != destination[trip] and left >= 0:
            result[count] = (here, destination[trip], left, seen, trip)
            count += 1
        here = destination[trip]
        if stays_known:
            left = previous_good[start[trip + 1]]
    return result[:count]


def possible_trips(station, reading, reading_bikes):
    """Tell which trips the readings allow. A reading cannot have fewer bikes than those that trips saw there.

    `reading` is the number of the last reading before the departure, or of the first one after the arrival.
    """
    moment = reading * reading_bikes.shape[1] + station
    order = np.argsort(moment, kind='stable')
    first = np.concatenate([[True], np.diff(moment[order]) != 0])
    place = np.arange(len(order)) - np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    bikes = reading_bikes[reading, station]
    possible = np.empty(len(order), dtype=bool)
    possible[order] = (place < bikes[order]) | (bikes[order] < 0)
    return possible


def group_trips(origin, destination, start, end, tolerance=6):
    """Number the groups of bikes that went from one station to another at the same time.

    Loading takes a few minutes, so the bikes of one group may appear in neighbouring readings.
    """
    order = np.lexsort((end, start, destination, origin))
    origin, destination, start, end = (values[order] for values in (origin, destination, start, end))
    new_group = np.ones(len(order), dtype=bool)
    new_group[1:] = (
        (np.diff(origin) != 0) | (np.diff(destination) != 0)
        | (np.diff(start) > tolerance) | (np.abs(np.diff(end)) > tolerance)
    )
    group = np.empty(len(order), dtype=np.int64)
    group[order] = np.cumsum(new_group) - 1
    return group


# Edges of the classes that describe a group; the last class has no upper limit
DISTANCE_CLASSES = (0.5, 1, 1.5, 2, 3, 4, 6)                                 # km
DURATION_CLASSES = (8, 13, 18, 23, 33, 43, 58, 88, 118, 238, 718)            # minutes
BIKES_LEFT_CLASSES = (3, 5, 8, 12, 16, 20, 30)                               # at the first station, before
BIKES_FOUND_CLASSES = (1, 2, 3, 5, 9)                                        # at the other station, before
POPULARITY_CLASSES = (0.1, 0.3, 1, 3)                                        # trips a day between the stations
COMPANION_CLASSES = (1, 4, 8)                                                # bikes in other groups of the load
SMALLEST_RELOCATION = 3                                                      # bikes


def relocation_probability(groups):
    """Probability that a group of bikes was moved by the operator.

    A mixture of two profiles. Single bikes show how users ride, and groups of six or more bikes between stations
    that hardly anybody rides between show how the operator works: over a longer distance and time, from stations
    with many bikes to nearly empty ones. The share of relocations is estimated separately for groups of similar
    size, popularity of the route and number of bikes that left or arrived together (expectation-maximization).

    `groups` is a dict of arrays: bikes, distance_km, minutes, bikes_left, bikes_found, popularity, companions.
    The hour is not used on purpose: it is an independent check of the result.
    """
    bikes = groups['bikes']
    traits = [
        np.digitize(groups['distance_km'], DISTANCE_CLASSES) * (len(DURATION_CLASSES) + 1)
        + np.digitize(groups['minutes'], DURATION_CLASSES),
        np.digitize(groups['bikes_left'], BIKES_LEFT_CLASSES),
        np.digitize(groups['bikes_found'], BIKES_FOUND_CLASSES)
    ]
    sizes = [(len(DISTANCE_CLASSES) + 1) * (len(DURATION_CLASSES) + 1), len(BIKES_LEFT_CLASSES) + 1,
             len(BIKES_FOUND_CLASSES) + 1]
    users = (bikes == 1) & (groups['companions'] == 0)
    operator = (bikes >= 6) & (groups['popularity'] < POPULARITY_CLASSES[1])

    evidence = np.zeros(len(bikes))
    for trait, size in zip(traits, sizes):
        counts = [np.bincount(trait[known], minlength=size) + 0.5 for known in (operator, users)]
        evidence += np.log(counts[0] / counts[0].sum())[trait] - np.log(counts[1] / counts[1].sum())[trait]

    category = (
        np.minimum(bikes, 6) * 100
        + np.digitize(groups['companions'], COMPANION_CLASSES) * 10
        + np.digitize(groups['popularity'], POPULARITY_CLASSES)
    )
    _, category = np.unique(category, return_inverse=True)
    members = np.bincount(category)
    share = np.full(len(members), 0.5)
    for _ in range(500):
        probability = 1 / (1 + np.exp(-(evidence + np.log(share / (1 - share))[category])))
        updated = np.clip(np.bincount(category, probability) / members, 1e-6, 1 - 1e-6)
        converged = np.abs(updated - share).max() < 1e-6
        share = updated
        if converged:
            break
    return np.where(bikes >= SMALLEST_RELOCATION, probability, 0.0)
