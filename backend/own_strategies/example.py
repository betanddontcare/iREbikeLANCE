"""
An example of an own strategy. Copy this file, change the name and the rules, and choose it on the page or write its
name as `strategy` in a scenario. See docs/STRATEGIES.md.
"""

import numpy as np

from simulator.strategies import Strategy, planned_changes


class NearestNeed(Strategy):
    """Takes bikes from the nearest station with many of them to the nearest station that will soon have none."""

    name = 'Nearest need'
    many, few, load = 12, 2, 6

    def decide(self, simulation, truck):
        # Bikes at stations now, with everything that other trucks are going to do
        bikes = simulation.state.bikes + planned_changes(simulation)
        minutes = simulation.trucks.drive_minutes       # driving times between stations
        place = simulation.trucks.place[truck]          # where the truck is

        full, empty = np.nonzero(bikes >= self.many)[0], np.nonzero(bikes <= self.few)[0]
        if len(full) == 0 or len(empty) == 0:
            return 15                                   # nothing to do: ask again in 15 minutes
        source = full[np.argmin(minutes[place, full])]
        destination = empty[np.argmin(minutes[source, empty])]
        return [(source, self.load), (destination, -self.load)]     # take 6 bikes, leave 6 bikes
