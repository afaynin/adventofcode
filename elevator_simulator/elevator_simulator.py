"""Discrete-event elevator simulator over a continuous time interval.

People arrive at random (continuous, exponentially-distributed) times and
request a trip between two floors. The first floor acts as the building's
lobby: every trip either starts there (entering the building), ends there
(leaving the building), or - occasionally, with roughly equal odds relative
to entering/leaving - moves between two upper floors. At least one "enter"
and one "leave" trip is guaranteed per run, however short.

Run `python3 elevator_simulator.py --help` for configurable options.
"""
import argparse
import heapq
import itertools
import random
from dataclasses import dataclass, field
from typing import Optional


LOBBY_FLOOR = 1


@dataclass
class Person:
    id: int
    arrival_time: float
    origin: int
    destination: int
    trip_type: str  # "enter", "leave", or "internal"
    board_time: Optional[float] = None
    alight_time: Optional[float] = None

    @property
    def direction(self) -> int:
        return 1 if self.destination > self.origin else -1


def generate_people(rng, duration, arrival_rate, max_floor,
                     enter_prob=0.4, leave_prob=0.4):
    """Poisson-arrival trip generator satisfying the lobby-traffic rule."""
    people = []
    t = 0.0
    pid = 0
    while True:
        t += rng.expovariate(arrival_rate)
        if t > duration:
            break
        people.append(_make_trip(rng, pid, t, max_floor, enter_prob, leave_prob))
        pid += 1

    if not people:
        # Guarantee coverage even in a window too short for any arrival.
        people = [
            Person(0, duration * rng.random(), LOBBY_FLOOR,
                   rng.randint(LOBBY_FLOOR + 1, max_floor), 'enter'),
            Person(1, duration * rng.random(),
                   rng.randint(LOBBY_FLOOR + 1, max_floor), LOBBY_FLOOR, 'leave'),
        ]
        people.sort(key=lambda p: p.arrival_time)
        return people

    if not any(p.trip_type == 'enter' for p in people):
        p = people[0]
        p.origin, p.destination, p.trip_type = (
            LOBBY_FLOOR, rng.randint(LOBBY_FLOOR + 1, max_floor), 'enter')
    if not any(p.trip_type == 'leave' for p in people):
        candidates = [p for p in people if p.trip_type != 'enter']
        if candidates:
            p = candidates[0]
            p.origin, p.destination, p.trip_type = (
                rng.randint(LOBBY_FLOOR + 1, max_floor), LOBBY_FLOOR, 'leave')
        else:
            # Every existing trip is the forced 'enter' trip; add a matching leave trip.
            new_id = max(p.id for p in people) + 1
            people.append(Person(new_id, duration * rng.random(),
                                  rng.randint(LOBBY_FLOOR + 1, max_floor), LOBBY_FLOOR, 'leave'))
            people.sort(key=lambda p: p.arrival_time)
    return people


def _make_trip(rng, pid, t, max_floor, enter_prob, leave_prob):
    # An "internal" (upper-floor to upper-floor) trip needs two distinct
    # non-lobby floors, so it's only possible with 3+ floors total.
    has_internal_option = max_floor - LOBBY_FLOOR >= 2
    r = rng.random()
    if not has_internal_option:
        r *= (enter_prob + leave_prob)
    if r < enter_prob:
        origin, destination, trip_type = LOBBY_FLOOR, rng.randint(LOBBY_FLOOR + 1, max_floor), 'enter'
    elif r < enter_prob + leave_prob:
        origin, destination, trip_type = rng.randint(LOBBY_FLOOR + 1, max_floor), LOBBY_FLOOR, 'leave'
    else:
        origin = rng.randint(LOBBY_FLOOR + 1, max_floor)
        destination = rng.randint(LOBBY_FLOOR + 1, max_floor)
        while destination == origin:
            destination = rng.randint(LOBBY_FLOOR + 1, max_floor)
        trip_type = 'internal'
    return Person(pid, t, origin, destination, trip_type)


@dataclass
class Elevator:
    id: int
    floor_travel_time: float
    door_time: float
    capacity: int
    current_floor: int = LOBBY_FLOOR
    direction: int = 0  # -1 down, 0 idle, 1 up
    moving: bool = False
    passengers: list = field(default_factory=list)
    car_calls: set = field(default_factory=set)
    up_calls: set = field(default_factory=set)
    down_calls: set = field(default_factory=set)
    busy_time: float = 0.0


class ElevatorBusyError(Exception):
    """Raised when a reposition is requested for an elevator that isn't idle."""


class ElevatorController:
    """Shared building/elevator state and LOOK-style dispatch logic.

    Holds the event queue, floor queues, and elevators, and knows how to
    route hall calls, sweep floors, and board/alight passengers. It does
    NOT know how time advances - that's up to a subclass: `Simulation` below
    resolves everything instantly in one batch, while `live_server.LiveBuilding`
    paces the same event queue against the wall clock instead.
    """

    def __init__(self, num_floors, num_elevators, capacity, floor_travel_time,
                 door_time, verbose=False):
        if num_floors < 2:
            raise ValueError("a building needs at least 2 floors to simulate an elevator")
        self.min_floor = LOBBY_FLOOR
        self.max_floor = num_floors
        self.verbose = verbose
        self.now = 0.0
        self.events = []
        self._seq = itertools.count()
        self.floor_queues = {f: [] for f in range(self.min_floor, self.max_floor + 1)}
        self.elevators = [
            Elevator(i, floor_travel_time, door_time, capacity)
            for i in range(num_elevators)
        ]
        self.completed = []

    def schedule(self, time, kind, data):
        heapq.heappush(self.events, (time, next(self._seq), kind, data))

    def log(self, msg):
        if self.verbose:
            print(f"[t={self.now:7.2f}] {msg}")

    def is_idle(self, elevator):
        return (not elevator.moving and elevator.direction == 0
                and not elevator.passengers and not elevator.car_calls
                and not elevator.up_calls and not elevator.down_calls)

    def request_reposition(self, elevator_id, floor):
        """Send an idle elevator to `floor` with no passengers involved.

        Only legal while the elevator is idle (this is "down time" repositioning,
        e.g. pre-staging a car for expected demand) - an elevator already
        serving calls can't be redirected out from under its passengers.
        """
        try:
            elevator = self.elevators[elevator_id]
        except IndexError:
            raise ValueError(f"no elevator with id {elevator_id}")
        if not (self.min_floor <= floor <= self.max_floor):
            raise ValueError(f"floor {floor} is outside [{self.min_floor}, {self.max_floor}]")
        if not self.is_idle(elevator):
            raise ElevatorBusyError(f"elevator {elevator_id} is busy; can only reposition while idle")
        if floor != elevator.current_floor:
            elevator.car_calls.add(floor)
            self._decide_next_move(elevator)
        return elevator

    # -- event handlers --------------------------------------------------
    def _handle_arrival(self, person):
        self.log(f"Person {person.id:3d} arrives at floor {person.origin} "
                  f"wanting floor {person.destination} ({person.trip_type})")
        self.floor_queues[person.origin].append(person)
        direction = person.direction
        elevator = min(self.elevators, key=lambda e: self._eta(e, person.origin, direction))
        if direction == 1:
            elevator.up_calls.add(person.origin)
        else:
            elevator.down_calls.add(person.origin)
        if not elevator.moving:
            self._decide_next_move(elevator)

    def _handle_elevator_arrive(self, elevator):
        elevator.current_floor += elevator.direction
        f = elevator.current_floor
        stop_here = (
            f in elevator.car_calls
            or (elevator.direction == 1 and f in elevator.up_calls)
            or (elevator.direction == -1 and f in elevator.down_calls)
        )
        if stop_here:
            self._service_floor(elevator, f)
        else:
            self._decide_next_move(elevator)

    def _handle_elevator_depart(self, elevator):
        self._decide_next_move(elevator)

    # -- elevator logic ----------------------------------------------------
    def _eta(self, elevator, floor, direction):
        idle_and_empty = (not elevator.moving and not elevator.passengers
                           and not elevator.car_calls and not elevator.up_calls
                           and not elevator.down_calls)
        if idle_and_empty:
            return abs(elevator.current_floor - floor)
        if elevator.direction == direction:
            if direction == 1 and floor >= elevator.current_floor:
                return floor - elevator.current_floor
            if direction == -1 and floor <= elevator.current_floor:
                return elevator.current_floor - floor
        # Elevator must finish its current sweep before it can come back.
        return (self.max_floor - self.min_floor) + abs(elevator.current_floor - floor)

    def _decide_next_move(self, elevator):
        f = elevator.current_floor
        all_calls = elevator.car_calls | elevator.up_calls | elevator.down_calls
        if not all_calls:
            elevator.direction = 0
            elevator.moving = False
            return
        if elevator.direction == 0:
            target = min(all_calls, key=lambda c: abs(c - f))
            if target == f:
                # A call sits at the current floor. Commit to a real
                # direction (matching the call, or the remaining calls if
                # this is a lingering car call) before servicing it - if it
                # can't be fully cleared (e.g. capacity is full), staying at
                # direction 0 would keep re-selecting this same floor forever.
                if f in elevator.up_calls:
                    elevator.direction = 1
                elif f in elevator.down_calls:
                    elevator.direction = -1
                else:
                    elevator.direction = (
                        1 if any(c > f for c in all_calls)
                        else -1 if any(c < f for c in all_calls)
                        else 0
                    )
                self._service_floor(elevator, f)
                return
            elevator.direction = 1 if target > f else -1
            reversed_here = False
        else:
            reversed_here = False
            if elevator.direction == 1 and not any(c > f for c in all_calls):
                elevator.direction = -1 if any(c < f for c in all_calls) else 0
                reversed_here = True
            elif elevator.direction == -1 and not any(c < f for c in all_calls):
                elevator.direction = 1 if any(c > f for c in all_calls) else 0
                reversed_here = True

        if elevator.direction == 0:
            if reversed_here:
                # Direction collapsed to 0 because there were no calls above
                # or below - the only calls left (all_calls is non-empty
                # here) must sit exactly at f. Service them instead of
                # idling, or they'd be stranded forever.
                if f in elevator.up_calls:
                    elevator.direction = 1
                elif f in elevator.down_calls:
                    elevator.direction = -1
                else:
                    elevator.direction = 1
                self._service_floor(elevator, f)
                return
            elevator.moving = False
            return

        if reversed_here:
            # A reversal can land exactly on the current floor with a call in
            # the new direction (e.g. a hall call at the turnaround floor) -
            # recheck before moving away, or it would be skipped forever. A
            # lingering call at f that DIDN'T just cause a reversal (e.g. one
            # left unresolved because capacity was full) must not retrigger
            # here - it'll be picked up on a future sweep once capacity frees.
            stop_here = (
                f in elevator.car_calls
                or (elevator.direction == 1 and f in elevator.up_calls)
                or (elevator.direction == -1 and f in elevator.down_calls)
            )
            if stop_here:
                self._service_floor(elevator, f)
                return

        elevator.moving = True
        self.schedule(self.now + elevator.floor_travel_time, 'elevator_arrive', elevator)

    def _service_floor(self, elevator, f):
        elevator.moving = True
        alighting = [p for p in elevator.passengers if p.destination == f]
        for p in alighting:
            elevator.passengers.remove(p)
            p.alight_time = self.now + elevator.door_time
            self.completed.append(p)
            self.log(f"Elevator {elevator.id} drops person {p.id:3d} at floor {f}")
        elevator.car_calls.discard(f)

        waiting = self.floor_queues[f]
        boarded = []
        board_direction = elevator.direction
        for p in list(waiting):
            if len(elevator.passengers) + len(boarded) >= elevator.capacity:
                break
            if board_direction == 0 or p.direction == board_direction:
                boarded.append(p)
        for p in boarded:
            waiting.remove(p)
            elevator.passengers.append(p)
            elevator.car_calls.add(p.destination)
            p.board_time = self.now + elevator.door_time
            self.log(f"Elevator {elevator.id} picks up person {p.id:3d} at floor {f} "
                      f"-> floor {p.destination}")

        if not any(w.direction == 1 for w in waiting):
            elevator.up_calls.discard(f)
        if not any(w.direction == -1 for w in waiting):
            elevator.down_calls.discard(f)

        self.schedule(self.now + elevator.door_time, 'elevator_depart', elevator)


class Simulation(ElevatorController):
    """Batch mode: pre-generates every trip and resolves the whole run instantly."""

    def __init__(self, num_floors, num_elevators, duration, arrival_rate,
                 capacity, floor_travel_time, door_time, seed=None, verbose=False):
        super().__init__(num_floors, num_elevators, capacity, floor_travel_time,
                          door_time, verbose)
        self.duration = duration
        self.rng = random.Random(seed)
        self.people = generate_people(self.rng, duration, arrival_rate, num_floors)

    def run(self):
        for person in self.people:
            self.schedule(person.arrival_time, 'arrival', person)
        while self.events:
            time, _, kind, data = heapq.heappop(self.events)
            self.now = time
            if kind == 'arrival':
                self._handle_arrival(data)
            elif kind == 'elevator_arrive':
                self._handle_elevator_arrive(data)
            elif kind == 'elevator_depart':
                self._handle_elevator_depart(data)
        return self._summary()

    # -- reporting -----------------------------------------------------------
    def _summary(self):
        by_type = {'enter': 0, 'leave': 0, 'internal': 0}
        for p in self.people:
            by_type[p.trip_type] += 1

        waits = [p.board_time - p.arrival_time for p in self.completed if p.board_time is not None]
        rides = [p.alight_time - p.board_time for p in self.completed
                 if p.board_time is not None and p.alight_time is not None]
        stranded = len(self.people) - len(self.completed)

        traffic = {f: 0 for f in range(self.min_floor, self.max_floor + 1)}
        for p in self.people:
            traffic[p.origin] += 1
            traffic[p.destination] += 1

        return {
            'total_people': len(self.people),
            'by_type': by_type,
            'completed': len(self.completed),
            'stranded': stranded,
            'avg_wait': sum(waits) / len(waits) if waits else 0.0,
            'avg_ride': sum(rides) / len(rides) if rides else 0.0,
            'traffic_by_floor': traffic,
        }


def print_summary(stats, num_floors):
    print("\n=== Simulation summary ===")
    print(f"Total trips generated : {stats['total_people']}")
    print(f"  entering building   : {stats['by_type']['enter']}")
    print(f"  leaving building    : {stats['by_type']['leave']}")
    print(f"  internal (floor<->floor): {stats['by_type']['internal']}")
    print(f"Trips completed       : {stats['completed']}")
    print(f"Trips stranded at end : {stats['stranded']}")
    print(f"Average wait time     : {stats['avg_wait']:.2f}")
    print(f"Average ride time     : {stats['avg_ride']:.2f}")
    print("Traffic by floor (visits as origin or destination):")
    for f in range(1, num_floors + 1):
        marker = " (lobby)" if f == LOBBY_FLOOR else ""
        print(f"  floor {f:2d}{marker}: {stats['traffic_by_floor'][f]}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Simulate people entering, leaving, and moving through a "
                    "building over a continuous elevator-served time interval.")
    parser.add_argument('--floors', type=int, default=10, help='number of floors (default: 10)')
    parser.add_argument('--elevators', type=int, default=1, help='number of elevators (default: 1)')
    parser.add_argument('--duration', type=float, default=480.0,
                         help='length of the simulated time interval (default: 480)')
    parser.add_argument('--arrival-rate', type=float, default=0.5,
                         help='average person arrivals per time unit (default: 0.5)')
    parser.add_argument('--capacity', type=int, default=8, help='elevator capacity (default: 8)')
    parser.add_argument('--floor-travel-time', type=float, default=2.0,
                         help='time for an elevator to move one floor (default: 2.0)')
    parser.add_argument('--door-time', type=float, default=3.0,
                         help='time doors stay open to board/alight (default: 3.0)')
    parser.add_argument('--seed', type=int, default=None, help='random seed for reproducibility')
    parser.add_argument('--verbose', action='store_true', help='print a per-event log')
    return parser.parse_args()


def main():
    args = parse_args()
    sim = Simulation(
        num_floors=args.floors,
        num_elevators=args.elevators,
        duration=args.duration,
        arrival_rate=args.arrival_rate,
        capacity=args.capacity,
        floor_travel_time=args.floor_travel_time,
        door_time=args.door_time,
        seed=args.seed,
        verbose=args.verbose,
    )
    stats = sim.run()
    print_summary(stats, args.floors)


if __name__ == '__main__':
    main()
