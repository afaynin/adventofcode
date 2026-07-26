"""Plain-assert sanity checks (no pytest dependency). Run: python3 test_elevator_simulator.py"""
import heapq
import random

from elevator_simulator import ElevatorBusyError, Simulation, generate_people, LOBBY_FLOOR
import live_server


def test_generator_always_covers_lobby_entry_and_exit():
    for seed in range(50):
        rng = random.Random(seed)
        people = generate_people(rng, duration=5.0, arrival_rate=0.2, max_floor=10)
        assert any(p.trip_type == 'enter' for p in people), f"seed {seed}: no enter trip"
        assert any(p.trip_type == 'leave' for p in people), f"seed {seed}: no leave trip"


def test_generator_roughly_balances_enter_and_leave():
    rng = random.Random(1)
    people = generate_people(rng, duration=2000.0, arrival_rate=1.0, max_floor=10)
    enters = sum(1 for p in people if p.trip_type == 'enter')
    leaves = sum(1 for p in people if p.trip_type == 'leave')
    assert enters > 0 and leaves > 0
    ratio = enters / leaves
    assert 0.7 < ratio < 1.3, f"enter/leave ratio too skewed: {ratio}"


def test_all_trips_touch_or_avoid_lobby_per_type():
    rng = random.Random(2)
    people = generate_people(rng, duration=500.0, arrival_rate=0.5, max_floor=8)
    for p in people:
        if p.trip_type == 'enter':
            assert p.origin == LOBBY_FLOOR and p.destination != LOBBY_FLOOR
        elif p.trip_type == 'leave':
            assert p.destination == LOBBY_FLOOR and p.origin != LOBBY_FLOOR
        else:
            assert p.origin != LOBBY_FLOOR and p.destination != LOBBY_FLOOR
            assert p.origin != p.destination


def test_simulation_runs_and_completes_most_trips():
    sim = Simulation(
        num_floors=10, num_elevators=2, duration=300.0, arrival_rate=0.3,
        capacity=6, floor_travel_time=1.5, door_time=2.0, seed=42,
    )
    stats = sim.run()
    assert stats['total_people'] > 0
    assert stats['completed'] == stats['total_people'] - stats['stranded']
    assert stats['stranded'] == 0, "everyone should be delivered once time keeps advancing past arrivals"
    assert stats['avg_wait'] >= 0
    assert stats['avg_ride'] >= 0


def test_no_one_is_ever_stranded_across_many_configs():
    # Regression coverage for two elevator-scheduling deadlocks found during
    # development: a hall call sitting at the elevator's own floor that
    # capacity limits prevent from fully clearing, and a reversal that
    # collapses direction to 0 while a call still waits at that same floor.
    for num_floors in (2, 3, 10, 20):
        for num_elevators in (1, 2, 3):
            for seed in range(20):
                sim = Simulation(
                    num_floors=num_floors, num_elevators=num_elevators, duration=150.0,
                    arrival_rate=0.8, capacity=4, floor_travel_time=1.2, door_time=2.5, seed=seed,
                )
                stats = sim.run()
                assert stats['stranded'] == 0, (num_floors, num_elevators, seed, stats)


def test_two_floor_building_has_no_internal_trips():
    rng = random.Random(7)
    people = generate_people(rng, duration=300.0, arrival_rate=0.8, max_floor=2)
    assert all(p.trip_type != 'internal' for p in people)


def test_no_trips_edge_case_still_guarantees_enter_and_leave():
    rng = random.Random(3)
    people = generate_people(rng, duration=0.0001, arrival_rate=0.01, max_floor=10)
    assert any(p.trip_type == 'enter' for p in people)
    assert any(p.trip_type == 'leave' for p in people)


def _drain(sim):
    while sim.events:
        t, _, kind, data = heapq.heappop(sim.events)
        sim.now = t
        if kind == 'arrival':
            sim._handle_arrival(data)
        elif kind == 'elevator_arrive':
            sim._handle_elevator_arrive(data)
        elif kind == 'elevator_depart':
            sim._handle_elevator_depart(data)


def test_reposition_moves_an_idle_elevator():
    sim = Simulation(
        num_floors=5, num_elevators=1, duration=0.0001, arrival_rate=0.0001,
        capacity=4, floor_travel_time=1.0, door_time=1.0, seed=1,
    )
    sim.run()  # drains the tiny forced enter/leave trips, leaving the elevator idle
    elevator = sim.elevators[0]
    assert sim.is_idle(elevator)

    sim.request_reposition(0, 4)
    _drain(sim)

    assert elevator.current_floor == 4
    assert sim.is_idle(elevator)


def test_reposition_rejects_a_busy_elevator():
    sim = Simulation(
        num_floors=5, num_elevators=1, duration=0.0001, arrival_rate=0.0001,
        capacity=4, floor_travel_time=1.0, door_time=1.0, seed=1,
    )
    sim.run()
    sim.request_reposition(0, 5)  # kicks off a multi-floor trip; elevator is now busy
    try:
        sim.request_reposition(0, 2)
        assert False, "expected ElevatorBusyError while elevator is mid-trip"
    except ElevatorBusyError:
        pass


def test_reposition_rejects_bad_floor_and_bad_elevator_id():
    sim = Simulation(
        num_floors=5, num_elevators=1, duration=0.0001, arrival_rate=0.0001,
        capacity=4, floor_travel_time=1.0, door_time=1.0, seed=1,
    )
    sim.run()
    try:
        sim.request_reposition(0, 99)
        assert False, "expected ValueError for out-of-range floor"
    except ValueError:
        pass
    try:
        sim.request_reposition(7, 2)
        assert False, "expected ValueError for unknown elevator id"
    except ValueError:
        pass


def test_live_building_snapshot_shape_and_reposition():
    building = live_server.LiveBuilding(
        num_floors=6, num_elevators=2, arrival_rate=0.0001, capacity=4,
        floor_travel_time=1.0, door_time=1.0, speed=1.0, seed=1,
    )
    status = building.status_snapshot()
    assert status['min_floor'] == 1 and status['max_floor'] == 6
    assert len(status['elevators']) == 2
    for e in status['elevators']:
        assert set(e) >= {'id', 'current_floor', 'direction', 'moving', 'idle',
                           'capacity', 'passengers', 'car_calls', 'up_calls', 'down_calls'}
        assert e['idle'] is True

    elevator = building.request_reposition(0, 6)
    assert elevator.car_calls == {6}
    assert not building.is_idle(elevator)
    try:
        building.request_reposition(0, 3)
        assert False, "expected ElevatorBusyError while mid-trip"
    except ElevatorBusyError:
        pass


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f"OK: {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
