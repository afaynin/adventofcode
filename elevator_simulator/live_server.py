"""Real-time HTTP API for the elevator simulator.

Runs the same LOOK-scheduled elevator model as elevator_simulator.py, but
paced against the wall clock (instead of resolved instantly) so there is a
live "current state" to query, and exposes it over a small stdlib-only JSON
API. People keep arriving indefinitely via the same Poisson-arrival /
lobby-traffic rule while the server runs.

Endpoints:
  GET  /status                       building/clock overview
  GET  /elevators                    state of every elevator
  GET  /elevators/<id>                state of one elevator
  POST /elevators/<id>/move  {"floor": N}   reposition an idle elevator

A reposition command only succeeds while the target elevator is idle (no
passengers, no pending calls) - that's the "down time" an operator can use
to pre-stage a car, same as a real building's manual/attendant mode. An
elevator mid-trip rejects the command with 409 rather than abandoning
passengers or calls it has already committed to.

Run `python3 live_server.py --help` for configurable options.
"""
import argparse
import heapq
import itertools
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from elevator_simulator import ElevatorBusyError, ElevatorController, _make_trip

POLL_INTERVAL = 0.05  # seconds; how often the driver thread re-checks the queue/stop flag


class LiveBuilding(ElevatorController):
    """Paces the shared elevator dispatch logic against the wall clock.

    `speed` is simulated time units per real second, so a person generated
    with an inter-arrival gap of 2.0 (time units) actually shows up
    2.0/speed real seconds later. All state is guarded by `self.lock` since
    the driver thread and HTTP handler threads touch it concurrently.
    """

    def __init__(self, num_floors, num_elevators, arrival_rate, capacity,
                 floor_travel_time, door_time, speed=1.0, seed=None, verbose=False):
        super().__init__(num_floors, num_elevators, capacity, floor_travel_time,
                          door_time, verbose)
        self.arrival_rate = arrival_rate
        self.speed = speed
        self.rng = random.Random(seed)
        self.lock = threading.RLock()
        self._next_person_id = 0
        self._stop = threading.Event()
        self._thread = None
        self._wall_origin = None  # wall-clock time.monotonic() matching sim time 0

    def start(self):
        with self.lock:
            self._schedule_next_arrival(self.now)
        self._wall_origin = time.monotonic()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _schedule_next_arrival(self, after):
        t = after + self.rng.expovariate(self.arrival_rate)
        person = _make_trip(self.rng, self._next_person_id, t, self.max_floor, 0.4, 0.4)
        self._next_person_id += 1
        self.schedule(t, 'arrival', person)

    def _run_loop(self):
        while not self._stop.is_set():
            with self.lock:
                next_time = self.events[0][0] if self.events else None
            if next_time is None:
                time.sleep(POLL_INTERVAL)
                continue
            wall_target = self._wall_origin + next_time / self.speed
            delay = wall_target - time.monotonic()
            if delay > 0:
                time.sleep(min(delay, POLL_INTERVAL))
                continue
            with self.lock:
                if not self.events or self.events[0][0] > next_time:
                    continue  # a reposition or new arrival changed the queue while we slept
                t, _, kind, data = heapq.heappop(self.events)
                self.now = t
                if kind == 'arrival':
                    self._handle_arrival(data)
                    self._schedule_next_arrival(t)
                elif kind == 'elevator_arrive':
                    self._handle_elevator_arrive(data)
                elif kind == 'elevator_depart':
                    self._handle_elevator_depart(data)

    # -- snapshots for the API ------------------------------------------
    def elevator_snapshot(self, elevator):
        return {
            'id': elevator.id,
            'current_floor': elevator.current_floor,
            'direction': elevator.direction,
            'moving': elevator.moving,
            'idle': self.is_idle(elevator),
            'capacity': elevator.capacity,
            'passengers': len(elevator.passengers),
            'car_calls': sorted(elevator.car_calls),
            'up_calls': sorted(elevator.up_calls),
            'down_calls': sorted(elevator.down_calls),
        }

    def status_snapshot(self):
        return {
            'now': self.now,
            'min_floor': self.min_floor,
            'max_floor': self.max_floor,
            'waiting_by_floor': {f: len(q) for f, q in self.floor_queues.items()},
            'completed_trips': len(self.completed),
            'elevators': [self.elevator_snapshot(e) for e in self.elevators],
        }


def _json_response(handler, status, payload):
    body = json.dumps(payload).encode('utf-8')
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(building):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # keep stdout clean; use --verbose on the building for sim events

        def do_GET(self):
            parts = [p for p in self.path.split('/') if p]
            with building.lock:
                if parts == ['status']:
                    _json_response(self, 200, building.status_snapshot())
                elif parts == ['elevators']:
                    _json_response(self, 200, [building.elevator_snapshot(e) for e in building.elevators])
                elif len(parts) == 2 and parts[0] == 'elevators' and parts[1].isdigit():
                    idx = int(parts[1])
                    if 0 <= idx < len(building.elevators):
                        _json_response(self, 200, building.elevator_snapshot(building.elevators[idx]))
                    else:
                        _json_response(self, 404, {'error': f'no elevator with id {idx}'})
                else:
                    _json_response(self, 404, {'error': 'not found'})

        def do_POST(self):
            parts = [p for p in self.path.split('/') if p]
            if len(parts) == 3 and parts[0] == 'elevators' and parts[1].isdigit() and parts[2] == 'move':
                length = int(self.headers.get('Content-Length', 0))
                raw = self.rfile.read(length) if length else b'{}'
                try:
                    body = json.loads(raw or b'{}')
                    floor = int(body['floor'])
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    _json_response(self, 400, {'error': 'body must be JSON with an integer "floor"'})
                    return
                idx = int(parts[1])
                with building.lock:
                    try:
                        elevator = building.request_reposition(idx, floor)
                    except ElevatorBusyError as exc:
                        _json_response(self, 409, {'error': str(exc)})
                        return
                    except ValueError as exc:
                        _json_response(self, 400, {'error': str(exc)})
                        return
                    _json_response(self, 200, building.elevator_snapshot(elevator))
            else:
                _json_response(self, 404, {'error': 'not found'})

    return Handler


def parse_args():
    parser = argparse.ArgumentParser(
        description="Serve a live, real-time-paced elevator simulation over a small JSON API.")
    parser.add_argument('--host', default='127.0.0.1', help='bind host (default: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8000, help='bind port (default: 8000)')
    parser.add_argument('--floors', type=int, default=10, help='number of floors (default: 10)')
    parser.add_argument('--elevators', type=int, default=2, help='number of elevators (default: 2)')
    parser.add_argument('--arrival-rate', type=float, default=0.2,
                         help='average person arrivals per simulated time unit (default: 0.2)')
    parser.add_argument('--capacity', type=int, default=8, help='elevator capacity (default: 8)')
    parser.add_argument('--floor-travel-time', type=float, default=2.0,
                         help='simulated time for an elevator to move one floor (default: 2.0)')
    parser.add_argument('--door-time', type=float, default=3.0,
                         help='simulated time doors stay open to board/alight (default: 3.0)')
    parser.add_argument('--speed', type=float, default=1.0,
                         help='simulated time units per real second (default: 1.0)')
    parser.add_argument('--seed', type=int, default=None, help='random seed for reproducibility')
    parser.add_argument('--verbose', action='store_true', help='print a per-event log to stdout')
    return parser.parse_args()


def main():
    args = parse_args()
    building = LiveBuilding(
        num_floors=args.floors,
        num_elevators=args.elevators,
        arrival_rate=args.arrival_rate,
        capacity=args.capacity,
        floor_travel_time=args.floor_travel_time,
        door_time=args.door_time,
        speed=args.speed,
        seed=args.seed,
        verbose=args.verbose,
    )
    building.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(building))
    print(f"Serving live elevator simulation on http://{args.host}:{args.port} "
          f"({args.floors} floors, {args.elevators} elevator(s), speed={args.speed}x)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        building.stop()


if __name__ == '__main__':
    main()
