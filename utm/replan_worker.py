"""
replan_worker.py
----------------
The live UTM's planner process (scripts/utm_server.py). A no-fly zone drawn in the live console makes E4
re-plan the flights it clashes with; planning routes around it on the full E-City map takes seconds of pure
Python. Done inside the server, it slows the simulation (the planner and the simulation share one Python, and
so one GIL). So the server holds those flights (hovering, or on their pads) and asks this process instead: it
keeps its own StrategicPlanner on the same map and settings (its route grids and route cache stay warm between
requests), is sent a snapshot of the server's bookings per request, decides, and returns the Decision. The
server books it if it still fits (StrategicPlanner.commit), else asks again.

It is a plain child process (python -m utm.replan_worker), not multiprocessing: that would import the server's
own module (torch and the simulator) a second time. Requests and replies are pickles on its stdin and stdout.

    planner = PlannerProcess(layout, bounds, sky.s, layers=sky.s.layers_open)
    d = planner.decide(snapshot(sky), fid, held, t, wait, grace)
    planner.close()
"""

import os
import pickle
import struct
import subprocess
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ the server's side
def snapshot(sky):
    """What decide() needs of the server's planner: its bookings (copies; take it under the server's lock)."""
    return ({k: list(v) for k, v in sky.ledger.items()}, dict(sky.current), dict(sky.plans), dict(sky.zone_keys),
            {k: set(v) for k, v in sky.exempt.items()}, set(sky.blocked))


def _send(f, obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack('<Q', len(b)) + b)
    f.flush()


def _recv(f):
    head = f.read(8)
    if len(head) < 8:
        raise EOFError('the planner process closed')
    n, = struct.unpack('<Q', head)
    return pickle.loads(f.read(n))


class PlannerProcess:
    """The planner process, started at once; it builds the layers' route grids in its own time (the first decide()
    waits for that). One request at a time; a request after the process died raises (the caller decides itself)."""

    def __init__(self, layout, bounds, settings, layers=()):
        env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get('PYTHONPATH', ''))
        flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0)     # Windows: the simulation keeps its core first
        self.proc = subprocess.Popen([sys.executable, '-m', 'utm.replan_worker'], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, cwd=ROOT, env=env, creationflags=flags)
        self.lock = threading.Lock()
        self.lock.acquire()                       # held until init and the grids are done (released by the thread)
        threading.Thread(target=self._start, args=(layout, bounds, settings, tuple(layers or ())), daemon=True).start()

    def _start(self, layout, bounds, settings, layers):
        try:
            self._ask('init', layout, bounds, settings)
            self._ask('warm', layers)
        except Exception:                         # noqa: BLE001  (decide() then raises, and the caller decides itself)
            pass
        finally:
            self.lock.release()

    def _ask(self, name, *args):
        _send(self.proc.stdin, (name, args))
        ok, out = _recv(self.proc.stdout)
        if not ok:
            raise RuntimeError(f'planner process: {out}')
        return out

    def decide(self, state, fid, held, t, wait, grace):
        with self.lock:
            return self._ask('decide', state, fid, None if held is None else tuple(map(float, held)), float(t),
                             wait, float(grace))

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:                         # noqa: BLE001
            self.proc.kill()


# ------------------------------------------------------------------ the process's side
_P = None                                         # this process's planner (init)


def init(layout, bounds, settings):
    global _P
    from utm.strategic_planner import StrategicPlanner
    _P = StrategicPlanner(layout, bounds, settings)
    return True


def warm(layers):
    """Build the layers' route grids now, so the first re-plan does not wait for them."""
    for k in layers:
        _P._grid(int(k))
    return True


def decide(state, fid, held, t, wait, grace):
    """E4's re-plan of a held flight (ContingencyManager._replan) on this process's planner set to `state`: from
    where it hovers (held: x, y, z), or filed again from its pad (held None), waiting up to `wait` s."""
    from utm.strategic_planner import FlightPlan
    p = _P
    p.ledger, p.current, p.plans, p.zone_keys, p.exempt, p.blocked = state
    p.decisions = []
    if held is not None:
        return p.replan(fid, held, t, grace)
    fp = p.plans[fid]
    p.release(fid, -np.inf)
    return p._submit(FlightPlan(fp.id, fp.start, fp.goal, fp.layer, max(fp.t_earliest, t), fp.priority, fp.operator),
                     max_delay=wait)


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr                       # a stray print must not break the replies
    from envs.route_planner import warm_up
    warm_up()                                     # compile the route search before the first request
    calls = {'init': init, 'warm': warm, 'decide': decide}
    while True:
        try:
            name, args = _recv(inp)
        except EOFError:
            return
        try:
            _send(out, (True, calls[name](*args)))
        except Exception as e:                    # noqa: BLE001  (reported to the server, which decides itself)
            _send(out, (False, f'{type(e).__name__}: {e}'))


if __name__ == '__main__':
    main()
