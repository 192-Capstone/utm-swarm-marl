"""
wire_response.py
----------------
The UTM's answer to wires the drones report (step 3 of wire sensing). The drones' wire guards
(modules/wire_guard.py, share on) report the wire points they see; the UTM learns them as wires on its map
(utm/wires.py wire_from_points: a report close to a wire it already knows makes that wire longer; any other
starts a new one) and then looks after the flights a learned wire is in the way of: one whose climb from its pad or
descent to it would go through the wire, which its wire guard will not allow (it would hover there, safely, until
its time runs out). A wire is in a flight's way at a pad when it runs over the pad at or under the flight's cruise
height (above it, the flight passes under).

  1 repad     a flight still waiting on its pad, with a learned wire over its take-off or landing pad: booked
              again from / to the nearest clear pad (any pad of the scenario within reach_m, at least clear_m from
              every learned wire; else clear free ground). It never meets the wire.
  2 slide     a drone that has hovered stuck_s at its take-off pad under a learned wire: it slides sideways at
              its height (it is under the wire) to the nearest clear spot, and is re-planned from there (climb,
              route, landing as usual). No clear spot, or not there within slide_s: back down on its pad (called off).
  3 slide in  a flying drone with a learned wire over its landing pad: it is re-planned to land at the nearest
              clear spot beside the wire; if there is room under the wire (its lowest point minus the wire guard's
              clearance leaves SLIDE_Z_M over the pad) it does not land there but, once down low beside the wire,
              slides in under it to its own pad and lands there. No room: it lands at the nearest clear pad (or
              spot) instead.
  A re-plan the Planner refuses (other flights booked in the way: an airborne drone cannot be given a delay) is
  tried again every retry_s. The Planner's map is left as it is (walls=False): a learned wire across the map would
  otherwise close every layer it reaches, though the drones' wire guards take them under or over it.

History (crop, seed 21, 64 flights, wires 3-6 m, wire guard alone 57 arrived): re-planning every take-off under a
wire, 45; learned wires as walls, 49; landings only, tried once, 56 (the 10 failures: refused for traffic, never
retried; the stuck take-offs never re-planned).

    resp = WireResponder(sky, free_at, pads)                  # free_at(x, y): free ground; pads: [(x, y)]
    resp.learn(points)                                        # each report's points (k, 3)
    for i, what, x in resp.check(t, flights):                 # flights: [Flight(...)]
        ...                                                   # see check()
"""

import contextlib
from dataclasses import dataclass

import numpy as np

from utm.strategic_planner import FlightPlan
from utm.wires import wire_from_points

JOIN_M = 1.0                      # m: a report this close (horizontally) to a learned wire's line belongs to it
GAP_M = 5.0                       # m: ... if it also starts within this of the wire's ends (the next stretch of it)
HALF_M = 2.0                      # m: a learned wire is over a pad within this of its line (sensor noise, sag)
CLEAR_M = HALF_M + 1.0            # m: a moved landing spot is at least this far from every learned wire's line
REACH_M = 12.0                    # m: how far a landing spot may move
STEP_M = 0.25
NEAR_PAD_M = 3.0                  # m: a drone this close to its take-off pad is still taking off
BELOW_CRUISE_M = 0.5              # m: ... and has not climbed to within this of its cruise height
STUCK_S = 8.0                     # s: ... for this long: stuck under the wire (not just climbing past it)
RETRY_S = 5.0                     # s: a refused re-plan is tried again after this
SLIDE_S = 20.0                    # s: a sliding drone not at its clear spot by then is called off
AT_SPOT_M = 0.7                   # m: a sliding drone this close to its clear spot is there
SLIDE_Z_M = 1.3                   # m: height a drone slides in under a wire to its landing pad
WIRE_CLEAR_M = 1.2                # m: the wire guard's clearance (clear_m 1.0 + margin 0.2) under a wire
LOW_M = 2.2                       # m: a landing drone this low beside the wire slides in
N_SPOTS = 4                       # landing spots tried per attempt, nearest first, at least SPOT_GAP_M apart
SPOT_GAP_M = 2.0


def along(w, xy):
    """The points xy (k, 2) lie along wire w: within JOIN_M of its (straight) line, and within GAP_M of it."""
    a, b = (np.asarray(q, dtype=float) for q in (w.points[0], w.points[-1]))
    u = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
    rel = np.asarray(xy, dtype=float) - a
    off = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    return bool(np.all(off < JOIN_M)) and min(w.distance(q) for q in xy) < GAP_M


@dataclass
class Flight:
    """What the UTM knows of a flight now (from its telemetry and its booking)."""
    index: int                    # the drone's index in the simulation
    fid: str                      # its booking id
    position: tuple               # (x, y, z) reported
    start: tuple                  # its take-off pad (x, y)
    goal: tuple                   # its landing pad (x, y)
    cruise_z: float               # its booked cruise height
    flying: bool                  # airborne (not waiting on its pad, landed or crashed)
    waiting: bool = False         # still on its pad, not yet departed (and not called off)


class WireResponder:
    def __init__(self, sky, free_at, pads=(), clear_m=CLEAR_M, reach_m=REACH_M, walls=False, takeoff=True,
                 repad=True, slide_in=True, stuck_s=STUCK_S, retry_s=RETRY_S, slide_s=SLIDE_S):
        """free_at(x, y): free ground (a landing spot); pads: the scenario's pads (x, y), the first choice for a
        flight moved off a wire. walls: give learned wires to the Planner (off: see the module docstring).
        takeoff (2), repad (1), slide_in (3): each answer on or off."""
        self.sky, self.free_at, self.clear_m, self.reach_m = sky, free_at, clear_m, reach_m
        # whose Planner re-books a flight: the one UTM, or (sky a utm/federation.py FederatedUTM) its own provider's
        self.planner_of = getattr(sky, 'planner_of', None) or (lambda fid: sky)
        self.pads = sorted({(round(float(x), 3), round(float(y), 3)) for x, y in pads})
        self.walls, self.takeoff, self.repad, self.slide_in = walls, takeoff, repad, slide_in
        self.stuck_s, self.retry_s, self.slide_s = stuck_s, retry_s, slide_s
        self.base = list(sky.wires)               # the wires the UTM knew before any report
        self.points = []                          # per learned wire: all its reported points (k, 3)
        self.wires = []
        self.done = set()                         # (flight id, reason) answered already
        self.next_try = {}                        # (flight id, reason) -> time of the next try after a refusal
        self.since = {}                           # flight id -> since when it hovers under a wire at its pad
        self.sliding = {}                         # flight id -> (clear spot (x, y), since)
        self.slide_to = {}                        # flight id -> its own pad (x, y), slid in to from beside the wire
        self.stats = {'reports': 0, 'wires': 0, 'repad': 0, 'slide': 0, 'takeoff': 0, 'landing': 0,
                      'slide_in': 0, 'back_to_pad': 0, 'failed': 0, 'retries': 0}
        self.failures = []                        # (t, flight id, why): the tries that did not work

    # ------------------------------------------------------------------ learning
    def learn(self, points):
        """One report: its points join the learned wire they lie along, else start a new one."""
        p = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(p) == 0:
            return
        self.stats['reports'] += 1
        for k, w in enumerate(self.wires):
            if w is not None and along(w, p[:, :2]):
                self.points[k] = np.vstack([self.points[k], p])
                self.wires[k] = wire_from_points(self.points[k], half=HALF_M) or w
                break
        else:
            self.points.append(p)
            self.wires.append(wire_from_points(p, half=HALF_M))
        if self.walls:
            self.sky.wires = self.base + [w for w in self.wires if w is not None]
            self.sky.add_wires([])                # the maps change: drop the Planner's cached ones
        self.stats['wires'] = sum(w is not None for w in self.wires)

    def under(self, xy):
        """A learned wire runs over xy (within its corridor)."""
        return any(w is not None and w.covers(xy) for w in self.wires)

    def blocks(self, xy, cruise_z):
        """A learned wire over xy is in the way of a flight cruising at cruise_z: it climbs or descends there through
        the wire's band (a wire above the cruise height is not: the flight passes under it)."""
        return any(w is not None and w.covers(xy) and cruise_z > w.z_lo for w in self.wires)

    def clear(self, q):
        """q is at least clear_m from every learned wire."""
        return all(w is None or w.distance(q) >= self.clear_m for w in self.wires)

    def landing_spots(self, xy, n=N_SPOTS):
        """Up to n free spots at least clear_m from every learned wire, within reach_m of xy, nearest first and at
        least SPOT_GAP_M apart."""
        def ok(q):
            return self.free_at(*q) and self.clear(q)
        out = [tuple(xy)] if ok(xy) else []
        for r in np.arange(STEP_M, self.reach_m + 1e-9, STEP_M):
            for a in np.linspace(0.0, 2.0 * np.pi, max(int(2.0 * np.pi * r / STEP_M), 8), endpoint=False):
                if len(out) >= n:
                    return out
                q = (xy[0] + r * np.cos(a), xy[1] + r * np.sin(a))
                if ok(q) and all(np.hypot(q[0] - p[0], q[1] - p[1]) >= SPOT_GAP_M for p in out):
                    out.append(q)
        return out

    def landing_spot(self, xy):
        """The nearest free spot at least clear_m from every learned wire, within reach_m of xy, or None."""
        spots = self.landing_spots(xy, 1)
        return spots[0] if spots else None

    def other_pads(self, xy, n=N_SPOTS):
        """Up to n places instead of pad xy: the scenario's pads within reach_m clear of every learned wire, nearest
        first, then clear free ground."""
        near = sorted((np.hypot(p[0] - xy[0], p[1] - xy[1]), p) for p in self.pads)
        out = [p for d, p in near if 1e-6 < d <= self.reach_m and self.clear(p)][:n]
        return out + [q for q in self.landing_spots(xy, n) if q not in out][:max(0, n - len(out))]

    def room_under(self, xy):
        """A drone can slide in at SLIDE_Z_M under every learned wire over xy, keeping the wire guard's clearance
        (a learned wire's band starts 1 m under the lowest point reported)."""
        return all(w.z_lo + 1.0 - WIRE_CLEAR_M >= SLIDE_Z_M for w in self.wires if w is not None and w.covers(xy))

    def open_layers(self):
        s = self.sky.s
        return list(range(s.n_layers)) if s.layers_open is None else list(s.layers_open)

    def _refused(self, t, fid, reason, why):
        self.stats['retries'] += 1
        self.failures.append((round(float(t), 2), fid, why))
        self.next_try[fid, reason] = t + self.retry_s

    def _due(self, t, fid, reason):
        return (fid, reason) not in self.done and t >= self.next_try.get((fid, reason), -np.inf)

    def _rebook(self, fid, start, goal, t):
        """Book flight fid (still on its pad) again from start to goal, leaving at t or later; on a refusal its old
        booking is kept."""
        sky = self.planner_of(fid)
        p = sky.plans[fid]
        tx = sky.dir.tx('respond') if hasattr(sky, 'dir') else contextlib.nullcontext()
        with tx:
            ledger, current = {k: list(v) for k, v in sky.ledger.items()}, sky.current.get(fid)
            sky.release(fid, t)
            fp = FlightPlan(fid, tuple(start), tuple(goal), p.layer, max(p.t_earliest, float(t)), p.priority,
                            p.operator)
            d = sky._submit(fp)
            if d.status == 'approved':
                sky.plans[fid] = fp
            else:
                sky.ledger = ledger
                if current is not None:
                    sky.current[fid] = current
        return d

    # ------------------------------------------------------------------ re-planning
    def check(self, t, flights):
        """The answers due now: [(index, what, x)], what / x:
             'repad'       (Decision, new start (x, y) or None): a waiting flight's new booking; its pad moves too
             'slide'       point (x, y, z): hover there (env.hold), sliding out from under the wire
             'takeoff'     Decision: the new route from where it is (a slid drone, now clear of the wire)
             'landing'     Decision: the new route to a spot clear of the wire (to slide in from, or to land at)
             'slide_in'    route [(x, y, z), (x, y, z)]: low under the wire to its own pad, and land there
             'back_to_pad' route: down on its take-off pad, called off"""
        out = []
        if not any(w is not None for w in self.wires):
            return out
        for f in flights:
            x, y, z = f.position
            if f.waiting:
                self.since.pop(f.fid, None)
                if self.repad and self._due(t, f.fid, 'repad'):
                    self._repad(t, f, out)
                continue
            if not f.flying:
                self.since.pop(f.fid, None)
                self.sliding.pop(f.fid, None)
                continue
            if f.fid in self.sliding:
                self._slide(t, f, out)
                continue
            if f.fid in self.slide_to:
                pad = self.slide_to[f.fid]
                if np.hypot(x - f.goal[0], y - f.goal[1]) < AT_SPOT_M and z < LOW_M:
                    del self.slide_to[f.fid]
                    self.stats['slide_in'] += 1
                    out.append((f.index, 'slide_in', [(x, y, SLIDE_Z_M), (pad[0], pad[1], SLIDE_Z_M)]))
                continue
            stuck_up = (self.takeoff and (f.fid, 'takeoff') not in self.done
                        and np.hypot(x - f.start[0], y - f.start[1]) < NEAR_PAD_M and z < f.cruise_z - BELOW_CRUISE_M
                        and self.blocks(f.start, f.cruise_z))
            if not stuck_up:
                self.since.pop(f.fid, None)
            else:
                t0 = self.since.setdefault(f.fid, t)
                if t - t0 >= self.stuck_s:
                    spot = self.landing_spot(f.start)
                    self.done.add((f.fid, 'takeoff'))
                    if spot is None:                              # nowhere clear: down on its pad, called off
                        self.done.add((f.fid, 'landing'))
                        self.stats['back_to_pad'] += 1
                        out.append((f.index, 'back_to_pad', [(x, y, z), (f.start[0], f.start[1], self.sky.s.start_z)]))
                    else:
                        self.sliding[f.fid] = (spot, t)
                        self.stats['slide'] += 1
                        out.append((f.index, 'slide', (spot[0], spot[1], z)))
                continue
            if self.blocks(f.goal, f.cruise_z) and self._due(t, f.fid, 'landing'):
                self._landing(t, f, out)
        return out

    def _repad(self, t, f, out):
        """1: a waiting flight with a learned wire over its take-off or landing pad gets the nearest clear pads."""
        bad_start, bad_goal = self.blocks(f.start, f.cruise_z), self.blocks(f.goal, f.cruise_z)
        if not (bad_start or bad_goal):
            return
        starts = self.other_pads(f.start) if bad_start else [f.start]
        goals = self.other_pads(f.goal) if bad_goal else [f.goal]
        if not starts or not goals:
            self.done.add((f.fid, 'repad'))
            self.failures.append((round(float(t), 2), f.fid, 'repad: no clear pad'))
            return
        d = None
        for a in starts:
            for b in goals:
                if np.hypot(a[0] - b[0], a[1] - b[1]) < 1.0:
                    continue
                d = self._rebook(f.fid, a, b, t)
                if d.status == 'approved':
                    self.done.add((f.fid, 'repad'))
                    self.stats['repad'] += 1
                    out.append((f.index, 'repad', (d, tuple(a) if bad_start else None)))
                    return
        self._refused(t, f.fid, 'repad', f"repad {d.status if d else '-'}: {d.reason if d else 'no pair'}")

    def _slide(self, t, f, out):
        """2: a drone sliding out from under a wire: at its clear spot, re-planned from there."""
        x, y, z = f.position
        spot, since = self.sliding[f.fid]
        if np.hypot(x - spot[0], y - spot[1]) >= AT_SPOT_M:
            if t - since > self.slide_s:                          # did not get there: down on its pad
                del self.sliding[f.fid]
                self.done.add((f.fid, 'landing'))
                self.stats['back_to_pad'] += 1
                self.failures.append((round(float(t), 2), f.fid, 'slide: not at the clear spot in time'))
                out.append((f.index, 'back_to_pad', [(x, y, z), (f.start[0], f.start[1], self.sky.s.start_z)]))
            return
        if t < self.next_try.get((f.fid, 'takeoff'), -np.inf):
            return
        d = self.planner_of(f.fid).replan(f.fid, f.position, t)
        if d.status == 'approved' and not d.reason:
            del self.sliding[f.fid]
            self.stats['takeoff'] += 1
            out.append((f.index, 'takeoff', d))
        else:
            self._refused(t, f.fid, 'takeoff', f"take-off {d.status}: {d.reason or '-'}")

    def _landing(self, t, f, out):
        """3: a flying drone with a learned wire over its landing pad: to a spot beside it (to slide in from), or,
        with no room under the wire, to the nearest clear pad."""
        room = self.slide_in and self.room_under(f.goal)
        spots = self.landing_spots(f.goal) if room else self.other_pads(f.goal)
        if not spots:
            self.done.add((f.fid, 'landing'))
            self.stats['failed'] += 1
            self.failures.append((round(float(t), 2), f.fid, 'landing: no free spot'))
            return
        d = None
        for spot in spots:
            d = self.planner_of(f.fid).replan(f.fid, f.position, t, goal=spot)
            if d.status == 'approved' and not d.reason:
                break
        if d.status == 'approved' and not d.reason:
            self.done.add((f.fid, 'landing'))
            self.stats['landing'] += 1
            if room:
                self.slide_to[f.fid] = tuple(f.goal)
            out.append((f.index, 'landing', d))
        else:
            self._refused(t, f.fid, 'landing', f"landing {d.status}: {d.reason or '-'}")
