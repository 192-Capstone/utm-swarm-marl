"""
eval_layered.py
---------------
E1 v3, layered safety: is the learned policy still needed when E1 has planned the traffic, and
is E1 still needed when the policy can avoid? Evaluation only.

The same flights (random routable requests, as in eval_e1_flown.py) are flown in a 2 x 2:
    planning   no_e1    everyone leaves at its requested time, preferred layer
               e1       departure time and layer as E1 approved them
               e4       as e1, plus E4 (utm/contingency.py) reacting in flight to E3's alerts,
                        intruders and the mid-flight zone: re-planned drones get their new route
               fed      as e4, but the UTM is --providers service providers sharing an H3 directory
                        (utm/federation.py): each plans, watches and re-plans its own flights; the
                        approvals are checked to be the same as e1's before flying
    pilot      learned  the policy as shipped (sees other drones: neighbour observations + LiDAR)
               blind    the same policy, blind to other drones (neighbour slots masked, LiDAR
                        ignores drones): it still flies its route and avoids buildings (caveat:
                        all-masked neighbours never occurred in training, so it may fly worse
                        in general, not only unaware of others)
               simple   no learning: a proportional controller towards the route's carrot
                        (the same carrot the policy follows), speed capped at the cruise speed;
                        it sees nothing, other drones or buildings
with the plan broken on purpose, the same way in all four (seeded):
    late       a share of flights takes off late (uniform in a range of seconds)
    slow       a share of flights flies slower (velocity command x factor)
    intruders  extra drones with no flight plan cross the area (E1 never hears of them)
    zone       with --zone-at T, a 6 x 6 m no-fly zone appears at T: where it cuts the most
               planned routes (--zone-place busiest, the worst case) or on a random tile that
               cuts at least one (random); permanent from T, or active for --zone-for s only;
               every condition is scored for drones inside it while it is active
Scored: arrived, crashed, close pairs (< 2.0 / < 1.4 m), closest approach; with E1, E3's
conformance alerts (utm/conformance.py) and, for each close pair, how long before it the first
alert of either drone came, counting only alerts in the --horizon seconds before (warning time;
an older alert is not a warning for it); and the other way round, the share
of alerts followed by a close pass of that drone within --horizon seconds (alert precision); the
same two for the high-risk alerts only (what E4 acts on).

Webots (C5): --simulator webots_l2_multi flies one run (one seed, mode and pilot) per command;
--land-latch-m / --land-vz-max: C5's landing options (both off by default; scenario runs use
2.4 / 0.5, scripts/run_scenario.py).

E2 (intent): --risk intent rates E3's alerts by where the drones are going (each drone shares its
planned next 10 s along its route, utm/intent.py) instead of by the bookings; --telemetry N D L
makes the UTM see the drones only through their reports (utm/telemetry.py: GPS noise N m, delay
D s, loss L) instead of their true positions. Arrived / crashed / close pairs / zone entries are
always scored on the true positions.

    python scripts/eval_layered.py --config configs/config_stage2_round7_eval_goalhold.yaml \
        --checkpoint <ckpt> --map city --flights 20 --window 60 --seeds 20 21 22

D5 drone failures (PyBullet, mode e1 or e4): --failures P gives each approved flight a probability P of
one failure (--failure-types: motor, land, comms) at a random time in mid-flight, the same schedule in
every mode and pilot of a seed. The UTM learns of it only from the telemetry reports (a perfect link
unless --telemetry says otherwise): E3 detects it in e1 and e4, E4's handlers react in e4 only. Off by
default (nothing is drawn then). Scored: per failure its fire time, E3's detection and E4's actions and
the outcome (crashed / forced_down / arrived); false alerts (a failure state on a flight with no
failure); a forced-down drone has not arrived.

Paper (capacity): --demand hubs draws the requests from utm/demand.py's depot model instead of random_requests:
--hubs depots of --pads-per-hub pads each and --drops drop points, a share --hub-share flying depot -> drop
point and the rest back, departures a Poisson process averaging --flights per --window. Deliveries then leave
from a few places, so traffic is dense around the depots and on the ways out of them (random_requests spreads
the pads evenly and runs out of room for them at about 45 flights on the city map). Without the Planner nobody
books the pads, but a depot still launches one drone per pad at a time: --pad-gap s between two take-offs from
the same pad (default 5 s with hubs, off otherwise). --max-delay: how long E1 may hold a flight on the ground
before refusing it (E1's default 60 s); every run records the approved flights' mean and p95 delay.
The pad gap is set before the broken plans' late take-offs, and it does not see landings: --takeoff-wait-clear-m
keeps a drone on its pad while another is low over it (taking off or landing there), --land-wait-clear-m holds a
landing drone at cruise above its pad the same way (both off by default). Every run splits its crashes into pad
(taking off or landing, near its own pad), building and air (another drone on the way: what dodging is for).

Seeds 10-19 are refused (reserved for test runs).
"""

import argparse
import copy
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_suite as es                                           # noqa: E402
from eval_e1_flown import NEAR, plans                              # noqa: E402
from envs.disturbances import FAILURE_TYPES, draw_failures          # noqa: E402
from envs.swarm_env import LAND_RADIUS_M, SwarmEnv                 # noqa: E402
from modules.goal_hold import GoalHoldPolicy, goal_hold_enabled    # noqa: E402
from modules.bird_guard import BirdGuardPolicy, guard_enabled      # noqa: E402
from preview_route import load_map                                 # noqa: E402
from preview_strategic import random_requests                      # noqa: E402
from record_rollout import disable_all_collision_physics           # noqa: E402
from utm.airspace_zones import Zone, tile_blocks, zone_keys        # noqa: E402
from utm.conformance import FAILURE_STATES, ConformanceMonitor                     # noqa: E402
from utm.conformance_log import ConformanceLog                     # noqa: E402
from utm.contingency import ContingencyManager                     # noqa: E402
from utm.federation import FederatedUTM                            # noqa: E402
from utm.demand import DISTRICT_AREA, DemandSettings, generate_demand, map_area   # noqa: E402
from utm.wires import distance_to_segments, wire_segments, wires_across_open   # noqa: E402
from utm.intent import INTENT_VZ, predicted_path, profile_intent, route_intent   # noqa: E402
from utm.strategic_planner import FlightPlan, Settings, StrategicPlanner  # noqa: E402
from utm.telemetry import TelemetryModel, silent                   # noqa: E402


class SimplePilot:
    """Flies straight at the route's carrot (env.adapter.goals), no sensing, no learning."""

    def __init__(self, kp=1.5, v_max=1.5):
        self.kp, self.v_max = kp, v_max

    def act(self, obs, env, n):
        pos = env.adapter.get_positions()
        out = {}
        for i in range(n):
            v = self.kp * (np.asarray(env.adapter.goals[f'drone_{i}'], dtype=float) - pos[i])
            sp = float(np.linalg.norm(v))
            if sp > self.v_max:
                v *= self.v_max / sp
            out[f'drone_{i}'] = [*v.tolist(), 0.0]
        return out


ORCA_CONFIG = os.path.join('configs', 'config_stage2_round7_eval_goalhold_orca.yaml')   # B1's tuned ORCA
PILOTS = ('simple', 'blind', 'learned', 'orca', 'mvp')


def classical_pilot(cfg, args, pilot):
    """ORCA or MVP with its tuned block (the 'orca' / 'mvp' block of --orca-config / --mvp-config) on
    this run's config: the same observation, sensing and noise as the learned pilot."""
    cfg = json.loads(json.dumps(cfg))
    src = args.orca_config if pilot == 'orca' else args.mvp_config
    if src:
        with open(src, encoding='utf-8') as f:
            block = (yaml.safe_load(f) or {}).get(pilot)
        if not block:
            raise ValueError(f"{src} has no '{pilot}' block")
        cfg[pilot] = block
    if getattr(args, 'classical_speed', None) is not None:   # cruise speed (m/s), e.g. the Planner's booked speed
        cfg[pilot] = {**(cfg.get(pilot) or {}), 'pref_speed': float(args.classical_speed)}
    if pilot == 'orca':
        from baselines.orca import OrcaPolicy
        return OrcaPolicy(cfg)
    from baselines.mvp import MvpPolicy
    return MvpPolicy(cfg)


def provider_assign(args):
    """--provider-map as FederatedUTM's assign: a dict operator -> provider, or 'round_robin' when not given."""
    text = getattr(args, 'provider_map', None)
    if not text:
        return 'round_robin'
    from utm.federation import REAL_WORLD_MAP, parse_provider_map
    return parse_provider_map(REAL_WORLD_MAP if text == 'real' else text)


def disruptions(rng, flights, args):
    """Per flight: extra take-off delay (s) and speed factor; the same in all four conditions."""
    late = [float(rng.uniform(*args.late)) if rng.uniform() < args.p_late else 0.0 for _ in flights]
    slow = [args.slow if rng.uniform() < args.p_slow else 1.0 for _ in flights]
    return late, slow


def hub_requests(seed, layout, bounds, sky, n, window, args, with_depots=False):
    """Depot traffic (utm/demand.py, mode 'hubs'): on average n requests in [0, window) (Poisson), between
    args.hubs depots of args.pads_per_hub pads and args.drops drop points; a share args.hub_share go
    depot -> drop point, the rest drop point -> depot. Returns the FlightPlans (sorted by time) and the
    generator's report (pads placed, requests drawn, ...); with_depots, also each depot's pads (lists of (x, y))."""
    s = DemandSettings(rate=n * (60.0 / window) * DISTRICT_AREA / map_area(bounds), duration_s=window, mode='hubs',
                       n_hubs=args.hubs, n_drops=args.drops, pads_per_hub=args.pads_per_hub,
                       hub_share=args.hub_share,
                       **({'pad_clearance': args.pad_clearance} if getattr(args, 'pad_clearance', None) is not None else {}),
                       **({'drop_place': 'open', 'drop_sep': args.drop_sep} if getattr(args, 'open_pads', False) else {}))
    dem = generate_demand(layout, bounds, s, seed=seed, planner_settings=sky.s)
    if with_depots:
        depots = {}
        for p in dem.pads:
            if p.kind == 'hub' and p.group >= 0:
                depots.setdefault(p.group, []).append((float(p.x), float(p.y)))
        return dem.plans, dem.report, list(depots.values())
    return dem.plans, dem.report


PLANNER_FIXES = ('pad', 'queue', 'prof')
PROFILE = dict(v_climb=1.0, v_descent=0.5, v_descent_high=1.0, slow_band_m=3.0)   # --planner-fixes prof: as the scenarios book
PAD_QUEUE_M, PAD_QUEUE_STALL_M = 6.0, 2.6        # --pad-queue: as scenarios/ecity_city.yaml (sim pad_queue_m, hold_stall_m)
# --demo-landing: the landing options the scenarios (utm/scenario.py, scenarios/ecity_city.yaml) fly with: latch onto
# the pad from LAND_LATCH_M, slow descent for the last metres. They also mark a drone as landing, which goal-hold's
# stall rescue (--pad-queue) and the pad queue's hand-over need: without them a drone that stops ~1 m short of its pad,
# or one queued behind a drone further out, hovers there for good.
DEMO_LANDING = dict(land_latch_m=2.4, land_vz_max=0.5, land_vz_high=1.0, land_slow_m=3.0)
RETRY_S = 10.0                    # s: --planner-fixes queue asks again this often
GIVE_UP_S = 900.0                 # s: ... and gives up this long after the first request
REFILE_GIVE_UP_S = 300.0          # s: --refile-fixes: E4 holds a re-filed flight on its pad this long at most


def plans_fixed(sky, reqs, fixes, depots=(), retry=RETRY_S, give_up=GIVE_UP_S):
    """E1 decisions with the Planner fixes (--planner-fixes): 'pad' - a request from or to a depot pad may take any
    of that depot's pads (StrategicPlanner.submit_best: the earliest arrival); 'queue' - a request with no slot
    within max_delay is not refused but asked again every `retry` s (in time order with the others) until it
    fits or `give_up` s have passed since it was first made. Returns (decisions, flights, plans) like plans(),
    a decision and the plan finally asked (its pads; its first time) per request: the flights' delay counts
    from the first request, and both conditions fly the pads chosen."""
    import dataclasses
    import heapq
    depot_of = {}
    for pads in depots:
        for xy in pads:
            depot_of[(round(xy[0], 3), round(xy[1], 3))] = pads
    def alts(xy):
        return depot_of.get((round(float(xy[0]), 3), round(float(xy[1]), 3)), ()) if 'pad' in fixes else ()
    heap = [(fp.t_earliest, i) for i, fp in enumerate(reqs)]
    heapq.heapify(heap)
    decisions, asked, flights = [None] * len(reqs), list(reqs), {}
    while heap:
        t, i = heapq.heappop(heap)
        fp = reqs[i]
        d, q = sky.submit_best(dataclasses.replace(fp, t_earliest=t), alts(fp.start), alts(fp.goal))
        q = dataclasses.replace(q, t_earliest=fp.t_earliest)
        decisions[i], asked[i] = d, q
        if d.status == 'approved':
            r = sky.route(q.start, q.goal, q.layer)
            z0, zl = sky.s.start_z, sky.layer_z(q.layer)
            naive = [(r[0][0], r[0][1], z0)] + [(x, y, zl) for x, y in r] + [(r[-1][0], r[-1][1], z0)]
            flights[i] = {'id': q.id, 'start': q.start, 'goal': q.goal,
                          'no_e1': (q.t_earliest, naive), 'e1': (d.t_dep, d.waypoints),
                          'delay': d.t_dep - q.t_earliest, 'retries': int(round((t - q.t_earliest) / retry)),
                          'arrival': {'no_e1': q.t_earliest + sky.profile(r, q.layer)[1], 'e1': d.arrival}}
        elif 'queue' in fixes and t + retry <= fp.t_earliest + give_up:
            heapq.heappush(heap, (t + retry, i))
    return decisions, [flights[i] for i in sorted(flights)], asked


def pad_spacing(flights, gap):
    """Without the Planner: a pad launches one drone at a time, each no sooner than gap s after the one
    before it from that pad (the depot's own rule, no UTM needed). Moves the 'no_e1' departures (and
    arrivals) later in place; returns how many moved. The E1 plans already keep pads apart (pad holds)."""
    last, moved = {}, 0
    for f in sorted(flights, key=lambda f: f['no_e1'][0]):
        t, wps = f['no_e1']
        k = (round(float(f['start'][0]), 3), round(float(f['start'][1]), 3))
        t2 = max(t, last.get(k, -np.inf) + gap)
        if t2 > t:
            f['no_e1'] = (t2, wps)
            f['arrival']['no_e1'] += t2 - t
            moved += 1
        last[k] = t2
    return moved


def refused_flights(sky, reqs, decisions):
    """The flights E1 refused, as no_e1 would fly them (requested time, preferred layer, shortest route):
    with --no-e1-all the planless runs fly every request, not only the ones E1 approved. A request with no
    route at all (no_e1 could not fly it either) is left out."""
    out = []
    for fp, d in zip(reqs, decisions):
        if d.status == 'approved':
            continue
        try:
            r = sky.route(fp.start, fp.goal, fp.layer)
        except Exception:                         # noqa: BLE001  (no route: nobody can fly it)
            r = None
        if not r:
            continue
        z0, zl = sky.s.start_z, sky.layer_z(fp.layer)
        naive = [(r[0][0], r[0][1], z0)] + [(x, y, zl) for x, y in r] + [(r[-1][0], r[-1][1], z0)]
        out.append({'id': fp.id, 'start': fp.start, 'goal': fp.goal, 'no_e1': (fp.t_earliest, naive),
                    'arrival': {'no_e1': fp.t_earliest + sky.profile(r, fp.layer)[1]}})
    return out


def intruders(rng, sky, n, window):
    """Unplanned drones: routable random trips at random times, flown at layer 0's height."""
    out = []
    for k, fp in enumerate(random_requests(rng, sky, n, window=window)):
        r = sky.route(fp.start, fp.goal, 0)
        z0, zl = sky.s.start_z, sky.layer_z(0)
        wps = [(r[0][0], r[0][1], z0)] + [(x, y, zl) for x, y in r] + [(r[-1][0], r[-1][1], z0)]
        out.append({'id': f'intruder_{k}', 'start': fp.start, 'goal': fp.goal, 't': fp.t_earliest, 'route': wps})
    return out


def place_zone(sky, flights, bounds, place='busiest', rng=None, active=None, size=6.0):
    """A size x size m mid-flight zone: the tile whose zone keys the most approved flights have
    booked (busiest), or a random tile among those at least one has booked (random). active:
    [[t0, t1]] for a temporary zone, None for permanent. Returns (zone, flights it cuts)."""
    tiles = []
    for x0, x1, y0, y1 in tile_blocks(bounds, size):
        z = Zone('midflight', 'Mid-flight closure', polygon=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)],
                 active=active or [])
        keys = zone_keys(z, sky.sky, sky.s.n_layers)
        n = sum(1 for f in flights if any(k in keys for k in sky.current[f['id']].reservation))
        tiles.append((n, z))
    if place == 'busiest':
        return max(tiles, key=lambda x: x[0])[::-1]
    cut = [x for x in tiles if x[0] > 0]
    return cut[rng.randint(len(cut))][::-1]


_CAUSED = re.compile(r'^(?:lost link|landing|intrusion by) (.+)$')    # E4's 'why' of a re-plan around a failed flight
                                                                      # (utm/contingency.py; tests pin the formats)


def caused_by(action, fid):
    """Is this E4 action about the failed flight fid? A log entry (kind 'log') names its flight; a re-plan of
    another flight carries only its 'why' ('lost link <id>', 'landing <id>', 'intrusion by <id>')."""
    if action.get('kind') == 'log':
        return action['flight'] == fid
    m = _CAUSED.match(str(action['why']))
    return m is not None and m.group(1) == str(fid) and action['flight'] != fid


def resolve_failures(failures, ids, n_flights):
    """[{'flight': id or index, 't', 'type'}] -> the same with flight ids (planned flights only; an id wins over an index)."""
    out = []
    for f in failures:
        fl = f['flight']
        if fl in ids[:n_flights]:
            fid = fl
        elif isinstance(fl, (int, np.integer)) and not isinstance(fl, bool) and 0 <= fl < n_flights:
            fid = ids[fl]
        else:
            raise ValueError(f"failure for unknown flight {fl!r} (planned flights only)")
        out.append({'flight': fid, 't': float(f['t']), 'type': f['type']})
    return out


class FailureFeed:
    """D5: what the UTM hears of the drones' failures, and what is scored. env: SwarmEnv with failures on; tm:
    the TelemetryModel; failures: resolved (resolve_failures)."""

    def __init__(self, env, tm, ids, failures):
        self.env, self.tm, self.ids = env, tm, list(ids)
        self.sched = {f['flight']: f for f in failures}
        self.idx = {fid: self.ids.index(fid) for fid in self.sched}
        self._muted, self._reported = set(), set()
        self._reported_t = {}                     # drone index -> when its emergency report went out
        self.takeoff = {}                         # drone index -> the time it left its pad in this run
        self._seen = {}                           # flight -> (failure state, is its failure) last held by E3
        self._skipped_at = {}                     # failed-to-fire flight -> its true state when the failure came due
        self.transitions = {}                     # failed flight -> [(t, state)] E3 held it in
        self.false_alerts = []                    # failure states of flights with no failure (yet)
        self._was_failed, self._was_forced = [''] * len(self.ids), [False] * len(self.ids)

    def true_state(self, i):
        """Drone i as it truly is (never what the UTM hears): crashed, landed (a landing or a forced landing),
        cancelled, waiting (on its pad) or flying."""
        env = self.env
        return ('crashed' if env.crashed[i] else 'landed' if env.landed[i] else 'cancelled' if env.cancelled[i]
                else 'waiting' if env.waiting[i] else 'flying')

    def step(self, t, pos):
        """Every control step: mute a comms-lost drone (once); a motor failure sends its one emergency report now
        (the fall ends before the next 1 Hz report), through the link model like any report. True if it did."""
        env, sent = self.env, False
        for fid, i in self.idx.items():           # when each scheduled flight actually took off (E4 may move it)
            if i not in self.takeoff and not env.waiting[i] and not env.cancelled[i]:
                self.takeoff[i] = round(float(t), 3)
        if env.failures_skipped:                  # the env skipped a failure whose drone was not flying: note why
            for f in env.failures_skipped:
                fid = self.ids[int(f['drone'].split('_')[1])]
                self._skipped_at.setdefault(fid, self.true_state(int(f['drone'].split('_')[1])))
        for fid, i in self.idx.items():
            if env.comms_lost[i] and i not in self._muted:
                self._muted.add(i)
                self.tm.mute(fid)
            if env.failed[i] == 'motor' and env.emergency_report[i] and i not in self._reported:
                self._reported.add(i)
                self._reported_t[i] = t
                vel = np.asarray(env.adapter.get_raw_state()[f'drone_{i}']['velocity'], dtype=float)
                self.tm.send(t, {fid: (pos[i], vel, [], 'emergency')})
                self.tm.receive(t)
                sent = True
        return sent

    def reported_now(self, i, t):
        """Did drone i's emergency report go out at this very step? Its regular report of the step is then not
        sent: with the same t_sent it would replace the emergency one in tm.latest before E3 sees it."""
        return self._reported_t.get(i) == t

    def status(self, i):
        """The status in drone i's 1 Hz report: 'landing' during a forced landing, else 'ok'."""
        return 'landing' if self.env.failed[i] == 'land' and not self.env.landed[i] else 'ok'

    def observe(self, t, monitor):
        """After E3 ran: note the failure states it holds (first detection per failed flight, false alerts)."""
        for fid, s in monitor.state.items():
            own = fid in self.idx and bool(self.env.failed[self.idx[fid]])
            cur = (s, own) if s in FAILURE_STATES else None
            if self._seen.get(fid) == cur:
                continue
            self._seen[fid] = cur
            if cur is None:
                continue
            if own:
                self.transitions.setdefault(fid, []).append((round(float(t), 2), s))
            else:
                self.false_alerts.append({'flight': fid, 't': round(float(t), 2), 'state': s,
                                          'true_state': self.true_state(self.ids.index(fid)) if fid in self.ids else None})

    def new_events(self):
        """[('failure', i, type) / ('forced_down', i, '')] since the last call (for the recording)."""
        out = []
        for i in range(len(self.ids)):
            if self.env.failed[i] and not self._was_failed[i]:
                out.append(('failure', i, self.env.failed[i]))
            if self.env.forced_down[i] and not self._was_forced[i]:
                out.append(('forced_down', i, ''))
            self._was_failed[i], self._was_forced[i] = self.env.failed[i], bool(self.env.forced_down[i])
        return out

    def _why_skipped(self, fid, i):
        """Why a failure never fired: the drone was not flying when it came due (the state noted then), or, if the
        run never got that far, its final state; still flying or waiting at the end = the episode ended first."""
        state = self._skipped_at.get(fid) or self.true_state(i)
        return {'crashed': 'crashed before', 'landed': 'arrived before', 'cancelled': 'cancelled before'}.get(
            state, 'still on its pad when due' if fid in self._skipped_at else 'episode ended before')

    def results(self, reached, replans):
        """One row per scheduled failure. reached: drone_reached_goal per drone; replans: the run's E4 action log."""
        env, out = self.env, []
        for fid, f in self.sched.items():
            i = self.idx[fid]
            fired = bool(env.failed[i])
            tr = self.transitions.get(fid, [])
            outcome = ('crashed' if env.crashed[i] else 'forced_down' if env.forced_down[i]
                       else 'arrived' if reached[i] else 'unfinished')
            why = None if fired else self._why_skipped(fid, i)
            out.append({'flight': fid, 'type': f['type'], 't': f['t'],
                        'status': 'fired' if fired else 'skipped', 'reason': why,
                        'takeoff_t': self.takeoff.get(i),
                        'into_flight_s': round(float(env.failure_t[i]) - self.takeoff[i], 2) if fired and i in self.takeoff else None,
                        'fired_t': round(float(env.failure_t[i]), 2) if fired else None,
                        'e3': {'detected_t': tr[0][0], 'state': tr[0][1], 'transitions': tr} if tr else None,
                        'e4': [y for y in replans if fired and y['t'] >= env.failure_t[i] - 1e-6 and caused_by(y, fid)],
                        'outcome': outcome})
        return out


def fly(cfg, args, layout, sky, flights, extra, late, slow, mode, pilot, seed, zone=None, rec=None, zones=None, *, failures=None,
        fed=None):
    """One run. rec: an optional utm.flight_log.FlightLog that records it for the dashboard (E6).
    zones: [(t, Zone), ...] appearing mid-flight (E6 scenarios); zone (at args.zone_at) is one of them.
    extra: unplanned drones (intruders: id, start, goal, t, route); an entry with 'emergency': True
    is an emergency flight instead (E6): its drone waits on its pad until t, then it is filed with
    'priority' (E4 / E1 give it the air it needs) and takes off on the approved route.
    failures: [{'flight': id or index, 't': s, 'type': 'motor' | 'land' | 'comms'}] (D5; None = none, today's
    behaviour exactly; [] = on with nobody failing): mode e1 or e4 and PyBullet only; the UTM then hears the
    drones only through reports (FailureFeed), E3 detects the failures and, in e4, E4 reacts.
    fed: a FederatedUTM that has planned the same flights (mode 'fed'); a copy of it monitors and re-plans."""
    zones = list(zones or []) + ([(args.zone_at, zone)] if zone is not None else [])
    on = failures is not None
    plan = 'no_e1' if mode == 'no_e1' else 'e1'
    n_f = len(flights)
    n = n_f + len(extra)
    cfg = json.loads(json.dumps(cfg))
    sch = {'enabled': True}
    for k in ('land_latch_m', 'land_vz_max', 'land_wait_clear_m', 'cruise_z_bias', 'land_step_m',
              'land_vz_high', 'land_slow_m', 'los_below_cruise', 'pad_queue_m', 'high_from_m',
              'takeoff_wait_clear_m', 'pad_wait_max_s'):   # flight options (absent = off)
        if getattr(args, k, None) is not None:
            sch[k] = getattr(args, k)
    cfg['environment'].update(n_agents=n, crash_mode='remove', schedule=sch, route_follow={'enabled': True})
    if on:                                        # cfg is this call's own copy (above)
        cfg['environment']['failures'] = {'enabled': True}
    if getattr(args, 'simulator', 'pybullet') != 'pybullet':   # C5: one Webots connection per process
        cfg['environment']['simulator'] = args.simulator
    if pilot == 'blind':
        cfg.setdefault('lidar', {})['sees_drones'] = False
    if getattr(args, 'silent_intruders', False) and extra:
        ns = cfg['observation']['neighbour_source']   # an intruder has no Remote ID (cameras may still see it)
        quiet = [n_f + k for k, x in enumerate(extra) if not x.get('emergency')]
        (ns.setdefault('remote_id', {}) if ns.get('kind') == 'fused' else ns)['silent'] = quiet
    dt = cfg['environment'].get('control_timestep', 0.032)
    starts = [f['start'] for f in flights] + [x['start'] for x in extra]
    goals = [f['goal'] for f in flights] + [x['goal'] for x in extra]
    routes = [f[plan][1] for f in flights] + [x['route'] for x in extra]
    deps = [f[plan][0] + late[i] for i, f in enumerate(flights)] + [np.inf if x.get('emergency') else x['t'] for x in extra]
    calls = {n_f + k: x for k, x in enumerate(extra) if x.get('emergency')}     # drone index -> emergency
    if calls and mode == 'no_e1':
        raise ValueError('emergency flights need E1 (mode e1 or e4)')
    if mode == 'fed' and (fed is None or on or rec is not None):
        raise ValueError('mode fed needs fed= (the federation that planned the flights); no failures, no recording')
    if on:
        if mode not in ('e1', 'e4'):
            raise ValueError('failures need the UTM to hear the drones (mode e1 or e4)')
        if getattr(args, 'simulator', 'pybullet') != 'pybullet':
            raise ValueError('failures need adapter.set_falling: PyBullet only')
        all_ids = [f['id'] for f in flights] + [x['id'] for x in extra]
        failures = resolve_failures(failures, all_ids, n_f)
        sched = [{'drone': f'drone_{all_ids.index(f["flight"])}', 't': f['t'], 'type': f['type']} for f in failures]
    factor = np.array(slow + [1.0] * len(extra))
    longest = max(sum(math.dist(a[:2], b[:2]) for a, b in zip(r, r[1:])) for r in routes)
    last = max([d for d in deps if np.isfinite(d)] + [x['t'] for x in calls.values()])
    extra_s = float(getattr(args, 'extra_time', 0.0))       # E6: room for E4's delays (zones waited out)
    refile = mode in ('e4', 'fed') and getattr(args, 'refile_fixes', False)
    if refile:                                    # room for a flight E4 holds on its pad, then books later
        extra_s += REFILE_GIVE_UP_S
    # an emergency's route is in `longest`; E1 may still delay its take-off by up to max_delay
    wait_em = sky.s.max_delay if calls else 0.0
    cfg['environment']['max_steps'] = int((last + wait_em + 3.0 * longest / factor.min() + 30.0 + extra_s) / dt)
    env = SwarmEnv(cfg, device=torch.device('cpu'))
    disable_all_collision_physics(env, n)
    env.hidden_wires = getattr(args, 'hidden_wire_segs', None)     # wires nobody planned for (--hidden-wires)
    bguard = wguard = None                        # the bird guard and the wire guard, when on (--birds, --wire-guard)
    if pilot == 'simple':
        policy = SimplePilot(v_max=StrategicPlanner([], ((-1, 1), (-1, 1))).s.v_cruise)
    elif pilot in ('orca', 'mvp'):                # classical baselines: same sensing, same goal-hold
        policy = classical_pilot(cfg, args, pilot)
        if goal_hold_enabled(cfg):
            policy = GoalHoldPolicy(policy, cfg)
    else:
        policy = es.MappoPolicy(cfg, args.checkpoint, torch.device('cpu'), True, blind_neighbors=(pilot == 'blind'))
        policy.restore_normalizer(env)
        if goal_hold_enabled(cfg):
            policy = GoalHoldPolicy(policy, cfg)
        if guard_enabled(cfg):                    # stage 3a+: after goal-hold (environment.birds.guard)
            policy = bguard = BirdGuardPolicy(policy, cfg)
        if getattr(args, 'shield', False):        # last-moment give-way rule (keep right) near another drone
            from modules.drone_shield import DroneShieldPolicy
            policy = DroneShieldPolicy(policy, cfg)
    if getattr(args, 'wire_guard', False):        # wire guard: a forward radar sees unplanned wires (last word on height)
        from modules.wire_guard import WireGuardPolicy
        policy = wguard = WireGuardPolicy(policy, cfg, seed=seed)
    def guard_on():                               # the drones whose bird guard is active now
        a = getattr(bguard, 'active', None)
        return () if a is None else list(a)
    bird_tally = None if env.bird_cfg is None else dict(crashed_bird=0, guard_active_at_crash=0, wire_guard_at_crash=0,
                                                        guard_steps=0, both_steps=0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    z0 = sky.s.start_z
    key = [f'drone_{i}' for i in range(n)]
    obs = env.start_episode({k: [*s, z0] for k, s in zip(key, starts)}, {k: [*g, z0] for k, g in zip(key, goals)},
                            obstacles=layout, routes=dict(zip(key, routes)), departures=dict(zip(key, deps)),
                            **({'failures': sched} if on else {}))
    ids = [f['id'] for f in flights] + [x['id'] for x in extra]
    sky = copy.deepcopy(sky)                      # E4 changes bookings: each run starts fresh
    wresp, n_reports, wire_replans = None, 0, []  # step 3: the UTM learns reported wires, re-plans the flights they trap
    if getattr(args, 'wire_replan', False) and mode in ('e1', 'e4'):
        from utm.wire_response import WireResponder
        g0 = sky._grid(0)
        wresp = WireResponder(sky, lambda x, y: g0.inside((x, y)) and g0.free(g0.to_cell((x, y))),
                              pads=[tuple(p[:2]) for p in starts[:n_f] + goals[:n_f]])
    tm = None                                     # E2: the UTM hears reports, not the truth
    if mode in ('e1', 'e4', 'fed') and (on or args.telemetry is not None or args.risk == 'intent'):
        tm = TelemetryModel(*(args.telemetry or (0.0, 0.0, 0.0)), seed=9000 + seed)
    monitor = (ConformanceMonitor(sky, risk=args.risk, blind_margin=float(getattr(args, 'blind_margin', 0.0) or 0.0),
                                  **({'failures': True, 'noise_m': tm.noise} if on else {}))
               if mode in ('e1', 'e4') else None)
    # --refile-fixes: E4 re-files a flight on its pad as the Planner booked it (any free depot pad; held and asked
    # again every RETRY_S s instead of cancelled, utm/contingency.py)
    refile_kw = ({'depots': getattr(args, 'depots', ()) if 'pad' in (getattr(args, 'planner_fixes', None) or []) else (),
                  'requeue': RETRY_S, 'give_up': REFILE_GIVE_UP_S} if refile else {})
    if mode == 'fed':                             # each provider: its own Monitor and Responder
        monitor = copy.deepcopy(fed).attach(risk=args.risk, blind_margin=float(getattr(args, 'blind_margin', 0.0) or 0.0),
                                            **refile_kw)
        if getattr(args, 'wire_replan', False):   # a reported wire is told to every provider; each re-plans its own flights
            from utm.wire_response import WireResponder
            g0 = sky._grid(0)
            wresp = WireResponder(monitor, lambda x, y: g0.inside((x, y)) and g0.free(g0.to_cell((x, y))),
                                  pads=[tuple(p[:2]) for p in starts[:n_f] + goals[:n_f]])
    feed = FailureFeed(env, tm, ids, failures) if on else None
    clog = None                                   # how far (s, m) each drone strays from its booking: true positions
    if monitor is not None:
        if mode == 'fed':
            lookup = lambda fid: (monitor.planners[monitor.dir.owner[fid]].current.get(fid)   # noqa: E731
                                  if fid in monitor.dir.owner else None)                 # its owner's booking
        else:
            lookup = lambda fid: sky.current.get(fid)                                        # noqa: E731
        clog = ConformanceLog(lookup, sky.profile, sky.s.radius)
    full = bool(getattr(args, 'intent_profile', False))   # E2 option D: intent with the climb and landing
    vz_down = float(getattr(args, 'land_vz_max', None) or INTENT_VZ)   # a landing cap, if on, sets the descent

    def phase(i, p):
        """A planned drone's flight phase for its intent ('climb' / 'cruise' / 'land'), None without a route."""
        if not (env.followers and i < n_f and key[i] in env.followers):
            return None
        if not env._climbed.get(key[i], False):
            return 'climb'
        return 'land' if env._landing[i] or np.hypot(*(p[:2] - env.goals[i][:2])) < LAND_RADIUS_M else 'cruise'

    def intent_of(i, p, vel, t):
        ph = phase(i, p)
        if full:
            return [] if ph is None else profile_intent(env.followers[key[i]], p, np.hypot(*vel[:2]), t, ph,
                                                        env.goals[i][2], sky.s.v_cruise, INTENT_VZ, vz_down)
        return route_intent(env.followers[key[i]], p, np.hypot(*vel[:2]), t) if ph == 'cruise' else []
    prev = {}                                     # drone -> true position a report period ago
    every_frame = None

    def status():                                 # per drone, utm/flight_log.py codes
        return np.where(env.cancelled, 4, np.where(env.crashed, 3, np.where(env.landed, 2, np.where(env.waiting, 0, 1))))

    if rec is not None:
        every_frame = max(1, int(round(rec.frame_dt / dt)))
        rec.start(sky, layout, dt, [
            {'id': ids[i], 'kind': 'flight' if i < n_f else ('emergency' if i in calls else 'intruder'),
             'operator': flights[i].get('operator', '') if i < n_f else calls[i].get('operator', 'emergency') if i in calls else '',
             'start': starts[i], 'goal': goals[i], 't_dep': deps[i] if np.isfinite(deps[i]) else None,
             'route': [] if i in calls else routes[i],
             'arrival': flights[i]['arrival'][plan] if i < n_f else None,
             'layer': sky.layer_of(routes[i][1][2]) if len(routes[i]) > 2 else 0} for i in range(n)],
            [z for _, z in zones])
    e4 = (ContingencyManager(sky, monitor, **({'failures': True, 'landing_descent_ms': env.failure_cfg['land_vz']}
                                               if on else {}), **refile_kw) if mode == 'e4'
          else monitor if mode == 'fed' else None)
    zkeys = [set(zone_keys(z, sky.sky, sky.s.n_layers)) for _, z in zones]
    zone_on, entered, inside_s, replans = [False] * len(zones), set(), 0.0, []

    def utm_check(t, here, paths, acts):          # E3 (and E4) on what the UTM now hears
        reports = {} if feed is None else {'reports': tm.latest}
        if e4 is not None:
            acts += e4.step(t, here, paths, **reports)
        elif monitor is not None:
            monitor.check(t, here, paths, **reports)
        if feed is not None:
            feed.observe(t, monitor)

    def apply_acts(acts):                         # E4's actions: recorded, and the new routes sent to the drones
        for a in acts:
            d = a['decision']
            if rec is not None:
                rec.replan(a['t'], a['flight'], a['why'], d)
            replans.append({'t': a['t'], 'flight': a['flight'], 'why': a['why'], 'status': d.status, 'reason': d.reason,
                            **({'kind': a['kind']} if 'kind' in a else {})})     # log entries (D5 handlers) only
            if a['flight'] not in ids:
                continue
            i = ids.index(a['flight'])
            if d.status == 'approved':
                if 'start' in a and env.waiting[i]:   # E4 booked it from another pad of its depot
                    env._spawns[i][:2] = a['start']
                env.set_route(i, d.waypoints, departure=d.t_dep)
            elif a['why'].endswith('-> held') and env.waiting[i]:
                env.departures[i] = np.inf            # stays parked until E4 books it again (or cancels it)
            elif a['why'].endswith('-> cancelled') and env.waiting[i]:
                env.cancel(i)

    called = {}                                   # emergency id -> {t, status, t_dep}
    every = max(1, int(round(1.0 / dt)))
    close = {t: {} for t in NEAR}                 # pair -> first time below the threshold
    min_sep = np.inf
    info = {}
    was_landed, was_crashed = env.landed.copy(), env.crashed.copy()
    for step in range(cfg['environment']['max_steps']):
        acts = policy.act(obs, env, n)
        for i in np.flatnonzero(factor < 1.0):
            a = acts[key[i]]
            acts[key[i]] = [*(np.asarray(a[:3]) * factor[i]).tolist(), *list(a[3:])]
        if bird_tally is not None:                # who was guarded when the command was made, before the step
            b_on = np.zeros(n, bool) if getattr(bguard, 'active', None) is None else bguard.active[:n].copy()
            w_on = np.zeros(n, bool) if getattr(wguard, 'active', None) is None else wguard.active[:n].copy()
            crashed_before = env.crashed.copy()
        obs, _, done, info = env.step(acts)
        t = (step + 1) * dt
        if bird_tally is not None:
            bird_tally['guard_steps'] += int(b_on[:n_f].sum())
            bird_tally['both_steps'] += int((b_on & w_on)[:n_f].sum())
            for i in np.flatnonzero((env.crashed & ~crashed_before)[:n_f]):
                if env.bird_crashed[i]:
                    bird_tally['crashed_bird'] += 1
                    bird_tally['guard_active_at_crash'] += int(b_on[i])
                    bird_tally['wire_guard_at_crash'] += int(w_on[i])
        air = np.flatnonzero(~(env.waiting | env.landed | env.crashed))
        pos = env.adapter.get_positions()
        if feed is not None and feed.step(t, pos) and (step + 1) % every:
            # a motor failure's emergency report: E3 / E4 look at it now, not at the next 1 Hz tick (the fall
            # ends within a second); on a tick the check below does it. Same inputs as the tick's, without forgetting
            quiet = set(silent(tm.latest, t))
            now = {fid: r for fid, r in tm.latest.items() if fid not in quiet}
            acts_now = []
            utm_check(t, {fid: r.pos for fid, r in now.items()},
                      {fid: predicted_path(r, t) for fid, r in now.items()} if args.risk == 'intent' else None, acts_now)
            apply_acts(acts_now)
        if rec is not None and (step + 1) % every_frame == 0:
            rec.frame(t, pos, status())
            if env.birds is not None:
                rec.bird_frame(env.birds.positions(), env.birds.radii[0], guard_on())
        if rec is not None:                       # arrivals and crashes as events (the E5 dashboard)
            for i in np.flatnonzero(env.landed & ~was_landed):
                if not env.forced_down[i]:        # a forced landing is not an arrival
                    rec.event(t, 'arrived', flight=ids[i])
            for i in np.flatnonzero(env.crashed & ~was_crashed):
                rec.event(t, 'crashed', flight=ids[i], **({'cause': 'bird'} if env.bird_crashed[i] else {}))
            if feed is not None:
                for kind, i, what in feed.new_events():
                    rec.event(t, kind, flight=ids[i], **({'failure_type': what} if what else {}))
            was_landed, was_crashed = env.landed.copy(), env.crashed.copy()
        if wresp is not None and (step + 1) % every == 0:
            from utm.wire_response import Flight
            reports = getattr(policy, 'reports', None) or []
            for _, pts in reports[n_reports:]:
                wresp.learn(pts)
            n_reports = len(reports)
            gone = env.waiting | env.landed | env.crashed
            fl = [Flight(i, ids[i], tuple(map(float, pos[i])), tuple(env._spawns[i][:2]), tuple(env.goals[i][:2]),
                         float(env._cruise.get(key[i], np.inf)), not gone[i],
                         bool(env.waiting[i] and not env.cancelled[i] and not env.crashed[i])) for i in range(n_f)]
            for i, what, d in wresp.check(t, fl):
                if what == 'repad':               # 1: still on its pad: booked from / to clear pads
                    dec, new_start = d
                    if new_start is not None:
                        env._spawns[i][:2] = new_start
                    env.set_route(i, dec.waypoints, departure=dec.t_dep)
                elif what == 'slide':             # 2: out from under the wire, at its height
                    env.hold(i, d)
                elif what in ('back_to_pad', 'slide_in'):
                    env.set_route(i, d)
                else:                             # takeoff / landing: the Planner's new route
                    env.set_route(i, d.waypoints)
                wire_replans.append({'t': round(t, 2), 'flight': ids[i], 'why': what})
        if (step + 1) % every == 0:
            here, paths = {ids[i]: pos[i] for i in air}, None
            if tm is not None:
                states = {}
                for i in air:
                    if feed is not None and feed.reported_now(i, t):
                        continue
                    vel = (pos[i] - prev[i]) / (every * dt) if i in prev else np.zeros(3)
                    states[ids[i]] = (pos[i], vel, intent_of(i, pos[i], vel, t),
                                      *([feed.status(i)] if feed is not None else []))
                tm.send(t, states)
                tm.receive(t)
                for fid in silent(tm.latest, t):  # no report for LINK_TIMEOUT_S: landed, crashed or
                    tm.forget(fid)                #   link lost (never the simulator's truth)
                here = {fid: r.pos for fid, r in tm.latest.items()}
                if args.risk == 'intent':
                    paths = {fid: predicted_path(r, t) for fid, r in tm.latest.items()}
                    monitor.blind = {fid for fid in tm.latest if fid not in monitor.plans}   # no flight plan: intruders
            prev = {i: pos[i].copy() for i in air}
            acts_e4 = []
            for k, (t_on, z) in enumerate(zones):
                if not zone_on[k] and t >= t_on:
                    zone_on[k] = True
                    if rec is not None:
                        rec.zone_on(t, z.id)
                    if e4 is not None:
                        acts_e4 += e4.add_zone(z, t, here)
            for i, x in calls.items():
                if ids[i] not in called and t >= x['t']:
                    fp = FlightPlan(ids[i], tuple(x['start']), tuple(x['goal']), int(x.get('layer', 0)), t, int(x.get('priority', 1)),
                                    x.get('operator', 'emergency'))
                    got = (e4.emergency(fp, t, here) if e4 is not None      # first: the emergency itself
                           else [{'t': t, 'flight': fp.id, 'why': 'emergency', 'decision': sky.submit(fp, now=t)}])
                    acts_e4 += got
                    d = got[0]['decision']
                    called[fp.id] = {'t': round(t, 2), 'status': d.status, 't_dep': d.t_dep}
                    if d.status == 'approved' and monitor is not None:
                        monitor.plans[fp.id] = d          # E3 watches it like any planned flight
                    elif d.status != 'approved':          # refused: it never takes off, the run doesn't wait
                        env.cancel(i)
            utm_check(t, here, paths, acts_e4)
            if clog is not None:                  # before this tick's re-plans: the booking the drone was flying
                clog.record(t, {ids[i]: pos[i] for i in air if i < n_f or i in calls})
            if rec is not None:
                rec.tick(t, monitor, paths)
            apply_acts(acts_e4)
            live = set().union(*[zk for (_, z), zk, on in zip(zones, zkeys, zone_on)
                                 if on and (z.permanent or any(a <= t < b for a, b in z.active))]) if zones else set()
            if live:
                for i in air:
                    if (sky.sky.cell(pos[i][0], pos[i][1]), sky.layer_of(pos[i][2])) in live:
                        entered.add(ids[i])
                        inside_s += 1.0
        if len(air) > 1:
            p = pos[air]
            d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
            iu = np.triu_indices(len(air), 1)
            dd = d[iu]
            min_sep = min(min_sep, float(dd.min()))
            for th in NEAR:
                for k in np.flatnonzero(dd < th):
                    close[th].setdefault((int(air[iu[0][k]]), int(air[iu[1][k]])), t)
        if done:
            break
    if rec is not None and (not rec.log['frames']['t'] or rec.log['frames']['t'][-1] != round(t, 3)):
        rec.frame(t, env.adapter.get_positions(), status())   # the final state, unless just recorded
        if env.birds is not None:
            rec.bird_frame(env.birds.positions(), env.birds.radii[0], guard_on())
    env.close()
    reached = np.asarray(info.get('drone_reached_goal', [False] * n), dtype=bool)
    home = {y['flight'] for y in replans if y['status'] == 'approved' and y['reason'] == 'return to base'}
    home |= {y['flight'] for y in wire_replans if y['why'] == 'back_to_pad'}     # called off on its pad: not arrived
    arrived = sum(1 for i in range(n_f) if reached[i] and ids[i] not in home and not env.forced_down[i])   # at the ORIGINAL goal
    out = {'flights': n_f, 'intruders': len(extra), 'arrived': arrived,
           'crashed': int(env.crashed[:n_f].sum()), 'crashed_all': int(env.crashed.sum()),
           'pairs_below_2.0': len(close[2.0]), 'pairs_below_1.4': len(close[1.4]),
           'pairs_below_1.4_with_intruder': sum(1 for a, b in close[1.4]
                                                if (a >= n_f and a not in calls) or (b >= n_f and b not in calls)),
           'min_separation_m': None if min_sep == np.inf else round(min_sep, 3),
           'zone_entries': len(entered), 'zone_seconds': inside_s,
           'emergencies': [{'id': ids[i], **called.get(ids[i], {'t': None, 'status': 'never called'}),
                            'arrived': bool(reached[i])} for i in calls],
           'cancelled': int(env.cancelled[:n_f].sum()),
           'refile_held': len({y['flight'] for y in replans if str(y['why']).endswith('-> held')}),
           'refile_rebooked': len({y['flight'] for y in replans if str(y['why']).endswith('-> re-filed')}),
           'returned': len(home),
           'replans': replans,
           **crash_places(env, n_f, ids),
           'takeoff_held': int(env.takeoff_held[:n_f].sum()),
           'pad_wait_gave_up': int(env.pad_wait_gave_up[:n_f].sum())}
    if getattr(env, 'hidden_wires', None) is not None:
        out.update(stuck_places(env, n_f, reached, [ids[i] in home for i in range(n_f)], pos, ids, wresp))
    sh = getattr(policy, 'stats', None) if getattr(args, 'shield', False) else None
    if sh is not None and 'shield_steps' in sh:
        out['shield'] = {'takeovers': sh['takeovers'], 'seconds': round(sh['shield_steps'] * dt, 1),
                         'drone_seconds': round(sh['drone_steps'] * dt, 1)}
    if wresp is not None:
        out['wire_replan'] = {**wresp.stats, 'log': wire_replans, 'failures': wresp.failures}
    if getattr(args, 'roof_z', None) is not None and plan == 'e1':
        ks = {roof_layer(z) for z in args.roof_z}
        hi = [i for i in range(n_f) if len(routes[i]) > 2 and sky.layer_of(routes[i][1][2]) in ks]
        out['roof_band'] = {'flights': len(hi), 'arrived': sum(bool(reached[i]) and ids[i] not in home for i in hi)}
    if bird_tally is not None:                    # --birds: bird strikes, and the bird guard against the wire guard
        out['birds'] = {'count': env.bird_cfg['count'], 'guard': bguard is not None,
                        'crashed_bird': bird_tally['crashed_bird'],
                        'guard_active_at_crash': bird_tally['guard_active_at_crash'],
                        'wire_guard_at_crash': bird_tally['wire_guard_at_crash'],
                        'guard_seconds': round(bird_tally['guard_steps'] * dt, 1),
                        'both_guards_seconds': round(bird_tally['both_steps'] * dt, 1)}
    wg = getattr(policy, 'wire_stats', None) if getattr(args, 'wire_guard', False) else None
    if wg is not None:
        out['wire_guard'] = {'takeovers': wg['takeovers'], 'seconds': round(wg['guard_steps'] * dt, 1),
                             'stopped_seconds': round(wg['stopped_steps'] * dt, 1),
                             'pieces_detected': wg['pieces_detected'], 'shared_points': wg['shared_points'],
                             'reports': len(getattr(policy, 'reports', None) or [])}
    if on:
        out['forced_down'] = int(env.forced_down[:n_f].sum())
        out['failures'] = feed.results(reached, replans)
        out['false_alerts'] = feed.false_alerts
    if monitor is not None:
        warn, warn_high, detail = [], [], []
        for (a, b), t_close in close[1.4].items():
            before = [e for e in monitor.events if e['flight'] in (ids[a], ids[b]) and e['state'] != 'ok'
                      and t_close - args.horizon <= e['t'] <= t_close]
            first = [e['t'] for e in before]
            high = [e['t'] for e in before if e['risk'] == 'high']
            warn.append(None if not first else round(t_close - min(first), 2))
            warn_high.append(None if not high else round(t_close - min(high), 2))
            recent = [y for y in replans if y['flight'] in (ids[a], ids[b]) and t_close - 10.0 <= y['t'] <= t_close]
            detail.append({'a': ids[a], 'b': ids[b], 't': round(t_close, 2), 'warning_s': warn[-1],
                           'replanned_within_10s': recent})
        close_t = {}                                  # flight id -> times it was in a close pair
        for (a, b), t_close in close[1.4].items():
            close_t.setdefault(ids[a], []).append(t_close)
            close_t.setdefault(ids[b], []).append(t_close)
        alerts = [e for e in monitor.events if e['state'] != 'ok']
        hit = [any(e['t'] <= tc <= e['t'] + args.horizon for tc in close_t.get(e['flight'], ())) for e in alerts]
        out['high_alerts'] = sum(e['risk'] == 'high' for e in alerts)
        out['high_alerts_followed'] = int(sum(h for e, h in zip(alerts, hit) if e['risk'] == 'high'))
        out['close_pair_high_warning_s'] = warn_high
        if tm is not None:
            out['telemetry'] = {'sent': tm.sent, 'lost': tm.lost}
        out['e3'] = {**monitor.summary(), 'events': monitor.events}
        out['close_pair_warning_s'] = warn
        out['close_pairs'] = detail
        out['alerts_followed_by_close_pass'] = int(sum(hit))
        tags = {ids[i]: 'disrupted' if late[i] > 0 or slow[i] < 1.0 else 'clean' for i in range(n_f)}
        tags.update({ids[i]: 'emergency' for i in calls})
        out['conformance'] = clog.report(tags)
    if mode == 'fed':
        out['federation'] = monitor.stats()
    if rec is not None:
        rec.finish(out, monitor)
    return out


PAD_CRASH_M = 2.0 * LAND_RADIUS_M                 # m from its own pad: a crash there counts as a pad crash


def hidden_wires_for(seed, sky, bounds, args):
    """This seed's hidden wires (--hidden-wires): (M, 2, 3) line pieces. The lines run straight over open ground
    (the ground-layer map's free cells; streets may be crossed), at least 20 m long; their own random numbers,
    so the flights and everything else stay the same."""
    g = sky._grid(0)
    rng = np.random.RandomState(10007 * seed + 17)
    lines = wires_across_open(lambda x, y: g.inside((x, y)) and g.free(g.to_cell((x, y))), bounds,
                              args.hidden_wires, rng, min_len=20.0)
    return wire_segments([w.points for w in lines], rng, z_range=tuple(args.hidden_wire_z))


def crash_places(env, n_f, ids):
    """The flights' crashes by place: into a hidden wire (--hidden-wires), at a pad (within PAD_CRASH_M of its
    own take-off or landing pad horizontally and more than 0.5 m below its cruise height: taking off or
    landing), into a building on the way, or with another drone (or bird) on the way: what the pilot's
    dodging is for."""
    pad = building = air = wire = bird = 0
    for i in np.flatnonzero(env.crashed[:n_f]):
        p, kind = env.crash_pos[i], env.crash_kind[i]
        zc = env._cruise.get(f'drone_{i}', np.inf)
        near = min(np.hypot(*(p[:2] - env._spawns[i][:2])), np.hypot(*(p[:2] - env.goals[i][:2]))) < PAD_CRASH_M
        if kind == 'wire':
            wire += 1
        elif kind == 'bird':
            bird += 1
        elif near and p[2] < zc - 0.5:
            pad += 1
        elif kind == 'obstacle':
            building += 1
        else:
            air += 1
    out = {'crashed_pad': pad, 'crashed_building': building, 'crashed_air': air}
    if getattr(env, 'bird_cfg', None) is not None:
        out['crashed_bird'] = bird
    if getattr(env, 'hidden_wires', None) is not None:
        close = np.asarray(env.wire_min_dist[:n_f])
        out.update(crashed_wire=wire, wire_within_1m=int((close < 1.0).sum()), wire_within_2m=int((close < 2.0).sum()))
    return out


PAD_WIRE_M = 2.0                  # m: a pad this close (horizontally) to a hidden wire is under it
STUCK_NEAR_M = 3.0                # m: a stuck flight this close to one of its pads is stuck at that pad


def stuck_places(env, n_f, reached, went_home, pos, ids=None, wresp=None):
    """The flights that neither arrived nor crashed (nor were cancelled or sent home) at the end of a hidden-wire
    run: still flying when time ran out. Where: at its take-off pad with a hidden wire over that pad, at its landing
    pad with one over that pad, never took off (held on its pad), or elsewhere. pos: the drones' last positions.
    ids: the flights' ids, to list each stuck one (stuck_list: id, where, last position, and with wresp whether the
    UTM had learned a wire over its take-off / landing pad)."""
    flat = np.array(env.hidden_wires, dtype=float)
    flat[..., 2] = 0.0
    def under(xy):
        return distance_to_segments(flat, [[xy[0], xy[1], 0.0]])[0] < PAD_WIRE_M
    out = dict(stuck=0, stuck_takeoff_wire=0, stuck_landing_wire=0, stuck_never_left=0, stuck_other=0)
    where = []
    for i in range(n_f):
        if reached[i] or env.crashed[i] or env.cancelled[i] or went_home[i]:
            continue
        out['stuck'] += 1
        a, b, p = np.asarray(env._spawns[i])[:2], np.asarray(env.goals[i])[:2], np.asarray(pos[i])[:2]
        kind = ('never_left' if env.waiting[i] else 'takeoff_wire' if np.hypot(*(p - a)) < STUCK_NEAR_M and under(a)
                else 'landing_wire' if np.hypot(*(p - b)) < STUCK_NEAR_M and under(b) else 'other')
        out['stuck_' + kind] += 1
        if ids is not None:
            where.append({'flight': ids[i], 'where': kind, 'pos': [round(float(v), 2) for v in pos[i]],
                          'goal': [round(float(v), 2) for v in b],
                          **({'learned_over_start': wresp.under(a), 'learned_over_goal': wresp.under(b)}
                             if wresp is not None else {})})
    if ids is not None:
        out['stuck_list'] = where
    return out


TRACK_MARGIN_M = Settings().radius - 1.0          # 1.1 m: the default radius is 2 m / 2 + this


def roof_layer(z):
    """The Planner's layer (2 m each from layer_floor) holding height z."""
    s = Settings()
    return int((float(z) - s.layer_floor) // s.layer_height)


BIRD_DETECTOR = {'enabled': True, 'mode': 'realistic', 'range_m': 12.0, 'fov_deg': 360.0, 'tracker': 'kalman',
                 'kalman_q': 2.0, 'share': False, 'birds_in_slots': False}     # as the live dashboard (utm_server LIVE_BIRDS)
BIRD_GUARD = {'enabled': True, 'layer_spacing_m': 2.0, 'turn_s': 1.2}


def bird_block(count, guard, seed, bounds):
    """environment.birds for --birds: count birds aimed at the routes inside the map, seeded with the run, the
    dashboard's detector always on (so guard off vs on differ only in the guard), the guard when asked."""
    return {'enabled': True, 'count': int(count), 'radius': 0.12, 'seed': int(seed), 'spawn': 'timed',
            'bounds': [list(map(float, b)) for b in bounds], 'detector': dict(BIRD_DETECTOR),
            'guard': dict(BIRD_GUARD) if guard else None}


def apply_pad_queue(args, cfg):
    """--pad-queue: drones bound for one pad line up PAD_QUEUE_M apart, and goal-hold also takes in one that
    stops within PAD_QUEUE_STALL_M of its pad (as run_scenario does for scenarios/ecity_city.yaml)."""
    args.pad_queue_m = PAD_QUEUE_M
    cfg.setdefault('goal_hold', {})['stall_dist'] = PAD_QUEUE_STALL_M


def planner_settings(args):
    """E1's settings, with --separation (m) turned into its booking radius: separation / 2 + the
    tracking margin. None keeps E1's own (2 m -> 2.1 m). --roof-z: layers 0, 1 and the ones over the roofs
    are open, the penalty for leaving the preferred layer counted in open layers (the first band up is one step).
    --route-margin: routes keep this far (m) from walls beyond the drone's radius (E1's own: 0.35 m)."""
    s = Settings()
    if getattr(args, 'separation', None) is not None:
        s.radius = args.separation / 2.0 + TRACK_MARGIN_M
    if 'prof' in (getattr(args, 'planner_fixes', None) or []):
        for k, v in PROFILE.items():
            setattr(s, k, v)
    if getattr(args, 'roof_z', None) is not None:
        ks = sorted({roof_layer(z) for z in args.roof_z})
        s.n_layers, s.layers_open, s.layer_penalty_by = ks[-1] + 1, (0, 1, *ks), 'open'
    if getattr(args, 'route_margin', None) is not None:
        from envs.scenario_manager import DRONE_RADIUS
        s.inflate = DRONE_RADIUS + args.route_margin
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--map', choices=['city', 'osm-crop', 'osm-chickpet', 'osm-ecity200', 'osm-chickpet200'], default='city',
                    help='osm-ecity200 / osm-chickpet200: the 200 m crops (scripts/preview_route.py CROPS200)')
    ap.add_argument('--level', default='medium', help="--map city: easy | medium | hard (50 m) or real (160 m, envs/city_generator.py REAL_SCALE)")
    ap.add_argument('--flights', type=int, default=20)
    ap.add_argument('--window', type=float, default=60.0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22])
    ap.add_argument('--p-late', type=float, default=0.25)
    ap.add_argument('--late', type=float, nargs=2, default=[5.0, 15.0], help='take-off delay range (s)')
    ap.add_argument('--p-slow', type=float, default=0.25)
    ap.add_argument('--slow', type=float, default=0.6, help='speed factor of slow drones')
    ap.add_argument('--intruders', type=int, default=2)
    ap.add_argument('--modes', nargs='+', default=['no_e1', 'e1'], choices=['no_e1', 'e1', 'e4', 'fed'])
    ap.add_argument('--providers', type=int, default=3, help='mode fed: how many service providers')
    ap.add_argument('--dir-res', type=int, default=12, help='mode fed: H3 resolution of the shared directory')
    ap.add_argument('--provider-map', default=None, metavar='OP=P,...',
                    help="mode fed: which provider serves each operator, e.g. 'op0=P0,op1=P1,*=P2' ('*': every other "
                         "operator); 'real' = two big operators with their own provider and one shared provider for "
                         "the rest (utm/federation.py REAL_WORLD_MAP). Default: flights dealt to --providers in turn")
    ap.add_argument('--zone-at', type=float, default=None,
                    help='a no-fly zone appears at this time (s)')
    ap.add_argument('--zone-place', choices=['busiest', 'random'], default='busiest',
                    help='where: the tile that cuts the most routes, or a random tile that cuts one')
    ap.add_argument('--risk', choices=['booking', 'intent'], default='booking', help="E3's risk rule (intent: E2)")
    ap.add_argument('--intent-profile', action='store_true',
                    help='E2 option D: intents include the climb and the landing')
    ap.add_argument('--blind-margin', type=float, default=0.0,
                    help='E2 option B (small): extra m of radius for pairs with a drone that has no flight plan')
    ap.add_argument('--simulator', choices=['pybullet', 'webots_l2_multi'], default='pybullet',
                    help='webots_l2_multi: one run per command (one seed, mode and pilot), one Webots per process')
    ap.add_argument('--land-latch-m', type=float, default=None, help='C5 landing option (default: off)')
    ap.add_argument('--land-vz-max', type=float, default=None, help='C5 landing option (default: off)')
    ap.add_argument('--telemetry', type=float, nargs=3, default=None, metavar=('NOISE_M', 'DELAY_S', 'LOSS'),
                    help='the UTM hears the drones through reports (default: true positions)')
    ap.add_argument('--zone-for', type=float, default=None, help='zone active this many s (default: permanent)')
    ap.add_argument('--pilots', nargs='+', default=['simple', 'blind', 'learned'], choices=list(PILOTS),
                    help='orca / mvp: the classical baselines (tuned settings: --orca-config, --mvp-config), '
                         'with the same goal-hold as the learned pilot')
    ap.add_argument('--orca-config', default=ORCA_CONFIG, help="a config whose 'orca' block is used by --pilots orca")
    ap.add_argument('--mvp-config', default=None, help="a config whose 'mvp' block is used by --pilots mvp "
                                                         "(default: baselines/mvp.py's defaults)")
    ap.add_argument('--silent-intruders', action='store_true',
                    help='the intruders broadcast nothing: nobody hears them over Remote ID (needs --neighbour-set); '
                         'cameras (kind=fused) can still see them')
    ap.add_argument('--no-e1-all', action='store_true',
                    help='no_e1 flies every request, also the ones E1 refused (capacity curves: without the '
                         'Planner nobody turns traffic away); e1 / e4 are unchanged')
    ap.add_argument('--demand', choices=['random', 'hubs'], default='random',
                    help='requests: random pads (random_requests) or depot traffic (hub_requests)')
    ap.add_argument('--hubs', type=int, default=3, help='--demand hubs: depots')
    ap.add_argument('--pads-per-hub', type=int, default=4, help='--demand hubs: pads per depot')
    ap.add_argument('--drops', type=int, default=60, help='--demand hubs: drop points')
    ap.add_argument('--hub-share', type=float, default=0.8, help='--demand hubs: share of flights depot -> drop')
    ap.add_argument('--pad-gap', type=float, default=None,
                    help='s between take-offs from one pad without the Planner (default: 5 with hubs, else off)')
    ap.add_argument('--takeoff-wait-clear-m', type=float, default=None,
                    help='m: a drone due to take off waits on its pad while another drone is low over it, closer '
                         'than this (taking off or landing there); default off')
    ap.add_argument('--pad-wait-max-s', type=float, default=None,
                    help='s: a drone kept waiting for its pad (--takeoff-wait-clear-m, --land-wait-clear-m) this '
                         'long goes anyway (SwarmEnv schedule.pad_wait_max_s); default off: it waits for ever')
    ap.add_argument('--land-wait-clear-m', type=float, default=None,
                    help='m: a drone holds at cruise above its pad while another drone is low over it, closer '
                         'than this (SwarmEnv schedule.land_wait_clear_m); default off')
    ap.add_argument('--planner-fixes', nargs='+', default=[], choices=PLANNER_FIXES,
                    help=f"pad: a depot flight may take any of its depot's pads (the earliest arrival); queue: a "
                         f"request with no slot is asked again every {RETRY_S:g} s (up to {GIVE_UP_S:g} s) instead "
                         f"of refused; prof: the Planner books the climb and descent the scenarios book "
                         f"({PROFILE}). Default: none (the Planner as in the first paper)")
    ap.add_argument('--birds', type=int, default=0, metavar='N',
                    help='N birds per run, each aimed at a flight\'s route at about the time it is there (envs/birds.py, '
                         'timed spawn), with the onboard bird detector of the live dashboard; default 0 (none)')
    ap.add_argument('--bird-guard', action='store_true',
                    help='the bird guard (modules/bird_guard.py) on, as in the live dashboard; needs --birds')
    ap.add_argument('--pad-queue', action='store_true',
                    help=f"drones bound for one pad line up for it ({PAD_QUEUE_M:g} m apart) and goal-hold takes in one "
                         f"that stops within {PAD_QUEUE_STALL_M:g} m of its pad, as the dashboard's pad queue switch; default off")
    ap.add_argument('--demo-landing', action='store_true',
                    help='land as the scenarios and the dashboard do: ' + ', '.join(f'{k} {v:g}' for k, v in DEMO_LANDING.items())
                         + ' (overrides --land-latch-m / --land-vz-max); default off')
    ap.add_argument('--max-delay', type=float, default=None,
                    help="s E1 may hold a flight before refusing it (default: E1's own, 60)")
    ap.add_argument('--separation', type=float, default=None,
                    help='m: the separation the Planner books for; its radius is separation / 2 + the 1.1 m '
                         'tracking margin (default: E1\'s own, 2 m -> 2.1 m). The Monitor uses the same radius')
    ap.add_argument('--cruise-speed', type=float, default=None,
                    help="m/s the Planner books flights at (default: E1's own, 1.5); the requests are drawn first, "
                         "so every speed plans the same requests")
    ap.add_argument('--classical-speed', type=float, default=None,
                    help='m/s ORCA / MVP cruise at (their pref_speed; default: the tuned block, 2.0)')
    ap.add_argument('--final-test', action='store_true',
                    help='allow the test seeds 10-19 (the final run, once, on a frozen commit)')
    ap.add_argument('--failures', type=float, default=None, metavar='P',
                    help='D5: each approved flight has this probability of one failure (default: none, nothing drawn)')
    ap.add_argument('--failure-types', nargs='+', default=list(FAILURE_TYPES), choices=list(FAILURE_TYPES))
    ap.add_argument('--horizon', type=float, default=20.0, help='alert precision: close pass within this many s')
    ap.add_argument('--neighbour-set', action='append', default=[], metavar='KEY=VALUE',
                    help='the drones learn about each other from Remote ID-style broadcasts instead of the exact '
                         'simulator states (modules/neighbour_source.py), e.g. --neighbour-set rate_hz=1; any '
                         'setting switches the source to kind=remote_id (the intruders broadcast too)')
    ap.add_argument('--hidden-wires', type=int, default=0, metavar='N',
                    help='N overhead wires nobody planned for, per seed (utm/wires.py: straight lines across open '
                         'ground, at heights --hidden-wire-z, sagging); a drone that touches one crashes (wire)')
    ap.add_argument('--hidden-wire-z', type=float, nargs=2, default=(3.0, 6.0), metavar=('LO', 'HI'),
                    help='m: the hidden wires hang between their poles at a height drawn from [LO, HI]')
    ap.add_argument('--shield', action='store_true',
                    help='learned pilot: a last-moment give-way rule (stop closing, keep right) while another drone '
                         'is about to come too close (modules/drone_shield.py)')
    ap.add_argument('--shield-set', action='append', default=[], metavar='KEY=VALUE',
                    help="a 'shield' setting, e.g. --shield-set miss_m=1.2 (needs --shield)")
    ap.add_argument('--wire-guard', action='store_true',
                    help='a forward radar (range, cone, misses, delay) sees the hidden wires and the drone climbs over '
                         'or drops under them (modules/wire_guard.py; needs --hidden-wires)')
    ap.add_argument('--wire-guard-set', action='append', default=[], metavar='KEY=VALUE',
                    help="a 'wire_guard' setting, e.g. --wire-guard-set p_detect=0.7 (needs --wire-guard)")
    ap.add_argument('--wire-replan', action='store_true',
                    help='step 3: the UTM learns the wires the drones report and re-plans the flights a learned wire '
                         'traps at a pad (utm/wire_response.py; needs --wire-guard with share=true; modes e1 / e4)')
    ap.add_argument('--roof-z', type=float, nargs='+', default=None, metavar='M',
                    help='bands over the roofs: the Planner may also book the 2 m layers holding these heights (the '
                         'demo: 14 16, i.e. 13-15 and 15-17 m), routed around only the buildings that reach into them; '
                         'the drones booked on them fly '
                         'with the high-flight settings (cruise_z_bias 0.9, land_step_m 2, altitude cap 3.5 m), the '
                         'others exactly as without it (modes e1 / e4)')
    ap.add_argument('--refile-fixes', action='store_true',
                    help='E4 re-files a flight still on its pad (after an intruder, an alert or a zone) as the Planner '
                         'books it: any free pad of its depot, and held and asked again every 10 s for up to 300 s '
                         'instead of cancelled (utm/contingency.py; modes e4 / fed; pads need --planner-fixes pad)')
    ap.add_argument('--out', default=None)
    ap.add_argument('--route-margin', type=float, default=None,
                    help="m routes keep from walls beyond the drone's radius (E1's own 0.35 m; the pilot's p99 "
                         "cross-track error is 1.1 m, utm/strategic_planner.py)")
    ap.add_argument('--open-pads', action='store_true',
                    help="--demand hubs: depots and drop points at the most open spots (crossings, plazas, parks; "
                         "utm/demand.py drop_place 'open') instead of anywhere in the pad area")
    ap.add_argument('--drop-sep', type=float, default=6.0, help='--open-pads: m between drop points')
    ap.add_argument('--pad-clearance', type=float, default=None, help='m from any building to a generated pad (utm/demand.py default 1.5)')
    ap.add_argument('--trace', default=None, help='record the run (utm.flight_log.FlightLog) to this file: one seed, one mode')
    args = ap.parse_args()
    if any(10 <= s <= 19 for s in args.seeds) and not args.final_test:
        ap.error('seeds 10-19 are reserved for test runs (the final run: --final-test)')
    if args.final_test:
        print('FINAL TEST RUN on seeds', args.seeds, '- run once, on a frozen commit', flush=True)
    for k in ('cruise_speed', 'classical_speed'):
        v = getattr(args, k)
        if v is not None and not 0.0 < v <= 2.0:
            ap.error(f"--{k.replace('_', '-')} must be in (0, 2] m/s (the drones' v_max)")
    if args.separation is not None and not args.separation > 0.0:
        ap.error('--separation must be positive (m)')
    if args.silent_intruders and not args.neighbour_set:
        ap.error('--silent-intruders needs broadcast neighbour information (--neighbour-set ...)')
    if args.failures is not None:
        if not 0.0 <= args.failures <= 1.0:
            ap.error('--failures P: P must be in [0, 1]')
        if 'no_e1' in args.modes:
            ap.error('--failures needs the UTM to hear the drones: modes e1 / e4 only (drop no_e1)')
        if 'fed' in args.modes:
            ap.error('--failures is not federated (drop fed)')
        if args.simulator != 'pybullet':
            ap.error('--failures is PyBullet only (Webots has no set_falling)')
    if args.simulator != 'pybullet' and len(args.seeds) * len(args.modes) * len(args.pilots) > 1:
        ap.error('Webots: one run per command (one seed, one mode, one pilot)')

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg.pop('scenario_mix', None)
    cfg['environment']['collision_physics'] = False
    cfg.setdefault('obstacles', {})['enabled'] = False
    if args.shield_set and not args.shield:
        ap.error('--shield-set needs --shield')
    for kv in args.shield_set:
        k, v = kv.split('=', 1)
        cfg.setdefault('shield', {})[k] = yaml.safe_load(v)
    if args.wire_guard and not args.hidden_wires:
        ap.error('--wire-guard needs --hidden-wires (it guards against wires the Planner does not know)')
    if args.wire_guard_set and not args.wire_guard:
        ap.error('--wire-guard-set needs --wire-guard')
    if args.wire_replan and 'share=true' not in [x.replace(' ', '').lower() for x in args.wire_guard_set]:
        ap.error('--wire-replan needs --wire-guard --wire-guard-set share=true (the UTM learns wires from the reports)')
    for kv in args.wire_guard_set:
        k, v = kv.split('=', 1)
        cfg.setdefault('wire_guard', {})[k] = yaml.safe_load(v)
    if args.pad_queue:
        apply_pad_queue(args, cfg)
    if args.demo_landing:
        for k, v in DEMO_LANDING.items():
            setattr(args, k, v)
    if args.bird_guard and not args.birds:
        ap.error('--bird-guard needs --birds')
    if args.birds and getattr(args, 'simulator', 'pybullet') != 'pybullet':
        ap.error('--birds needs the PyBullet simulator')
    if args.roof_z is not None:
        low = [z for z in args.roof_z if roof_layer(z) < 2]
        if low:
            ap.error(f'--roof-z {low[0]:g} is in the low layers (layer {roof_layer(low[0])}); give heights of 5 m or more')
        for key, v in (('cruise_z_bias', 0.9), ('land_step_m', 2.0), ('los_below_cruise', True),
                       ('high_from_m', Settings().layer_floor + 2 * Settings().layer_height)):
            setattr(args, key, v)                 # the high-flight settings, for the drones booked high only
        cfg.setdefault('observation', {})['altitude_cap'] = 3.5
    if args.neighbour_set:
        ns = cfg.setdefault('observation', {}).setdefault('neighbour_source', {})
        ns['kind'] = 'remote_id'
        for kv in args.neighbour_set:
            k, v = kv.split('=', 1)
            ns[k] = yaml.safe_load(v)

    rows = []
    for seed in args.seeds:
        args.seed = seed
        layout, bounds = load_map(args)
        sky = StrategicPlanner(layout, bounds, settings=planner_settings(args))
        args.hidden_wire_segs = hidden_wires_for(seed, sky, bounds, args) if args.hidden_wires else None
        if args.birds:
            cfg['environment']['birds'] = bird_block(args.birds, args.bird_guard, seed, bounds)
        if getattr(args, 'max_delay', None) is not None:
            sky.s.max_delay = float(args.max_delay)
        demand, depots = None, ()
        args.depots = ()
        fixes = getattr(args, 'planner_fixes', None) or []
        if getattr(args, 'demand', 'random') == 'hubs' and 'pad' in fixes:
            reqs, demand, depots = hub_requests(seed, layout, bounds, sky, args.flights, args.window, args,
                                                with_depots=True)
            args.depots = [tuple(map(tuple, pads)) for pads in depots]
        elif getattr(args, 'demand', 'random') == 'hubs':
            reqs, demand = hub_requests(seed, layout, bounds, sky, args.flights, args.window, args)
        else:
            reqs = random_requests(np.random.RandomState(seed), sky, args.flights, window=args.window)
        if getattr(args, 'cruise_speed', None) is not None:
            sky.s.v_cruise = float(args.cruise_speed)
        orig = {fp.id: fp for fp in reqs}
        asked0 = list(reqs)                       # the requests as first made (mode fed plans them again)
        if fixes:                                 # the requests as finally asked (their pads), for the refused ones
            decisions, flights, reqs = plans_fixed(sky, reqs, fixes, depots)
        else:
            decisions, flights = plans(sky, reqs)
        fed = None
        if 'fed' in args.modes:                  # the same requests through the providers: the same approvals
            fed = FederatedUTM(layout, bounds, n_providers=args.providers, res=args.dir_res, settings=sky.s,
                               assign=provider_assign(args))
            if fixes:                             # the providers ask again and pick pads the same way
                fdec, _, fasked = plans_fixed(fed, asked0, fixes, depots)
            else:
                fdec, fasked = [fed.submit(fp) for fp in reqs], reqs
            for fp, q, d, f in zip(reqs, fasked, decisions, fdec):
                if ((f.status, f.t_dep, f.layer, f.waypoints) != (d.status, d.t_dep, d.layer, d.waypoints)
                        or (q.start, q.goal) != (fp.start, fp.goal)):
                    raise RuntimeError(f'federated planning differs from central for {fp.id}')
        rng = np.random.RandomState(5000 + seed)
        late, slow = disruptions(rng, flights, args)
        extra = intruders(rng, sky, args.intruders, args.window)
        refused, late_r, slow_r = [], [], []
        if getattr(args, 'no_e1_all', False):   # own random stream: the approved flights draw exactly as before
            refused = refused_flights(sky, reqs, decisions)
            late_r, slow_r = disruptions(np.random.RandomState(6000 + seed), refused, args)
        gap = getattr(args, 'pad_gap', None)
        gap = (5.0 if getattr(args, 'demand', 'random') == 'hubs' else 0.0) if gap is None else gap
        pads_moved = pad_spacing(flights + refused, gap) if gap > 0 else 0
        delays = [f['delay'] for f in flights]
        zone, cut = None, 0
        if args.zone_at is not None:
            active = None if args.zone_for is None else [[args.zone_at, args.zone_at + args.zone_for]]
            zone, cut = place_zone(sky, flights, sky.bounds, args.zone_place,
                                   np.random.RandomState(7000 + seed), active)
        sched = None                                  # D5: one schedule per seed, flown in every mode and pilot
        if args.failures is not None:
            drawn = draw_failures(np.random.RandomState(8000 + seed),
                                  [(f['id'], f['e1'][0] + late[i], f['arrival']['e1'] + late[i])
                                   for i, f in enumerate(flights)], args.failures, tuple(args.failure_types))
            sched = [{'flight': d['drone'], 't': d['t'], 'type': d['type']} for d in drawn]
        row = {'seed': seed, 'requested': len(reqs), 'approved': len(flights), 'refused_flown': len(refused),
               'delay_mean': round(float(np.mean(delays)), 2) if delays else None,
               'delay_p95': round(float(np.percentile(delays, 95)), 2) if delays else None,
               'pads_moved': pads_moved,
               **({'planner_fixes': {'fixes': sorted(fixes),
                                     'retried': sum(f['retries'] > 0 for f in flights),
                                     'other_pad': sum(tuple(f['start']) != tuple(orig[f['id']].start)
                                                      or tuple(f['goal']) != tuple(orig[f['id']].goal)
                                                      for f in flights)}}
                  if fixes else {}),
               **({'demand': {k: demand[k] for k in ('requested', 'kept', 'pads_placed', 'depot_pads')}}
                  if demand is not None else {}),
               'late': sum(x > 0 for x in late),
               'slow': sum(x < 1 for x in slow), 'intruders': len(extra), 'zone_cuts': cut,
               **({'failures': sched} if sched is not None else {})}
        for mode in args.modes:
            for pilot in args.pilots:
                t0 = time.time()
                if mode == 'no_e1' and refused:   # --no-e1-all: without the Planner, every request flies
                    r = fly(cfg, args, layout, sky, flights + refused, extra, late + late_r, slow + slow_r, mode,
                            pilot, seed, zone, failures=sched)
                else:
                    rec = None
                    if args.trace:
                        from utm.flight_log import FlightLog
                        rec = FlightLog(progress_s=30.0)
                    r = fly(cfg, args, layout, sky, flights, extra, late, slow, mode, pilot, seed, zone, failures=sched,
                            fed=fed, rec=rec)
                    if rec is not None:
                        rec.save(args.trace)
                row[f'{mode}/{pilot}'] = r
                acts = [y for y in r['replans'] if y['status'] != 'logged']     # D5 handlers' log entries are not re-plans
                print(f"seed {seed} {mode:5s} {pilot:7s}: arrived {r['arrived']}/{r['flights']}, crashed {r['crashed']} "
                      f"(pad {r.get('crashed_pad', 0)}, building {r.get('crashed_building', 0)}, air {r.get('crashed_air', 0)}; "
                      f"+{r['crashed_all'] - r['crashed']} intruders), held on the pad {r.get('takeoff_held', 0)}, pairs < 1.4 m {r['pairs_below_1.4']} "
                      f"({r['pairs_below_1.4_with_intruder']} with an intruder), closest {r['min_separation_m']} m"
                      + (f", E3 alerts {r['e3']['alerts']}" if 'e3' in r else '')
                      + (f", hidden wires: struck {r['crashed_wire']}, within 1 m {r['wire_within_1m']}, stuck {r['stuck']} "
                         f"(take-off pad under a wire {r['stuck_takeoff_wire']}, landing pad under a wire "
                         f"{r['stuck_landing_wire']}, never left {r['stuck_never_left']}, other {r['stuck_other']})"
                         if 'crashed_wire' in r else '')
                      + (f", shield acted {r['shield']['takeovers']} times ({r['shield']['seconds']} s)"
                         if 'shield' in r else '')
                      + (f", wire guard acted {r['wire_guard']['takeovers']} times ({r['wire_guard']['seconds']} s)"
                         if 'wire_guard' in r else '')
                      + (f", UTM learned {r['wire_replan']['wires']} wires: new pads {r['wire_replan']['repad']}, "
                         f"slid out {r['wire_replan']['slide']}, re-planned take-off {r['wire_replan']['takeoff']} / "
                         f"landing {r['wire_replan']['landing']}, slid in {r['wire_replan']['slide_in']}, back to pad "
                         f"{r['wire_replan']['back_to_pad']} (retries {r['wire_replan']['retries']}, "
                         f"failed {r['wire_replan']['failed']})" if 'wire_replan' in r else '')
                      + (f", over the roofs {r['roof_band']['flights']} (arrived {r['roof_band']['arrived']})"
                         if 'roof_band' in r else '')
                      + (f", zone entries {r['zone_entries']}" if zone is not None else '')
                      + (f", re-plans {sum(x['status'] == 'approved' for x in acts)}/{len(acts)}"
                         if mode in ('e4', 'fed') else '')
                      + (f", failures fired {sum(x['status'] == 'fired' for x in r['failures'])}/{len(r['failures'])}, "
                         f"forced down {r['forced_down']}, false alerts {len(r['false_alerts'])}" if sched is not None else '')
                      + f"  ({time.time() - t0:.0f} s)",
                      flush=True)
        rows.append(row)

    print('\nTOTAL (flights, intruders excluded from arrived/crashed)')
    for mode in args.modes:
        for pilot in args.pilots:
            R = [r[f'{mode}/{pilot}'] for r in rows]
            fl = sum(x['flights'] for x in R)
            line = (f"{mode:5s} {pilot:7s}: arrived {100 * sum(x['arrived'] for x in R) / fl:5.1f}%, "
                    f"crashed {100 * sum(x['crashed'] for x in R) / fl:4.1f}% "
                    f"(pad {100 * sum(x.get('crashed_pad', 0) for x in R) / fl:.1f}, "
                    f"building {100 * sum(x.get('crashed_building', 0) for x in R) / fl:.1f}, "
                    f"air {100 * sum(x.get('crashed_air', 0) for x in R) / fl:.1f}), "
                    f"pairs < 1.4 m {sum(x['pairs_below_1.4'] for x in R)} "
                    f"({sum(x['pairs_below_1.4_with_intruder'] for x in R)} with an intruder)")
            if args.hidden_wires:
                line += (f", hidden wires: struck {100 * sum(x['crashed_wire'] for x in R) / fl:.1f}%, "
                         f"within 1 m {100 * sum(x['wire_within_1m'] for x in R) / fl:.1f}%, "
                         f"stuck {100 * sum(x['stuck'] for x in R) / fl:.1f}% (at a pad under a wire "
                         f"{100 * sum(x['stuck_takeoff_wire'] + x['stuck_landing_wire'] for x in R) / fl:.1f}%)")
            if args.zone_at is not None:
                line += f", zone entries {sum(x['zone_entries'] for x in R)} ({sum(x['zone_seconds'] for x in R):.0f} s)"
            if mode in ('e4', 'fed'):
                rp = [y for x in R for y in x['replans'] if y['status'] != 'logged']
                line += (f", re-plans {sum(y['status'] == 'approved' for y in rp)} ok / {len(rp)}, "
                         f"returned to base {sum(x['returned'] for x in R)}, cancelled {sum(x['cancelled'] for x in R)}")
            if mode in ('e1', 'e4', 'fed'):
                w = [v for x in R for v in x['close_pair_warning_s']]
                seen = [v for v in w if v is not None]
                n_al = sum(x['e3']['alerts'] for x in R)
                line += (f"; E3 alerts {n_al} ({sum(x['alerts_followed_by_close_pass'] for x in R)} followed by a "
                         f"close pass within {args.horizon:g} s), close pairs alerted before "
                         f"{len(seen)}/{len(w)}" + (f" (median {np.median(seen):.1f} s ahead)" if seen else ''))
                wh = [v for x in R for v in x['close_pair_high_warning_s'] if v is not None]
                line += (f"; high-risk alerts {sum(x['high_alerts'] for x in R)} "
                         f"({sum(x['high_alerts_followed'] for x in R)} followed by a close pass), close pairs with a "
                         f"high-risk alert before {len(wh)}/{len(w)}" + (f" (median {np.median(wh):.1f} s)" if wh else ''))
                for tag in ('clean', 'disrupted'):     # booking conformance: true positions vs the booking
                    F = [f for x in R for f in x.get('conformance', {}).get('flights', {}).values() if f['tag'] == tag]
                    if F:
                        fl_ = np.array([f['final_late_s'] for f in F])
                        mx = np.array([f['max_xy_m'] for f in F])
                        line += (f"; {tag} flights {len(F)}: late at the end p50 {np.median(fl_):.1f} s, "
                                 f"p95 {np.percentile(fl_, 95):.1f} s; farthest from the booked path p50 "
                                 f"{np.median(mx):.2f} m, p95 {np.percentile(mx, 95):.2f} m, "
                                 f"ever outside {np.mean([f['outside_share'] > 0 for f in F]):.0%}")
            if args.failures is not None:
                F = [y for x in R for y in x['failures']]
                line += (f", failures fired {sum(y['status'] == 'fired' for y in F)}/{len(F)}, "
                         f"forced down {sum(x['forced_down'] for x in R)}, "
                         f"false alerts {sum(len(x['false_alerts']) for x in R)}")
            print(line)
    path = args.out or os.path.join('eval_results', 'e1_layered',
                                    f"{args.map}_{args.level}_f{args.flights}_w{args.window:g}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'args': {k: v for k, v in vars(args).items()
                              if args.failures is not None or k not in ('failures', 'failure_types')}, 'trials': rows}, f, indent=1, default=str)
    print(f"wrote {path}")


if __name__ == '__main__':
    main()
