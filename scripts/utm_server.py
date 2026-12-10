"""
utm_server.py
-------------
E5 phase 3: the live UTM. One process runs a scenario's city in PyBullet with the learned policy,
in real time, with E1 (Planner), E3 (Monitor) and E4 (Responder), and takes the client nodes'
bookings as they come, over a small HTTP API. The browser pages in dashboard/ are its consoles.

    python scripts/utm_server.py scenarios/ecity_rooftops.yaml          # then http://localhost:8770/
    python scripts/utm_server.py scenarios/ecity_rooftops.yaml --slots 16 --speed 2 --port 8770
    python scripts/utm_server.py scenarios/ecity_rooftops.yaml --lan     # other PCs on the network can open it

From the scenario it takes the map, the places (hubs, drop points, hospital) and the utm / sim
settings; its requests, emergencies, intruders and zones are not replayed: the consoles file them.

Access (utm/access.py, docs/access.md): every call below except /api/scene needs a login (POST /api/login {role,
passcode} sets a session cookie; GET /api/me, POST /api/logout). Three kinds of login: the admin is the airspace authority
(sees all, closes airspace, adds birds); with --providers each provider (P0, P1, ...) sees and books for the operators it
serves and sees its own Planner, Monitor and Responder log (dashboard/provider.html); an operator sees and books only its
own flights (dashboard/operator.html). dashboard/data/ is admin-only. The admin may look as another role (GET
/api/state?as=P0, /api/flightlog?as=op0). --access FILE picks the passcode file (deployment/access.yaml), --no-auth turns
the login off (everyone is the admin).

Providers (--providers, utm/federation_live.py): each provider is its own UTM for its operators: its Planner books their
flights, its Monitor watches them, its Responder re-plans them; they see each other's bookings only through the shared H3
directory. Every event says which provider logged it and which part (source: planner, monitor, responder; authority,
flight, system), with the numbers behind it (detail: decision time, the providers asked, rows exchanged); the flight log
stores all of it.

API (JSON):
    GET  /api/scene                     map, places, layers, operators: what the consoles draw
    GET  /api/state?since=N              time, every flight (status, position, route) and the
                                         events from N on
    POST /api/request   {operator, to[, from, pad]}      a booking: the reply is E1's decision
    POST /api/emergency {operator, from, to[, layer]}    an emergency flight (E4 gives it priority)
    POST /api/bird      {flight | place | at:[x,y[,z]][, speed 1-3, count 1-4, path cross|circle]}   admin only: birds join the simulation
                                         (aimed to cross a flight's route ahead of it, or to be at a place); the state then
                                         also lists the birds, and each flight whether its bird guard is active
    POST /api/zone      {polygon[, for_s]}               admin only: a no-fly zone from now on (local metres; E4
                                                         re-plans the flights it clashes with)

    POST /api/fleet     {operator, size}                 admin, or the operator's provider: how many drones an operator has
                                                         (--fleet: at the start); a booking beyond that is refused, drones
                                                         that are out finish
    POST /api/padqueue  {on}                             admin only: drones bound for one pad line up (with the landing
                                                         fix that keeps the line moving), or not; the state has 'pad_queue'

Drones: the simulator has a fixed number of drones (--slots). They wait parked; an approved booking
gets a free one, which waits on its pad until its booked departure (SwarmEnv.refly) and is free
again once it has landed (or was cancelled or crashed). A booking with no drone free is refused.
The UTM sees the true positions (no telemetry model) and E3 / E4 run once per second, as in fly().
"""

import argparse
import contextlib
import json
import os
import socket
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_suite as es                                            # noqa: E402
import run_scenario as rs                                          # noqa: E402
from envs import birds as birds_mod                                # noqa: E402
from envs.swarm_env import SwarmEnv                                 # noqa: E402
from modules.bird_guard import BirdGuardPolicy, guard_enabled       # noqa: E402
from modules.goal_hold import GoalHoldPolicy, goal_hold_enabled     # noqa: E402
from record_rollout import disable_all_collision_physics           # noqa: E402
from render_scenario import describe, reason, short                # noqa: E402
from utm import access as access_mod                              # noqa: E402  (who may see what)
from utm import flight_db, replan_worker, speeds                   # noqa: E402  (the flight log, zone re-plans, E1's profile)
from utm import scenario as scn                                    # noqa: E402
from utm.airspace_zones import Zone                                # noqa: E402
from utm.conformance import ConformanceMonitor                     # noqa: E402
from utm.federation_live import LiveFederation                     # noqa: E402  (--providers)
from utm.contingency import ContingencyManager                     # noqa: E402
from utm.strategic_planner import FlightPlan                       # noqa: E402

FLIGHT_OPTIONS = ('land_latch_m', 'land_vz_max', 'land_wait_clear_m', 'cruise_z_bias', 'land_step_m',
                  'land_vz_high', 'land_slow_m', 'los_below_cruise', 'pad_queue_m')     # as eval_layered.fly()
STATUS = ('waiting', 'flying', 'landed', 'crashed', 'cancelled')
# which part of the system an event comes from (the provider console's three logs, the flight log's source column)
SOURCE = {'booked': 'planner', 'rejected': 'planner', 'alert': 'monitor', 'replan': 'responder', 'log': 'responder',
          'zone_on': 'authority', 'bird_added': 'authority', 'pad_queue': 'authority', 'fleet': 'authority',
          'arrived': 'flight', 'crashed': 'flight', 'bird_avoided': 'flight'}
LEAD_S = 2.0                                     # s: a booking may leave this soon at the earliest

# Birds in the live system (docs/birds_report.md, the final configuration of the bird work): the onboard detector (360 deg,
# 12 m, Kalman q=2, birds not in the neighbour slots) and the bird guard, with a pool of bird slots that /api/bird fills.
BIRD_POOL = 12                                   # birds flying at once
BIRDS_PER_CALL = 4
BIRD_SPEED_M_S = (1.0, 3.0)
BIRD_PLACE_T_S = 5.0                             # a bird sent to a place or point is there in this many seconds
AVOID_QUIET_S = 2.0                              # a drone's guard quiet this long: that avoidance is over
BIRD_TRAIL = 10                                  # snapshots (~1 s) of trail
PAD_QUEUE_M, HOLD_STALL_M = 6.0, 2.0             # the pad queue's switch (/api/padqueue), where the scene has no values of its own
AIM_AHEAD_S = (2.0, 16.0)                        # a bird aimed at a flight crosses its route where the drone is this many s from now
LIVE_BIRDS = {'enabled': True, 'count': BIRD_POOL, 'radius': 0.12,
              'detector': {'enabled': True, 'mode': 'realistic', 'range_m': 12.0, 'fov_deg': 360.0, 'tracker': 'kalman',
                           'kalman_q': 2.0, 'share': False, 'birds_in_slots': False},
              'guard': {'enabled': True, 'layer_spacing_m': 2.0, 'turn_s': 1.2}}


def fmt(t):
    return f'{int(t // 60)}:{int(t % 60):02d}'


class LiveUTM:
    def __init__(self, sc, slots=16, speed=1.0, seed=20, db=None, birds=False, fleet=None, planner_process=False,
                 providers=None):
        self.sc, self.speed, self.n = sc, float(speed), int(slots)
        self.layout, self.bounds, self.sky = rs.planner_for(sc)
        # providers (--providers): each provider is its own UTM for its operators, with its own Planner, Monitor and
        # Responder, and sees the others only through the shared H3 directory (utm/federation_live.py); their stores are
        # then the truth and self.sky keeps only the map and the settings. None: one central UTM (self.sky)
        self.fed = LiveFederation(self.layout, self.sky, providers) if providers else None
        self.fed_view = None                       # what /api/state shows of the providers (made under the lock)
        # zone re-plans are decided in a planner process of their own (utm/replan_worker.py), so the simulation's
        # Python never waits for them; None: in a thread here (slower clock meanwhile; tests). With providers each
        # provider decides its own flights' re-plans itself (on a copy of its store, under the lock)
        self.planner = replan_worker.PlannerProcess(self.layout, self.bounds, self.sky.s, layers=range(
            self.sky.s.n_layers)) if planner_process and not self.fed else None
        self.db_path = db                          # the flight log (utm/flight_db.py): written as things happen; None: off
        split = {'map': self.fed.map_text, 'of': {o: self.fed.provider_of(o) for o in self.operators()}} if self.fed else None
        self.rec = flight_db.LiveRecorder(db, sc, self.speed, speeds.from_settings(self.sky.s),
                                          providers=split) if db else None
        cfg, args = rs.sim_setup(sc)
        sch = {'enabled': True}
        for k in FLIGHT_OPTIONS:
            if getattr(args, k, None) is not None:
                sch[k] = getattr(args, k)
        cfg['environment'].update(n_agents=self.n, crash_mode='remove', schedule=sch,
                                  route_follow={'enabled': True}, max_steps=10 ** 9)
        self.pool = None                           # the birds (envs/birds.py BirdPool); None: birds are off
        if birds:
            cfg['environment']['birds'] = json.loads(json.dumps(LIVE_BIRDS))
        self.dt = cfg['environment'].get('control_timestep', 0.032)
        self.env = SwarmEnv(cfg, device=torch.device('cpu'))
        disable_all_collision_physics(self.env, self.n)
        policy = es.MappoPolicy(cfg, args.checkpoint, torch.device('cpu'), True)
        policy.restore_normalizer(self.env)
        self.policy = self.hold = GoalHoldPolicy(policy, cfg) if goal_hold_enabled(cfg) else policy
        self.guard = None
        if birds:
            if guard_enabled(cfg):                 # after goal-hold, as eval_layered.fly() does
                self.policy = self.guard = BirdGuardPolicy(self.policy, cfg)
                self.guard.skip_idle = True        # no bird tracked, no guard active: no per-drone work
            zs = [float(self.sky.layer_z(k)) for k in range(self.sky.s.n_layers)]
            self.z_band = (max(0.3, min(zs) - 0.5), max(zs) + 0.5)
            self.pool = birds_mod.BirdPool(BIRD_POOL, self.dt, LIVE_BIRDS['radius'], [list(b) for b in self.sky.bounds])
            self.bird_rng = np.random.default_rng([int(seed), 0xB12D])
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.places = sc['places']
        self.hubs = {p['operator']: name for name, p in self.places.items() if p.get('kind') == 'hub'}
        self.fleet = {o: self.n if fleet is None else max(0, min(int(fleet), self.n)) for o in self.hubs}   # drones per operator
        z0 = self.sky.s.start_z
        park = self._pad(next(iter(self.hubs.values()))) if self.hubs else (0.0, 0.0)
        zl = self.sky.layer_z((self.sky.s.layers_open or (0,))[0])
        key = [f'drone_{i}' for i in range(self.n)]
        here = [park[0], park[1], z0]
        self.obs = self.env.start_episode({k: here for k in key}, {k: here for k in key}, obstacles=self.layout,
                                          routes={k: [tuple(here), (park[0], park[1], zl), tuple(here)] for k in key},
                                          departures={k: np.inf for k in key}, birds=self.pool)
        if self.fed:                               # each provider's Monitor and Responder (the same calls, routed per flight)
            self.monitor, self.e4 = None, self.fed
        else:
            self.monitor = ConformanceMonitor(self.sky, risk='booking')
            self.e4 = ContingencyManager(self.sky, self.monitor)
        self.flights = {}                         # flight id -> what the consoles show
        self.slot = {}                            # flight id -> drone slot while it has one
        self.free = list(range(self.n))
        self.pad_used = {}                        # (hub, pad index) -> last booking time
        self.events = []
        self.bird_name = {}                       # pool slot -> 'b3' while that bird flies
        self.bird_trail = {}                      # pool slot -> its last positions
        self.n_birds = 0
        self.avoid = {}                           # drone slot -> [flight id, closest bird (m), last time its guard was active]
        self.zones = []                           # no-fly zones filed so far
        self.pending = {}                         # flight id -> where it hovers (None: on its pad) while re-planned (zone())
        self.n_mon = 0                            # E3 events already published
        self.lock = threading.Lock()
        self.k, self.t = 0, 0.0
        self.every = max(1, int(round(1.0 / self.dt)))
        self.running = True
        self.snap = {'t': 0.0, 'free': self.n, 'flights': []}   # what /api/state serves: read without the lock
        self._view()

    # ------------------------------------------------------------------ who handles a flight
    def operators(self):
        """Every operator of the scenario: the hubs' and the emergency operators."""
        hubs = {p['operator'] for p in self.sc['places'].values() if p.get('kind') == 'hub'}
        return sorted(hubs) + sorted({e.get('operator', 'Hospital') for e in self.sc['emergencies']} or {'Hospital'})

    def _mon(self, fid):
        """The Monitor that watches flight fid (its provider's; _mgr: the Responder that re-plans it; _plan: the Planner
        that books it)."""
        return self.fed.monitor_of(fid) if self.fed else self.monitor

    def _mgr(self, fid):
        return self.fed.manager_of(fid) if self.fed else self.e4

    def _plan(self, fid):
        return self.fed.planner_of(fid) if self.fed else self.sky

    def _view(self):
        if self.fed:
            self.fed_view = self.fed.view(self.operators())

    # ------------------------------------------------------------------ places
    def _pad(self, name, pick=False):
        p = self.places[name]
        if p.get('kind') != 'hub':
            return tuple(map(float, p['at'][:2]))
        pads = p['pads']
        k = min(range(len(pads)), key=lambda j: (self.pad_used.get((name, j), -1e9), j)) if pick else 0
        if pick:
            self.pad_used[name, k] = self.t
        return tuple(map(float, pads[k][:2]))

    def _layer(self, a, b):
        d = self.sc['demand']
        short_m, short_layers = d.get('short_trip_m'), d.get('short_layers')
        ls = short_layers if short_m and short_layers and np.hypot(b[0] - a[0], b[1] - a[1]) < float(short_m) \
            else d.get('layers', [0])
        return int(ls[len(self.flights) % len(ls)])

    def _event(self, kind, text, **extra):
        """An event for the consoles and the flight log: what happened (type, text), which part of the system logged it
        (source), the provider whose flight it is (with --providers), the operator it is addressed to (node), and the
        numbers behind it (detail)."""
        e = {'t': round(self.t, 2), 'type': kind, 'text': text, 'source': SOURCE.get(kind, 'system'), **extra}
        if self.fed and 'provider' not in e and e.get('flight') is not None:
            p = self.fed.owner(e['flight'])
            if p:
                e['provider'] = p
        self.events.append(e)
        if self.rec:
            self.rec.event(e)

    # ------------------------------------------------------------------ bookings
    def _start(self, fid, d, kind, operator, frm, to):
        i = self.free.pop(0)
        z0 = self.sky.s.start_z
        self.env.refly(i, (d.waypoints[0][0], d.waypoints[0][1], z0), d.waypoints, d.t_dep)
        self.slot[fid] = i
        self._mon(fid).plans[fid] = d
        self.flights[fid] = {'id': fid, 'kind': kind, 'operator': operator, 'from': frm, 'to': to,
                             'status': 'waiting', 't_dep': round(d.t_dep, 2), 'arrival': round(d.arrival, 2),
                             'layer_z': round(self.sky.layer_z(d.layer), 1), 'route': [list(map(float, w)) for w in d.waypoints],
                             'pos': [d.waypoints[0][0], d.waypoints[0][1], z0], 'replans': 0, 'slot': i}
        if self.fed:
            self.flights[fid]['provider'] = self.fed.owner(fid)
        if self.rec:
            self.rec.booked(self.flights[fid], self.t, d.layer)

    def _reply(self, fid, d, operator, frm, to, info=None):
        """The Planner's decision as the requester's reply and an event; info (the decision's time and, with providers, the
        providers asked and the rows they sent) goes into the event's detail."""
        via = f' via {self.fed.owner(fid)}' if self.fed else ''
        detail = {k: v for k, v in (info or {}).items() if k != 'provider'}
        if d.status != 'approved':
            self._event('rejected', f'{operator}{via}: {fid} {frm} → {to} refused ({d.reason})', flight=fid, node=operator,
                        reason=d.reason, frm=frm, to=to, detail=detail)
            return {'flight': fid, 'status': 'rejected', 'reason': d.reason}
        f = self.flights[fid]
        detail.update(delay_s=round(d.delay, 1), layer_m=f['layer_z'], t_dep=f['t_dep'], arrival=f['arrival'])
        self._event('booked', f"{operator}{via}: {fid} {frm} → {to} approved, take-off {fmt(d.t_dep)} at "
                    f"{f['layer_z']:.0f} m", flight=fid, node=operator, detail=detail)
        out = {'flight': fid, 'status': 'approved', 'take_off': f['t_dep'], 'arrival': f['arrival'],
               'layer_m': f['layer_z'], 'delay_s': round(d.delay, 1), 'from': frm, 'to': to}
        if self.fed:
            out['provider'] = self.fed.owner(fid)
        return out

    def _refuse(self, operator, frm, to, reason, rule):
        """A request refused before any plan (rule: 'place' unknown, no 'drone' free, the operator's 'fleet' all out): the
        reply, and a rejected event for the consoles and the flight log, by the operator's provider with --providers."""
        prov = self.fed.refused(operator) if self.fed and operator else None
        self._event('rejected', f'{operator}{f" via {prov}" if prov else ""}: {frm or "?"} → {to} refused ({reason})', node=operator,
                    reason=reason, frm=frm, to=to, detail={'rule': rule}, **({'provider': prov} if prov else {}))
        return {'status': 'rejected', 'reason': reason}

    def request(self, operator, to, frm=None, pad=None):
        with self.lock:
            frm = frm or self.hubs.get(operator)
            if frm not in self.places or to not in self.places:
                return self._refuse(operator, frm, to, 'unknown place (or no hub for this operator)', 'place')
            if not self.free:
                return self._refuse(operator, frm, to, 'no drone free', 'drone')
            out = [self.flights[x] for x in self.slot if self.flights[x]['operator'] == operator and self.flights[x]['kind'] == 'flight']
            if len(out) >= self.fleet.get(operator, self.n):
                back = f", the next is back at about {fmt(min(f['arrival'] for f in out))}" if out else ''
                return self._refuse(operator, frm, to, f'all {self.fleet[operator]} drones of {operator} are out{back}', 'fleet')
            a = self._pad(frm, pick=True) if pad is None else tuple(map(float, self.places[frm]['pads'][int(pad)][:2]))
            b = self._pad(to, pick=True)
            fid = f'f{len(self.flights)}'
            fp = FlightPlan(fid, a, b, layer=self._layer(a, b), t_earliest=self.t + LEAD_S, operator=operator)
            d, info = self._decided(lambda: self.sky.submit(fp), lambda: self.fed.submit(fp))
            if d.status == 'approved':
                self._start(fid, d, 'flight', operator, frm, to)
            reply = self._reply(fid, d, operator, frm, to, info)
            self._view()
            return reply

    def _decided(self, central, provider):
        """(result, info) of a decision: by the operator's provider (provider(), which measures itself), or by the central
        Planner (central(), timed here)."""
        if self.fed:
            return provider()
        t0 = time.perf_counter()
        out = central()
        return out, {'decide_ms': round((time.perf_counter() - t0) * 1000.0, 1)}

    def emergency(self, operator, frm, to, layer=None):
        with self.lock:
            if frm not in self.places or to not in self.places:
                return self._refuse(operator, frm, to, 'unknown place', 'place')
            if not self.free:
                return self._refuse(operator, frm, to, 'no drone free', 'drone')
            a, b = self._pad(frm), self._pad(to)
            fid = f'emergency_{sum(f["kind"] == "emergency" for f in self.flights.values())}'
            layer = int(self.sc['demand'].get('layers', [0])[0]) if layer is None else int(layer)   # high: the long-trip layer
            fp = FlightPlan(fid, a, b, layer, self.t + LEAD_S, 1, operator)
            pos = self._airborne()
            acts, info = self._decided(lambda: self.e4.emergency(fp, self.t, pos), lambda: self.fed.emergency(fp, self.t, pos))
            d = acts[0]['decision']
            if d.status == 'approved':
                self._start(fid, d, 'emergency', operator, frm, to)
            reply = self._reply(fid, d, operator, frm, to, info)
            self._apply(acts[1:])
            self._view()
            return reply

    def pad_queue(self, on):
        """The admin's switch: drones bound for one pad line up (SwarmEnv pad_queue_m), and goal-hold takes in one that
        stops short of its pad (stall_dist), so a stuck drone cannot hold up the line. Off: neither."""
        with self.lock:
            on = bool(on)
            if on != (self.env.pad_queue_m is not None):
                sim = self.sc['sim']
                self.env.pad_queue_m = float(sim.get('pad_queue_m') or PAD_QUEUE_M) if on else None
                self.env._pad_queue = {}
                if hasattr(self.hold, 'stall_dist'):
                    self.hold.stall_dist = float(sim.get('hold_stall_m') or HOLD_STALL_M) if on else 0.0
                self._event('pad_queue', f"Pad queue {'on' if on else 'off'} (admin)")
            return {'status': 'ok', 'pad_queue': on}

    def set_fleet(self, operator, size, by='admin'):
        """The admin's or the operator's provider's: how many drones an operator has, 0 to the simulator's. Fewer than are
        out: those finish their flights."""
        with self.lock:
            if operator not in self.fleet:
                return {'status': 'error', 'reason': f'unknown operator {operator!r}'}
            size = max(0, min(int(size), self.n))
            if size != self.fleet[operator]:
                was, self.fleet[operator] = self.fleet[operator], size
                prov = self.fed.provider_of(operator) if self.fed else None
                extra = {'source': 'provider', 'provider': by} if self.fed and by == prov else {}
                self._event('fleet', f'{operator} now has {size} drones (was {was})' + (f', set by {by}' if extra else ''),
                            node=operator, **extra)
            return {'status': 'ok', 'operator': operator, 'size': size}

    def zone(self, polygon, for_s=None, background=True):
        """A no-fly zone from now on. It is booked at once (new bookings go around it); the flights it clashes with
        hold (airborne: hover where they are; on their pad: no take-off) and are re-planned one by one in the
        background (_replan_zone), so the simulation and the consoles never wait for the planner. background=False:
        the same re-planning, before returning (tests)."""
        with self.lock:
            xy = [(float(p[0]), float(p[1])) for p in polygon]
            if len(xy) < 3:
                return {'status': 'error', 'reason': 'a zone needs at least 3 corners'}
            zid = f'zone_{len(self.zones)}'
            z = Zone(zid, 'Live closure', polygon=xy, active=[[self.t, self.t + float(for_s)]] if for_s else [])
            fids, wait = self.e4.book_zone(z, self.t)
            pos, held = self._airborne(), []
            for fid in fids:
                i = self.slot.get(fid)
                if i is None or fid in self.pending:          # no drone (landed meanwhile), or already being re-planned
                    continue
                if fid in pos:
                    if not self.env.hold(i, pos[fid]):          # a drone with a failure can't be steered
                        continue
                elif self.env.waiting[i]:
                    self.env.departures[i] = np.inf             # stays on its pad until it is re-planned
                else:
                    continue
                self.pending[fid] = None if fid not in pos else np.asarray(pos[fid], dtype=float)
                self._mgr(fid).last[fid] = np.inf               # E4's own alerts leave it alone meanwhile
                self.flights[fid]['holding'] = True
                held.append(fid)
            self.zones.append({'id': zid, 'polygon': [list(p) for p in xy], 't_on': round(self.t, 2),
                               'active': [[round(self.t, 2), round(self.t + float(for_s), 2)]] if for_s else []})
            n = len(held)
            by = {}
            if self.fed:                                # which provider holds which of them (each re-plans its own)
                for fid in held:
                    by.setdefault(self.fed.owner(fid), []).append(fid)
            self._event('zone_on', 'No-fly zone closed' + (f' for {int(float(for_s))} s' if for_s else ' until further notice')
                        + (f': {n} flight{"s" if n != 1 else ""} hold{"s" if n == 1 else ""} while the UTM re-plans {"it" if n == 1 else "them"}'
                           if n else ': no flight in the way'), zone=zid,
                        detail={'flights': held, 'until': round(self.t + float(for_s), 2) if for_s else None,
                                **({'by_provider': by} if by else {})})
        if held:
            job = lambda: self._replan_zone(held, wait, f'zone {zid}')     # noqa: E731
            threading.Thread(target=job, daemon=True).start() if background else job()
        return {'status': 'approved', 'zone': zid, 'replanning': n}

    def _replan_zone(self, fids, wait, why, tries=3):
        """Background re-planning after a zone (zone()): for each held flight, decide on a copy of the bookings
        without the lock (the slow part: routes around the zone, E1's options; in the planner process if there is
        one), then book the decision under the lock if it still fits (other flights may have booked meanwhile;
        then decide again, at most `tries` times, and last the old synchronous way)."""
        for fid in fids:
            for _ in range(tries):
                with self.lock:
                    if fid not in self.pending or fid not in self.slot:
                        self.pending.pop(fid, None)
                        break
                    held, t0 = self.pending[fid], self.t
                    if self.fed:                        # its own provider decides, on a copy of its store, and books it
                        if self._commit(fid, self._decide(self._plan(fid).shadow(), fid, held, t0, wait), t0, held, why):
                            break
                        continue
                    state = replan_worker.snapshot(self.sky) if self.planner else self.sky.shadow()
                d = self._decide(state, fid, held, t0, wait)
                if d is None:                               # the planner process failed: try again here
                    continue
                with self.lock:
                    if fid not in self.pending or fid not in self.slot:
                        self.pending.pop(fid, None)
                        break
                    if self._commit(fid, d, t0, held, why):
                        break
            else:
                with self.lock:
                    if fid in self.pending and fid in self.slot:
                        held = self.pending.pop(fid)
                        self.flights[fid].pop('holding', None)
                        self._mgr(fid).last.pop(fid, None)
                        a = self._mgr(fid)._replan(fid, self.t, {} if held is None else {fid: held}, why, wait)
                        if a and self.fed:
                            self.fed.tagged([a])
                        if held is not None and (a is None or a['decision'].status != 'approved'):
                            self.env.set_route(self.slot[fid], self.flights[fid]['route'])    # back on its old route
                        if a:
                            self._apply([a])

    def _decide(self, sky, fid, held, t, wait):
        """E4's re-plan of a held flight (ContingencyManager._replan) on `sky`, a shadow() of the planner (or, with
        the planner process, a snapshot() of its bookings): from where it hovers (held position), or filed again
        from its pad (held None), waiting up to `wait` s. None: the planner process failed (it is then dropped)."""
        if self.planner:
            try:
                return self.planner.decide(sky, fid, held, t, self.e4.refile_wait if wait is None else wait,
                                           self.e4.grace)
            except Exception as e:                      # noqa: BLE001
                self.planner = None
                with self.lock:
                    self._event('note', f'Planner process stopped ({e}); zone re-plans run in the server now')
                return None
        if held is not None:
            return sky.replan(fid, held, t, self.e4.grace)
        p = sky.plans[fid]
        sky.release(fid, -np.inf)
        return sky._submit(FlightPlan(p.id, p.start, p.goal, p.layer, max(p.t_earliest, t), p.priority, p.operator),
                           max_delay=self.e4.refile_wait if wait is None else wait)

    def _commit(self, fid, d, t0, held, why):
        """Book a background decision (under the lock): False if it no longer fits (decide again). An airborne
        flight leaves now from where it held (the decision is shifted by the time spent deciding); one on its pad
        takes off no earlier than now; one that found no slot on its pad is cancelled; an airborne one that found
        no route keeps its old booking and its old route."""
        t, airborne = self.t, held is not None
        sky, mon, mgr = self._plan(fid), self._mon(fid), self._mgr(fid)     # its provider's, with providers
        if d.status == 'approved':
            d = sky.shifted(d, t - t0 if airborne else max(0.0, t - d.t_dep))
            with self._tx():
                if not sky.commit(d, after=t + self.e4.grace if airborne else None, release_from=t if airborne else -np.inf):
                    return False
            mon.plans[fid] = d                          # E3 now checks against the new booking
            mon.state.pop(fid, None)
            mon._pending.pop(fid, None)
        elif not airborne:                              # no slot within its wait: called off, its booking released
            sky.release(fid, -np.inf)
            sky.current.pop(fid, None)
            why += ' -> cancelled'
        del self.pending[fid]
        self.flights[fid].pop('holding', None)
        mgr.last[fid] = t
        a = {'t': float(t), 'flight': fid, 'why': why, 'decision': d}
        mgr.actions.append(a)
        if self.fed:
            self.fed.tagged([a])
        if airborne and d.status != 'approved':
            self.env.set_route(self.slot[fid], self.flights[fid]['route'])      # back on its old route (and booking)
        self._apply([a])
        return True

    def _tx(self):
        """A respond transaction in the providers' directory (its exchange is counted), or nothing."""
        return self.fed.fed.dir.tx('respond') if self.fed else contextlib.nullcontext()

    # ------------------------------------------------------------------ birds
    def _times(self, f):
        """Flight f's route as an array, and the time (s) E1's flight profile takes to reach each waypoint from the first."""
        r = np.array(f['route'], dtype=float)
        v = self.sky.s
        vd = v.v_descent if v.v_descent is not None else v.v_climb
        seg = np.diff(r, axis=0)
        h, dz = np.linalg.norm(seg[:, :2], axis=1), seg[:, 2]
        dt = np.maximum(h / v.v_cruise, np.abs(dz) / np.where(dz >= 0, v.v_climb, vd))
        return r, np.concatenate([[0.0], np.cumsum(dt)])

    def _aim_at_flight(self, f):
        """(aim point, seconds until the drone is there, the route's heading there) for a bird aimed at flight f: where the
        drone will be AIM_AHEAD_S from now, half of what is left of its flight at the most, by E1's flight profile."""
        r, T = self._times(f)
        pos = np.array(f['pos'], dtype=float)
        best, at = np.inf, 0.0
        for j in range(len(r) - 1):                  # where the drone is on its route: the nearest point in 3D
            d = r[j + 1] - r[j]
            u = float(np.clip(np.dot(pos - r[j], d) / max(float(np.dot(d, d)), 1e-9), 0.0, 1.0))
            e = float(np.linalg.norm(r[j] + u * d - pos))
            if e < best:
                best, at = e, float(T[j] + u * (T[j + 1] - T[j]))
        left = T[-1] - at
        tau = min(float(np.clip(0.5 * left, *AIM_AHEAD_S)), 0.9 * left)
        aim = np.array([np.interp(at + tau, T, r[:, c]) for c in range(3)])
        k = min(int(np.searchsorted(T, at + tau, side='right')) - 1, len(r) - 2)
        d = r[k + 1, :2] - r[k, :2]
        wait = max(float(f['t_dep']) - self.t, 0.0) if f['status'] == 'waiting' else 0.0
        return aim, wait + tau, float(np.arctan2(d[1], d[0])) if np.hypot(*d) > 0.05 else None

    def _level(self):
        return float(self.sky.layer_z((self.sky.s.layers_open or (0,))[0]))

    def add_bird(self, flight=None, place=None, at=None, speed=2.0, count=1, who='admin', path='cross'):
        """Birds join the running simulation. flight: each is aimed to cross that flight's route ahead of it, timed to
        arrive with it; place / at ([x, y(, z)]): to be there BIRD_PLACE_T_S from now. Returns (http code, reply)."""
        if self.pool is None:
            return 404, {'status': 'error', 'reason': 'birds are off (--no-birds)'}
        if sum(x is not None for x in (flight, place, at)) != 1:
            raise ValueError('give exactly one target: flight, place or at')
        speed, count = float(speed), int(count)
        if not BIRD_SPEED_M_S[0] <= speed <= BIRD_SPEED_M_S[1]:
            raise ValueError(f'speed must be {BIRD_SPEED_M_S[0]:g}-{BIRD_SPEED_M_S[1]:g} m/s')
        if path not in ('cross', 'circle'):
            raise ValueError('path must be cross (straight) or circle')
        if not 1 <= count <= BIRDS_PER_CALL:
            raise ValueError(f'count must be 1-{BIRDS_PER_CALL}')
        cfg = {'speed': [speed, speed], 'radius': LIVE_BIRDS['radius'], 'vz_max': 0.3, 'circle_radius': [2.0, 4.0],
               'max_turn_rate': 0.35}
        with self.lock:
            if len(self.pool.free_slots()) < count:
                return 409, {'status': 'error', 'reason': f'too many birds flying (at most {BIRD_POOL} at once)'}
            face = None
            if flight is not None:
                f = self.flights.get(flight)
                if f is None or f['status'] not in ('waiting', 'flying'):
                    raise ValueError(f'{flight} is not on its pad or flying')
                aim0, t_aim, face = self._aim_at_flight(f)
                near, extra = f'near {flight}', {'flight': flight, 'node': f['operator']}
            elif place is not None:
                if place not in self.places:
                    raise ValueError(f'unknown place {place!r}')
                p = self.places[place]
                xy = p['pads'][0][:2] if p.get('kind') == 'hub' else p['at'][:2]
                aim0, t_aim, near, extra = np.array([float(xy[0]), float(xy[1]), self._level()]), BIRD_PLACE_T_S, f'near {place}', {}
            else:
                if len(at) not in (2, 3):
                    raise ValueError('at must be [x, y] or [x, y, z]')
                z = float(at[2]) if len(at) == 3 else self._level()
                aim0, t_aim, near, extra = np.array([float(at[0]), float(at[1]), z]), BIRD_PLACE_T_S, \
                    f'at ({float(at[0]):.0f}, {float(at[1]):.0f})', {}
            aim0[2] = float(np.clip(aim0[2], *self.z_band))
            for j in range(count):                # several birds: the same crossing, 0.8 s apart, from different sides
                head = None if face is None else face + float(self.bird_rng.choice([-1.0, 1.0])) * \
                    (np.pi / 2 + float(self.bird_rng.uniform(-0.6, 0.6)))
                bird = birds_mod.Bird.planned(self.bird_rng, cfg, aim0, max(0.5, t_aim + (j - (count - 1) / 2.0) * 0.8),
                                              self.dt, path, self.z_band, self.sky.bounds, fold=False,
                                              heading=head if path == 'cross' else None)
                slot = self.env.launch_bird(bird)
                self.n_birds += 1
                self.bird_name[slot], self.bird_trail[slot] = f'b{self.n_birds}', []
            kind = 'circling ' if path == 'circle' else ''
            text = (f'{kind}bird added ' if count == 1 else f'{count} {kind}birds added ') + f'{near} ({who})'
            self._event('bird_added', text, **extra)
        return 200, {'status': 'ok', 'added': count, 'text': text}

    def _birds_step(self):
        """Per step: forget the birds that left, and follow each guarded drone's closest bird (for the flight log)."""
        pool = self.pool
        for slot in [s for s in self.bird_name if pool.t0[s] < 0]:
            del self.bird_name[slot], self.bird_trail[slot]
        active = self.guard.active if self.guard is not None else None   # (None until the guard has run once)
        cur = {i: fid for fid, i in self.slot.items()}
        for i in list(self.avoid):                # the flight ended or the drone was re-used: its note ends with it
            if cur.get(i) != self.avoid[i][0]:
                self._avoided(i)
        if active is None or not (active.any() or self.avoid):
            return
        act = pool.active()
        d = np.full(self.n, np.inf)
        if act.any():
            d = np.linalg.norm(self.env.adapter.get_positions()[:, None, :] - pool.positions()[None, act, :], axis=2).min(axis=1)
        for i in range(self.n):                   # one avoidance = from the guard taking over until it has been quiet for AVOID_QUIET_S
            if active[i] and i in cur:
                self.avoid.setdefault(i, [cur[i], np.inf, self.t])[2] = self.t
            if i in self.avoid:
                self.avoid[i][1] = min(self.avoid[i][1], float(d[i]))
                if self.t - self.avoid[i][2] >= AVOID_QUIET_S:
                    self._avoided(i)

    def _avoided(self, i):
        fid, closest, _ = self.avoid.pop(i)
        f = self.flights.get(fid)
        if f is None or bool(self.env.bird_crashed[i]) or not np.isfinite(closest):
            return
        self._event('bird_avoided', f'{fid} avoided a bird (closest {closest:.1f} m)', flight=fid, node=f['operator'])

    def _birds_view(self):
        """The flying birds for /api/state: id, position (m), the last positions (trail), radius."""
        out, pos = [], self.pool.positions()
        for slot, name in self.bird_name.items():
            p = [round(float(v), 2) for v in pos[slot]]
            tr = self.bird_trail[slot]
            out.append({'id': name, 'pos': p, 'trail': list(tr), 'r': float(self.pool.radii[slot])})
            tr.append(p)
            del tr[:-BIRD_TRAIL]
        return out

    # ------------------------------------------------------------------ flying
    def _airborne(self):
        pos = self.env.adapter.get_positions()
        fly = ~(self.env.waiting | self.env.landed | self.env.crashed)
        return {fid: pos[i] for fid, i in self.slot.items() if fly[i]}

    def _apply(self, acts):
        for a in acts:
            d, fid = a['decision'], a['flight']
            who = {'provider': a['provider']} if a.get('provider') else {}
            if a.get('kind') == 'log':
                self._event('log', f"{fid}: {a['why']}", flight=fid, **who)
                continue
            e = {'type': 'replan', 'flight': fid, 'why': a['why'], 'status': d.status, 'reason': d.reason,
                 'around_traffic': getattr(d, 'around_traffic', False)}
            f = self.flights.get(fid)
            text = describe(e) or f"{fid} re-planned"
            extra = {'flight': fid, 'tag': short(e), 'why': a['why'], **who,
                     'detail': {'status': d.status, **({'reason': d.reason} if d.reason else {})}}
            if f is not None:
                extra['node'] = f['operator']
            if fid in self.slot and d.status == 'approved':
                later = d.arrival - f['arrival'] if f else 0.0
                on_pad, old_dep = bool(self.env.waiting[self.slot[fid]]), f['t_dep']
                self.env.set_route(self.slot[fid], d.waypoints, departure=d.t_dep)
                f.update(t_dep=round(d.t_dep, 2), arrival=round(d.arrival, 2), replans=f['replans'] + 1,
                         layer_z=round(self.sky.layer_z(d.layer), 1), route=[list(map(float, w)) for w in d.waypoints])
                if d.reason == 'return to base':             # its goal can't be reached: E1 sent it home (the 'to' stays the goal it missed)
                    f['returning'] = True
                    text = f"{fid} can't reach {f['to']} past {reason(a['why'])}: flying back to {f['from']}"
                elif on_pad and d.t_dep - old_dep >= 1.0:    # still on its pad: re-filed later, it waits the zone (or intruder) out
                    text = f"{fid} waits for {reason(a['why'])} to clear: take-off moved from {fmt(old_dep)} to {fmt(d.t_dep)}"
                    extra['tag'] = 'waits on its pad'
                if self.rec:
                    self.rec.replanned(f)
                if later >= 1.0:
                    extra['later'] = round(later, 1)
                extra['detail'].update(later_s=round(later, 1), layer_m=f['layer_z'] if f else None)
            elif fid in self.slot and a['why'].endswith('-> cancelled') and self.env.waiting[self.slot[fid]]:
                self.env.cancel(self.slot[fid])
            self._event('replan', text, **extra)

    def _alerts(self):
        """E3's high-risk alerts become events addressed to the flight's operator (the console and
        the operator page show them as notifications); with providers, each provider's own Monitor's."""
        if self.fed:
            new = self.fed.new_alerts()
        else:
            new = [(None, e) for e in self.monitor.events[self.n_mon:]]
            self.n_mon = len(self.monitor.events)
        for prov, e in new:
            f = self.flights.get(e['flight'])
            text = describe({'type': 'alert', 'flight': e['flight'], 'state': e['state'], 'risk': e['risk'], 'other': e['other']})
            if e['state'] != 'ok' and e['risk'] == 'high' and text and f is not None and e['flight'] not in self.pending:   # a held flight is off its plan on purpose
                other = None if e['other'] is None else str(e['other'])
                self._event('alert', text, flight=e['flight'], node=f['operator'], risk='high', state=e['state'], other=other,
                            detail={'state': e['state'], **({'other': other} if other else {})},
                            **({'provider': prov} if prov else {}))

    def _sync(self):
        """Flight statuses from the simulator; free the drones that are done."""
        pos = self.env.adapter.get_positions()
        code = np.where(self.env.cancelled, 4, np.where(self.env.crashed, 3, np.where(
            self.env.landed, 2, np.where(self.env.waiting, 0, 1))))
        for fid, i in list(self.slot.items()):
            f = self.flights[fid]
            s = STATUS[int(code[i])]
            if s != f['status']:
                if s == 'landed' and f.get('returning'):
                    f['returned'] = True                      # back on its own pad, not at its destination
                    self._event('arrived', f"{fid} returned to {f['from']}: {f['to']} was not reached", flight=fid,
                                node=f['operator'], tag='back to its pad')
                elif s == 'landed':
                    self._event('arrived', f"{fid} landed at {f['to']}", flight=fid, node=f['operator'])
                elif s == 'crashed':
                    hit = self.pool is not None and bool(self.env.bird_crashed[i])
                    self._event('crashed', f'{fid} hit a bird' if hit else f'{fid} crashed', flight=fid, node=f['operator'])
                f['status'] = s
                if s == 'flying':
                    f.setdefault('t_off', round(self.t, 2))       # its real take-off (the tracking page)
                if self.rec:
                    self.rec.status(fid, s, self.t, f)
            if s == 'flying':
                f['pos'] = [round(float(v), 2) for v in pos[i]]
            if s in ('landed', 'crashed', 'cancelled'):
                if s == 'landed':
                    f['pos'] = [f['route'][-1][0], f['route'][-1][1], self.sky.s.start_z]
                del self.slot[fid]
                self.free.append(i)

    def step(self):
        with self.lock:
            acts = self.policy.act(self.obs, self.env, self.n)
            self.obs, _, _, _ = self.env.step(acts)
            self.k += 1
            self.t = self.k * self.dt
            if self.k % self.every == 0:
                self._apply(self.e4.step(self.t, self._airborne()))
                self._alerts()
                self._view()
            if self.pool is not None:
                self._birds_step()
            self._sync()
            if self.rec and self.k % self.every == 0:         # the flight log's 1 Hz position track
                self.rec.track(self.t, [(fid, f['pos']) for fid, f in self.flights.items() if f['status'] == 'flying'])
            if self.k % 3 == 0:                   # ~10 snapshots per simulated second
                # display only: 'guard' stays on until the avoidance is over (AVOID_QUIET_S after the guard last had the controls)
                guarded = {fid: bool(self.guard.active[i]) or i in self.avoid for fid, i in self.slot.items()} if self.guard is not None and self.guard.active is not None else {}
                self.snap = {'t': round(self.t, 2), 'free': len(self.free),
                             'flights': [{**f, 'guard': guarded.get(f['id'], False)} if self.pool is not None else dict(f)
                                         for f in self.flights.values()],
                             'high': [fid for fid, r in (self.fed.risk if self.fed else self.monitor.risk).items()
                                      if r == 'high' and fid in self.slot]}
                if self.pool is not None:
                    self.snap['birds'] = self._birds_view()

    def run(self):
        wall0 = time.time()
        while self.running:
            self.step()
            lag = self.t / self.speed - (time.time() - wall0)
            if lag < -0.5:                        # fell behind (a booking held the lock): carry on from here,
                wall0 = time.time() - self.t / self.speed   # don't race to catch up (it looks like a jump)
                lag = 0.0
            time.sleep(lag if lag > 0 else 0.0005)    # always yield: the web requests get the lock too

    # ------------------------------------------------------------------ what the consoles read
    def scene(self):
        b = self.layout
        return {'schema': 'utm-live/1', 'name': self.sc['name'], 'bounds': self.bounds,
                'layers': [float(self.sky.layer_z(k)) for k in range(self.sky.s.n_layers)],
                'buildings': [{'c': [round(float(o['center'][0]), 2), round(float(o['center'][1]), 2)],
                               'h': [round(float(v), 2) for v in o['half']], 'z': round(float(o['height']), 2),
                               'yaw': round(float(o.get('yaw', 0.0)), 3)} for o in b],
                'places': [{'name': n, 'kind': p.get('kind', ''), 'operator': p.get('operator', ''),
                            'pads': p['pads'] if p.get('kind') == 'hub' else [p['at']]} for n, p in self.places.items()],
                'operators': self.operators(),
                'birds': {'on': self.pool is not None, 'pool': BIRD_POOL, 'per_call': BIRDS_PER_CALL,
                          'speed': list(BIRD_SPEED_M_S)},
                'providers': None if self.fed is None else {'map': self.fed.map_text, 'names': self.fed.names, 'of': {
                    o: self.fed.provider_of(o) for o in self.operators()}},
                'slots': self.n, 'speeds': speeds.from_settings(self.sky.s),     # speeds: E1's flight profile (the ETA)
                'speed': (self.rec.pace() if self.rec else None) or self.speed,   # sim s per wall s, as it really runs
                'clock': self.rec.clock() if self.rec else [],
                'run': self.rec.run_id if self.rec else None}                     # the flight log's run (None: --no-db)                    # [t, wall epoch] knots: the tracking page's clock

    def close(self):
        """Stops the simulation loop and closes the flight log (flights not finished are marked as such)."""
        self.running = False
        time.sleep(0.3)                           # let the loop finish its step
        if self.planner:
            self.planner.close()
        return self.rec.close() if self.rec else 0

    def state(self, since=0):
        """The newest snapshot (no lock: the simulation is not held up) and the events from `since` on."""
        snap, ev = self.snap, self.events[since:]          # events only grow: a slice is safe
        out = {**snap, 'events': ev, 'n_events': since + len(ev), 'zones': list(self.zones), 'pad_queue': self.env.pad_queue_m is not None,
               'fleet': dict(self.fleet)}
        if self.fed_view is not None:
            out['providers'] = self.fed_view
        return out


class V6Server(ThreadingHTTPServer):
    """The ::1 side of localhost: browsers try it first, and with nothing there each request waits ~2 s."""
    address_family = socket.AF_INET6


def handler(live, root, access):
    """The HTTP side. `access` (utm/access.py) decides who may read and do what: every /api call except /api/scene,
    /api/login and /api/me needs a session; operators see only their own flights; the dashboard's data/ folder
    (every operator's flights) is for the admin only."""
    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=root, **k)

        def log_message(self, *a):
            pass

        def end_headers(self):
            if not any(h.lower().startswith(b'cache-control') for h in getattr(self, '_headers_buffer', [])):
                self.send_header('Cache-Control', 'no-cache')          # a page changed on disk is not shown from the browser's cache
            super().end_headers()

        def _json(self, obj, code=200, cookie=None):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if cookie:
                self.send_header('Set-Cookie', cookie)
            self.end_headers()
            self.wfile.write(body)

        # -- who is asking
        def _token(self):
            return access_mod.cookie_token(self.headers.get('Cookie'))

        def _role(self):
            return access.role_of(self._token())

        def _who(self, role):
            return {'role': role, 'admin': access.is_admin(role), 'no_auth': access.no_auth, 'kind': access.kind(role),
                    'operators': access.operators_of(role)}

        def _scope(self, role, q):
            """(role, admin, a provider's operators or None) a reply is filtered for. The admin may look as another role
            (?as=P0, ?as=op1): the provider and operator consoles, opened by the authority."""
            if access.is_admin(role) and q.get('as'):
                role = q['as'][0]
            return role, access.is_admin(role), access.operators_of(role) if access.kind(role) == 'provider' else None

        def _need(self):
            """The caller's role, or None after answering 401."""
            role = self._role()
            if role is None:
                self._json({'status': 'error', 'reason': 'login required'}, 401)
            return role

        def _deny(self, why='not allowed'):
            self._json({'status': 'error', 'reason': why}, 403)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == '/api/scene':                                  # the map and places: public
                scene = live.scene()
                return self._json({**scene, 'roles': access.role_names(scene['operators']), 'no_auth': access.no_auth})
            if u.path == '/api/me':
                role = self._role()
                return self._json(self._who(role) if role else {'status': 'error', 'reason': 'login required'}, 200 if role else 401)
            if u.path == '/api/state':
                role = self._need()
                if role is None:
                    return
                q = parse_qs(u.query)
                st = live.state(int(q.get('since', ['0'])[0]))
                return self._json(access_mod.filter_state(st, *self._scope(role, q)))
            if u.path in ('/api/flightlog', '/api/track'):         # the flight log database (not with --no-db)
                role = self._need()
                if role is None:
                    return
                if not live.db_path:
                    return self._json({'status': 'error', 'reason': 'the flight log is off (--no-db)'}, 404)
                q = parse_qs(u.query)
                role, admin, ops = self._scope(role, q)
                db = flight_db.connect(live.db_path)               # a reader of its own: WAL, the simulation's writes go on
                try:
                    active = live.rec.run_id if live.rec else None
                    if u.path == '/api/flightlog':
                        log = flight_db.flightlog_dict(db, active or '', live.snap['t'])
                        return self._json(access_mod.filter_flightlog(log, role, admin, ops))
                    tr = flight_db.track_dict(db, q.get('run', [active])[0], q['flight'][0])
                    if not access_mod.may_see_track(tr, role, admin, ops):
                        return self._deny('not your flight')
                    return self._json(tr)
                except (KeyError, ValueError) as e:
                    if not admin:                                  # an unknown flight looks like someone else's: no probing
                        return self._deny('not your flight')
                    return self._json({'status': 'error', 'reason': str(e)}, 404)
                finally:
                    db.close()
            if u.path.startswith('/api/'):
                return self._json({'status': 'error', 'reason': 'not found'}, 404)
            if not access_mod.public_static(unquote(u.path)):         # data/*.json and anything else: admin only
                role = self._role()
                if role is None:
                    return self._json({'status': 'error', 'reason': 'login required'}, 401)
                if not access.is_admin(role):
                    return self._deny('admin only')
            return super().do_GET()

        do_HEAD = do_GET

        def do_POST(self):
            u = urlparse(self.path)
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host'):     # a page of another site: no
                return self._deny('cross-site request')
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                if u.path == '/api/login':
                    if access.no_auth:
                        return self._json(self._who(access.admin))
                    token = access.login(str(body.get('role', '')), str(body.get('passcode', '')))
                    if token is None:
                        time.sleep(0.5)                                   # slows guessing a little
                        return self._json({'status': 'error', 'reason': 'wrong role or passcode'}, 401)
                    cookie = f'{access_mod.COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={int(access.ttl)}'
                    return self._json(self._who(access.role_of(token)), cookie=cookie)
                if u.path == '/api/logout':
                    access.logout(self._token())
                    return self._json({'status': 'ok'}, cookie=f'{access_mod.COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0')
                if u.path == '/api/bird':                                  # birds join the simulation: the admin only
                    role = self._need()
                    if role is None:
                        return
                    if not access.is_admin(role):
                        return self._deny('admin only')
                    code, reply = live.add_bird(body.get('flight'), body.get('place'), body.get('at'),
                                                body.get('speed', 2.0), body.get('count', 1), path=body.get('path', 'cross'))
                    return self._json(reply, code)
                if u.path == '/api/zone':                                  # a no-fly zone: the admin only
                    role = self._need()
                    if role is None:
                        return
                    if not access.is_admin(role):
                        return self._deny('admin only')
                    return self._json(live.zone(body['polygon'], body.get('for_s')))
                if u.path == '/api/fleet':                                 # an operator's number of drones: the admin or its provider
                    role = self._need()
                    if role is None:
                        return
                    if access.kind(role) == 'operator' or not access.may_act_for(role, body['operator']):
                        return self._deny("the admin or the operator's provider only")
                    return self._json(live.set_fleet(body['operator'], body['size'], by=role))
                if u.path == '/api/padqueue':                              # the pad queue's switch: the admin only
                    role = self._need()
                    if role is None:
                        return
                    if not access.is_admin(role):
                        return self._deny('admin only')
                    return self._json(live.pad_queue(body['on']))
                if u.path not in ('/api/request', '/api/emergency'):
                    return self._json({'status': 'error', 'reason': 'not found'}, 404)
                role = self._need()
                if role is None:
                    return
                admin = access.is_admin(role)
                if access.kind(role) == 'provider':                         # a provider books for the operators it serves
                    op = body.get('operator')
                    if not access.may_act_for(role, op):
                        return self._deny(f'{role} does not serve {op}')
                else:
                    op = body.get('operator') if admin else role            # an operator books only as itself
                    if not admin and body.get('operator') not in (None, role):
                        return self._deny(f'{role} cannot book for {body.get("operator")}')
                if u.path == '/api/request':
                    reply = live.request(op, body['to'], body.get('from'), body.get('pad'))
                else:
                    if not admin and op in live.hubs:                      # emergencies are filed by the emergency operator
                        return self._deny(f'{op} is a delivery operator: it cannot file emergencies')
                    reply = live.emergency(op, body['from'], body['to'], body.get('layer'))
                return self._json(reply)
            except (KeyError, ValueError, TypeError) as e:
                return self._json({'status': 'error', 'reason': str(e)}, 400)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenario')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--slots', type=int, default=16, help='drones the simulator holds (bookings at once)')
    ap.add_argument('--fleet', type=int, default=None, help='drones each operator starts with (default: as many as the simulator holds)')
    ap.add_argument('--speed', type=float, default=1.0, help='simulated seconds per wall second')
    ap.add_argument('--db', default=os.path.join(ROOT, 'eval_results', 'flight_log.db'),
                    help='the flight log database every booking, event and position is written to (utm/flight_db.py). Default: '
                         'the main one, eval_results/flight_log.db, so the recorded runs and the live flights are in one log')
    ap.add_argument('--no-db', action='store_true', help='do not write the flight log')
    ap.add_argument('--no-birds', action='store_true', help='no birds: no bird simulation, detector or guard (and no /api/bird)')
    ap.add_argument('--access', default=os.path.join(ROOT, 'deployment', 'access.yaml'),
                    help='the roles and their passcode hashes (utm/access.py, docs/access.md)')
    ap.add_argument('--no-auth', action='store_true', help='NO LOGIN: everyone is the admin (a demo switch; a warning is shown)')
    ap.add_argument('--providers', nargs='?', const='real', default=None, metavar='MAP',
                    help="several UTM providers share the sky (utm/federation_live.py): each request is decided by its "
                         "operator's provider through the H3 directory. MAP: 'real' (default: op0 and op1 run their own, "
                         "the rest share P2) or e.g. 'op0=P0,op1=P1,*=P2'. Without it: one central UTM")
    ap.add_argument('--lan', action='store_true', help='listen on the network (teammates open http://<the IP of this PC>:port/); default: this PC only')
    a = ap.parse_args()
    if a.lan:
        print('WARNING: --lan: the server is open to the network, with no HTTPS (docs/access.md). Use it on a trusted network only.', flush=True)
    if a.no_auth:
        access = access_mod.Access(no_auth=True)
    else:
        try:
            access = access_mod.Access.load(os.path.abspath(a.access))
        except (OSError, ValueError) as e:
            sys.exit(f'no access file ({e}).\nCreate one (python -m utm.access set admin), or start with --no-auth '
                     f'to run with no login at all (everyone is the admin).')
    sc = scn.load(os.path.abspath(a.scenario))
    db = None if a.no_db else os.path.abspath(a.db)
    os.chdir(ROOT)                                # the scenario's relative paths (config, checkpoint) are the repo's
    print('building the city and the planner...', flush=True)
    from envs.route_planner import warm_up
    warm_up()                                     # compile the route search before the first booking
    live = LiveUTM(sc, a.slots, a.speed, sc['seed'], db=db, birds=not a.no_birds, fleet=a.fleet, planner_process=True,
                   providers=a.providers)
    if live.fed:                                  # the providers log in as themselves (python -m utm.access set P0)
        access.set_providers(live.scene()['providers']['of'])
    threading.Thread(target=live.run, daemon=True).start()
    h = handler(live, os.path.join(ROOT, 'dashboard'), access)
    srv = ThreadingHTTPServer(('0.0.0.0' if a.lan else '127.0.0.1', a.port), h)   # local only unless --lan
    try:
        threading.Thread(target=V6Server(('::' if a.lan else '::1', a.port), h).serve_forever, daemon=True).start()
    except OSError:
        pass                                      # no IPv6: 127.0.0.1 still works
    print(f'UTM live on http://localhost:{a.port}/  (operators: {", ".join(live.scene()["operators"])})', flush=True)
    if a.no_auth:
        print('*' * 78 + '\n* WARNING: --no-auth: NO LOGIN. Everyone who can reach this server is the admin\n'
              '* and sees and books for every operator. Demo use only.\n' + '*' * 78, flush=True)
    else:
        print(f'login required: roles {", ".join(access.role_names(live.scene()["operators"]))} ({a.access})', flush=True)
    if live.fed:
        print(f'providers: {", ".join(f"{o} -> {p}" for o, p in live.scene()["providers"]["of"].items())} '
              f'(each its own Planner, Monitor and Responder; they share only the H3 directory). Consoles: index.html '
              f'(authority), provider.html, operator.html', flush=True)
    print(f'flight log: {db} (run {live.rec.run_id}; --db FILE for another)' if db else 'flight log: off (--no-db)', flush=True)
    print(f'birds: on (up to {BIRD_POOL} at once; detector 360 deg / 12 m, Kalman, bird guard; the admin adds them, POST /api/bird)'
          if live.pool is not None else 'birds: off (--no-birds)', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        live.close()


if __name__ == '__main__':
    main()
