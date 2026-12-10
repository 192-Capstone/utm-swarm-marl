"""
federation.py
-------------
Extension: several UTM service providers instead of one central UTM (the way ASTM F3548 / InterUSS,
EU U-space and India's UTM policy expect several providers to share one sky).

Each provider runs the same three layers as the central UTM, for ITS OWN flights only:
    Planner     ProviderPlanner     books its flights in its own ledger
    Monitor     ConformanceMonitor  watches its own drones (and any drone nobody owns: intruders)
    Responder   FedContingency      re-plans its own flights; asks the owner to move another's
No provider sees the others' ledgers. They share one thing, a Directory (the role of the InterUSS
DSS): for each COARSE H3 cell (parent of the planning cells, resolution `res`, default 12:
~11 m edges) and layer, which providers have something booked inside it. The directory holds no
times and no routes. When a provider checks a planning key (cell, layer), it asks the directory
about the key's parent cell and fetches the bookings at that exact key from the providers listed
there, and only from them. H3's hierarchy is what makes this work: every planning cell has
exactly one parent (h3.cell_to_parent), so a key's owner is found with one lookup.

Exact by construction: identical keys have the same parent, so the bookings a provider sees at a
key (its own + the fetched ones) are exactly what the central ledger holds there. Submitted in the
same order, the federation makes the same decisions as the central planner (tests check this on
the real maps). What changes is who stores what, and how much has to be exchanged: Directory.stats.

Things each provider keeps for itself and never shares (every provider books them on its own, so a
peer's copy would only be a duplicate): no-fly zones ('zone:'), intruder volumes ('intruder:') and
the failure volumes ('lostlink:', 'landing:'). A zone is announced to every provider (add_zone);
every provider sees an unknown drone (shared surveillance, as Remote ID is).

Across providers:
    a drone intrudes into another provider's booking -> its own Monitor sees it (the fetched
        bookings name the other flight); its Responder asks the owner to re-plan that flight first
    an emergency displaces another provider's flight -> that flight is released / re-filed /
        re-planned by its owner
    the planner's priority rule (_yields) reads the other flight's priority from its owner

    fed = FederatedUTM(layout, bounds, n_providers=3)
    d = fed.submit(flight_plan)                      # like StrategicPlanner.submit
    fed.attach(risk='booking')                       # Monitors and Responders, after planning
    actions = fed.step(t, positions)                 # like ContingencyManager.step, all providers
    fed.add_zone(zone, t, positions); fed.emergency(fp, t, positions)
    fed.events, fed.summary(), fed.stats()

Not supported here (raise): drone failures (failures=True), shadow() / background re-planning.
"""
import contextlib
import copy

import h3

from utm.conformance import STATES, ConformanceMonitor
from utm.contingency import IMMEDIATE, PERSISTENT, ContingencyManager
from utm.strategic_planner import FlightPlan, StrategicPlanner

LOCAL = ('zone:', 'intruder:', 'lostlink:', 'landing:')   # owners every provider books for itself
DEFAULT_RES = 12                                           # directory cells: ~10.8 m edges (planning: 15)
# The realistic split used in the paper: two big operators run their own provider (as large delivery
# companies do), and one shared provider serves the smaller operators and flights with no operator
# (emergencies). '*' = any operator not listed.
REAL_WORLD_MAP = 'op0=P0,op1=P1,op2=P2,op3=P2,*=P2'


def parse_provider_map(text):
    """'op0=P0,op1=P1,*=P2' -> {'op0': 'P0', 'op1': 'P1', '*': 'P2'}: which provider serves each operator."""
    out = {}
    for item in str(text).split(','):
        item = item.strip()
        if not item:
            continue
        op, sep, prov = item.partition('=')
        if not sep or not op.strip() or not prov.strip():
            raise ValueError(f"provider map entry {item!r} is not operator=provider")
        if op.strip() in out:
            raise ValueError(f"provider map names operator {op.strip()!r} twice")
        out[op.strip()] = prov.strip()
    if not out:
        raise ValueError('provider map is empty')
    return out


def _local(owner):
    return str(owner).startswith(LOCAL)


class Directory:
    """The shared discovery service. index: (parent cell, layer) -> {provider: number of its planning
    keys under it with shared bookings}; owner: flight id -> provider. Holds no times or routes."""

    def __init__(self, res=DEFAULT_RES):
        self.res = int(res)
        self.ledgers = {}                 # provider -> its PeerLedger (the provider's own store)
        self.planners = {}                # provider -> ProviderPlanner
        self.managers = {}                # provider -> FedContingency (after attach)
        self.owner = {}                   # flight id -> provider
        self.index = {}
        self._keys = {}                   # provider -> planning keys it has registered
        self._parents = {}
        self._tx = None                   # the open transaction: (phase, {(asker, peer, parent)}, {(peer, key)})
        self._depth = 0
        self.stats = {}                   # phase -> counters (see count())
        self.pairs = {}                   # (asker, peer) -> {'requests', 'rows'}: who asked whom, and how much came back

    # ------------------------------------------------------------- registry
    def parent(self, key):
        cell, layer = key
        p = self._parents.get(cell)
        if p is None:
            p = self._parents[cell] = (h3.cell_to_parent(cell, self.res)
                                       if h3.get_resolution(cell) > self.res else cell)
        return p, layer

    def sync(self):
        """Register what changed in the providers' ledgers since the last sync (a provider tells the
        directory when it books or frees a coarse cell; here it is done lazily, before each lookup)."""
        for name, led in self.ledgers.items():
            if not led.dirty:
                continue
            reg = self._keys.setdefault(name, set())
            for key in led.dirty:
                has = any(not _local(o) for _, _, o in dict.get(led, key, ()))
                if has == (key in reg):
                    continue
                par = self.parent(key)
                slot = self.index.setdefault(par, {})
                if has:
                    reg.add(key)
                    slot[name] = slot.get(name, 0) + 1
                else:
                    reg.discard(key)
                    slot[name] -= 1
                    if not slot[name]:
                        del slot[name]
                    if not slot:
                        del self.index[par]
            led.dirty = set()

    # ------------------------------------------------------------- lookups
    @contextlib.contextmanager
    def tx(self, phase):
        """One transaction (a submit, a re-plan, one monitor tick of a provider): a real provider asks
        each peer once per coarse cell in a transaction, so repeats inside it are not counted again."""
        if self._tx is not None:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        self._tx = (phase, set(), set(), set())
        try:
            yield
        finally:
            ph, reqs, rows, parents = self._tx
            st = self._phase(ph)
            st['transactions'] += 1
            st['peer_requests'] += len(reqs)
            st['peers_contacted'] += len({(a, b) for a, b, _ in reqs})
            st['parents_queried'] += len(parents)
            self._tx = None

    def _phase(self, ph):
        return self.stats.setdefault(ph, {'transactions': 0, 'lookups': 0, 'lookups_listed': 0,
                                          'peer_requests': 0, 'peers_contacted': 0, 'fetches': 0,
                                          'fetches_empty': 0, 'rows': 0, 'parents_queried': 0})

    def lookup(self, asker, key):
        """The bookings of the OTHER providers at planning key `key` (shared owners only)."""
        self.sync()
        par = self.parent(key)
        holders = self.index.get(par)
        tx = self._tx
        st = self._phase(tx[0] if tx else 'other')
        st['lookups'] += 1
        if tx is not None:
            tx[3].add((asker, par))
        if not holders or (len(holders) == 1 and asker in holders):
            return ()
        st['lookups_listed'] += 1
        out = []
        for peer in holders:
            if peer == asker:
                continue
            got = [r for r in dict.get(self.ledgers[peer], key, ()) if not _local(r[2])]
            pair = self.pairs.setdefault((asker, peer), {'requests': 0, 'rows': 0})
            if tx is not None:
                if (asker, peer, par) not in tx[1]:
                    tx[1].add((asker, peer, par))
                    pair['requests'] += 1
                if (asker, peer, key) not in tx[2]:     # rows: each key's bookings sent once per transaction
                    tx[2].add((asker, peer, key))
                    st['rows'] += len(got)
                    pair['rows'] += len(got)
            else:
                st['peer_requests'] += 1
                st['rows'] += len(got)
                pair['requests'] += 1
                pair['rows'] += len(got)
            st['fetches'] += 1
            st['fetches_empty'] += not got
            out.extend(got)
        return out

    def peer_plan(self, asker, fid, default=None):
        o = self.owner.get(fid)
        if o is None or o == asker:
            return default
        return dict.get(self.planners[o]._plans, fid, default)

    def entries(self):
        """Directory size: coarse (cell, layer) entries, and (entry, provider) pairs."""
        self.sync()
        return len(self.index), sum(len(v) for v in self.index.values())


class PeerLedger(dict):
    """A provider's own ledger ((cell, layer) -> [(t0, t1, owner)]). get() adds the other providers'
    bookings at that key (found through the directory); everything else (iteration, items(), [key])
    is this provider's own rows only, so release() and the Responder only ever change its own."""

    def __init__(self, data, directory, name):
        self.dir, self.name, self.dirty = directory, name, set()
        super().__init__(data)
        self.dirty = set(self)

    def get(self, key, default=None):
        own = dict.get(self, key)
        peers = self.dir.lookup(self.name, key)
        if not peers:
            return own if own is not None else default
        return (own or []) + peers

    def own(self, key, default=()):
        return dict.get(self, key, default)

    def _mark(self, key):
        self.dirty.add(key)

    def setdefault(self, key, default=None):
        self._mark(key)
        return super().setdefault(key, default)

    def __setitem__(self, key, value):
        self._mark(key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._mark(key)
        super().__delitem__(key)

    def pop(self, key, *default):
        self._mark(key)
        return super().pop(key, *default)

    def update(self, *a, **kw):
        for k in dict(*a, **kw):
            self._mark(k)
        super().update(*a, **kw)


class PlanView(dict):
    """A provider's own flight plans; reading a flight id it does not own asks its owner (the planner's
    priority rule and the Responder need to know another provider's flight)."""

    def __init__(self, data, directory, name):
        super().__init__(data)
        self.dir, self.name = directory, name

    def __missing__(self, fid):
        p = self.dir.peer_plan(self.name, fid)
        if p is None:
            raise KeyError(fid)
        return p

    def get(self, fid, default=None):
        v = dict.get(self, fid)
        return v if v is not None else self.dir.peer_plan(self.name, fid, default)

    def __contains__(self, fid):
        return dict.__contains__(self, fid) or self.dir.peer_plan(self.name, fid) is not None


class ProviderPlanner(StrategicPlanner):
    """One provider's Planner: StrategicPlanner on its own ledger, seeing the others through the directory."""

    def __init__(self, name, directory, layout, bounds, settings=None, airspace=None, blocked=()):
        self.name, self.dir = name, directory
        directory.planners[name] = self
        super().__init__(layout, bounds, settings, airspace, blocked)

    @property
    def ledger(self):
        return self._ledger

    @ledger.setter
    def ledger(self, data):                       # __init__ and replan()'s restore both come through here
        old = self.__dict__.get('_ledger')
        new = PeerLedger(data, self.dir, self.name)
        if old is not None:
            new.dirty |= set(old)                 # keys it had before may be gone now
        self._ledger = new
        if not self.__dict__.get('_shadow'):      # a shadow()'s restore (a failed replan) must not reach the directory
            self.dir.ledgers[self.name] = new

    @property
    def plans(self):
        return self._plans

    @plans.setter
    def plans(self, data):
        self._plans = PlanView(data, self.dir, self.name)

    def _peer(self, fid):
        o = self.dir.owner.get(fid)
        return None if o is None or o == self.name else self.dir.planners[o]

    def release(self, fid, t):
        peer = self._peer(fid)                    # another provider's flight (it gave way): its owner frees it
        if peer is not None:
            return peer.release(fid, t)
        return super().release(fid, t)

    def submit(self, fp, now=None):
        """StrategicPlanner.submit; a displaced flight of another provider that is still on the ground
        is filed again by its owner."""
        with self.dir.tx('plan'):
            self.plans[fp.id] = fp
            before = {}
            for p in self.dir.planners.values():
                before.update(p.current)
            d = self._submit(fp)
            t = fp.t_earliest if now is None else now
            for fid in list(d.displaced):
                old = before.get(fid)
                if old is not None and old.t_dep >= t:       # not flying yet: just file it again
                    owner = self._peer(fid) or self
                    p = owner.plans[fid]
                    owner._submit(FlightPlan(p.id, p.start, p.goal, p.layer, max(p.t_earliest, t),
                                             p.priority, p.operator))
                    d.displaced.remove(fid)
            return d

    def replan(self, fid, position, t, grace=2.0, snap=3.5, goal=None, layers=None):
        with self.dir.tx('respond'):
            return super().replan(fid, position, t, grace, snap, goal, layers)

    def submit_best(self, fp, starts=(), goals=()):
        """StrategicPlanner.submit_best (the Planner's pad fix): each pair of pads decided on a shadow(), the
        earliest one booked here; one transaction."""
        with self.dir.tx('plan'):
            return super().submit_best(fp, starts, goals)

    def shadow(self):
        """A copy to decide on the side (submit_best): its own copy of this provider's bookings, plans and
        zones; the other providers are still read through the directory, which never hears of the copy (it is
        not registered), so deciding there changes nothing here or anywhere else."""
        import copy
        s = copy.copy(self)
        s.__dict__['_shadow'] = True
        s.__dict__['_ledger'] = PeerLedger({k: list(v) for k, v in dict.items(self._ledger)}, self.dir, self.name)
        s.__dict__['_plans'] = PlanView(dict.copy(self._plans), self.dir, self.name)
        s.current, s.zone_keys = dict(self.current), dict(self.zone_keys)
        s.exempt = {k: set(v) for k, v in self.exempt.items()}
        s.blocked, s.decisions = set(self.blocked), []
        return s


class FedContingency(ContingencyManager):
    """One provider's Responder: ContingencyManager for its own flights; a flight of another provider
    is re-planned by that provider's Responder (asked, not done here)."""

    def __init__(self, name, directory, planner, monitor=None, **kw):
        if kw.get('failures'):
            raise ValueError('drone failures are not federated')
        self.name, self.dir = name, directory
        directory.managers[name] = self
        super().__init__(planner, monitor, **kw)

    def _replan(self, fid, t, positions, why, wait=None):
        o = self.dir.owner.get(fid)
        if o is not None and o != self.name:
            return self.dir.managers[o]._replan(fid, t, positions, why, wait)
        return super()._replan(fid, t, positions, why, wait)

    def step(self, t, positions, paths=None, reports=None):
        """ContingencyManager.step on this provider's own drones and on drones nobody owns (intruders);
        `positions` is everyone's (a re-plan needs to know who is airborne)."""
        mine = {f: p for f, p in positions.items() if self.dir.owner.get(f, self.name) == self.name}
        if self.mon is not None:
            with self.dir.tx('monitor'):
                self.mon.check(t, mine, paths)
        out = []
        with self.dir.tx('respond'):
            out += self._retry_held(t)
            for fid, pos in mine.items():
                if fid not in self.p.plans:
                    out += self._intruder(fid, pos, t, positions)
                    continue
                state = self.mon.state.get(fid, 'ok') if self.mon is not None else 'ok'
                risk = self.mon.risk.get(fid, '') if self.mon is not None else ''
                if state in IMMEDIATE:
                    out += self._intrusion(fid, t, positions)
                elif state in PERSISTENT and risk == 'high' and t - self._since(fid, state) >= self.persist:
                    a = self._replan(fid, t, positions, state)
                    if a:
                        out.append(a)
        return out

    def add_zone(self, zone, t, positions):
        with self.dir.tx('respond'):
            return super().add_zone(zone, t, positions)

    def emergency(self, fp, t, positions):
        if fp.priority <= 0:
            raise ValueError('an emergency request needs priority > 0')
        with self.dir.tx('respond'):
            d = self.p.submit(fp, now=t)
            out = [{'t': float(t), 'flight': fp.id, 'why': 'emergency', 'decision': d}]
            self.actions.append(out[0])
            for fid in d.displaced:
                self.dir.managers[self.dir.owner.get(fid, self.name)].last.pop(fid, None)
                a = self._replan(fid, t, positions, f'displaced by {fp.id}')
                if a:
                    out.append(a)
            return out


class _MonitorPlans:
    """FederatedUTM.plans: the approved plans the Monitors check against, routed to the owner."""

    def __init__(self, fed):
        self.fed = fed

    def _mon(self, fid):
        return self.fed.monitors[self.fed.dir.owner[fid]]

    def __setitem__(self, fid, d):
        self._mon(fid).plans[fid] = d

    def __getitem__(self, fid):
        return self._mon(fid).plans[fid]

    def __contains__(self, fid):
        o = self.fed.dir.owner.get(fid)
        return o is not None and fid in self.fed.monitors[o].plans

    def get(self, fid, default=None):
        return self[fid] if fid in self else default


class FederatedUTM:
    """n providers sharing one directory; the central UTM's interfaces (planner submit; the Monitor's
    plans / events / summary; the Responder's step / add_zone / emergency) over all of them."""

    def __init__(self, layout, bounds, n_providers=3, res=DEFAULT_RES, assign='round_robin', settings=None):
        self.op_map = None
        if isinstance(assign, dict):              # explicit: which provider serves each operator ('*': the rest)
            if not assign:
                raise ValueError('the provider map is empty')
            self.op_map = dict(assign)
            names = sorted(set(self.op_map.values()))
            assign = 'map'
        else:
            if n_providers < 1:
                raise ValueError('n_providers must be >= 1')
            if assign not in ('round_robin', 'operator'):
                raise ValueError("assign must be 'round_robin', 'operator' or a dict operator -> provider")
            names = [f'P{k}' for k in range(n_providers)]
        self.dir = Directory(res)
        self.names = names
        self.assign = assign
        first = None
        for name in self.names:
            p = ProviderPlanner(name, self.dir, layout, bounds, settings,
                                airspace=None if first is None else first.sky)
            if first is None:
                first = p
            else:                                 # same map: share the route and grid caches (as shadow() does)
                p.s = first.s
                p._grids, p._routes, p._centres, p._polys = first._grids, first._routes, first._centres, first._polys
        self.planners = self.dir.planners
        self.monitors = {}
        self.failures = False
        self._next = 0
        self._ops = {}

    @property
    def s(self):
        return self.planners[self.names[0]].s

    def provider_for(self, fp):
        """Which provider serves this flight: in turn (round_robin), one provider per operator (operator), or
        the provider the map names for its operator (map; '*' for operators it does not list)."""
        if fp.id in self.dir.owner:
            return self.dir.owner[fp.id]
        if self.assign == 'map':
            op = getattr(fp, 'operator', '') or ''
            name = self.op_map.get(op, self.op_map.get('*'))
            if name is None:
                raise ValueError(f"no provider for operator {op!r} of {fp.id} (add it, or '*', to the map)")
            return name
        if self.assign == 'operator':
            if fp.operator not in self._ops:
                self._ops[fp.operator] = self.names[len(self._ops) % len(self.names)]
            return self._ops[fp.operator]
        name = self.names[self._next % len(self.names)]
        self._next += 1
        return name

    def _register(self, fp):
        name = self.provider_for(fp)
        self.dir.owner[fp.id] = name
        return name

    # ------------------------------------------------------------- planning
    def submit(self, fp, now=None):
        return self.planners[self._register(fp)].submit(fp, now)

    def submit_best(self, fp, starts=(), goals=()):
        """The Planner's pad fix (StrategicPlanner.submit_best) by the flight's own provider."""
        return self.planners[self._register(fp)].submit_best(fp, starts, goals)

    def planner_of(self, fid):
        """The provider's Planner that owns flight fid (it re-books and re-plans it)."""
        return self.planners[self.dir.owner[fid]]

    # the map's geometry is the same for every provider: asked of the first
    def route(self, *a, **kw):
        return self.planners[self.names[0]].route(*a, **kw)

    def profile(self, *a, **kw):
        return self.planners[self.names[0]].profile(*a, **kw)

    def layer_z(self, layer):
        return self.planners[self.names[0]].layer_z(layer)

    @property
    def wires(self):
        return list(self.planners[self.names[0]].wires)

    @wires.setter
    def wires(self, ws):                          # a learned wire is told to every provider (like a zone)
        for p in self.planners.values():
            p.wires = list(ws)

    def add_wires(self, ws):
        for p in self.planners.values():
            p.add_wires(list(ws))

    def decision(self, fid):
        """The flight's current decision (its latest one), from its owner."""
        p = self.planners[self.dir.owner[fid]]
        return next((d for d in reversed(p.decisions) if d.id == fid), None)

    # ------------------------------------------------------------- flying
    def attach(self, **monitor_kw):
        """A Monitor and a Responder per provider (as the eval does for the central UTM, after planning)."""
        mkw = {k: v for k, v in monitor_kw.items() if k in ('debounce', 'risk_horizon', 'risk', 'vertical_sep',
                                                             'blind_margin')}
        ckw = {k: v for k, v in monitor_kw.items() if k in ('persist', 'grace', 'cooldown', 'intruder_horizon',
                                                             'refile_wait', 'max_wait', 'depots', 'requeue',
                                                             'give_up')}
        for name, p in self.planners.items():
            self.monitors[name] = ConformanceMonitor(p, **mkw)
            FedContingency(name, self.dir, p, self.monitors[name], **ckw)
        return self

    @property
    def managers(self):
        return self.dir.managers

    def step(self, t, positions, paths=None, reports=None):
        out = []
        for name in self.names:
            out += self.managers[name].step(t, positions, paths)
        return out

    def check(self, t, positions, paths=None, reports=None):
        """Monitors only (mode e1: watch, don't react)."""
        out = []
        for name in self.names:
            mine = {f: p for f, p in positions.items() if self.dir.owner.get(f, name) == name}
            with self.dir.tx('monitor'):
                out += self.monitors[name].check(t, mine, paths)
        return out

    def add_zone(self, zone, t, positions):
        out = []
        for name in self.names:                   # every provider is told; each moves its own flights
            out += self.managers[name].add_zone(zone, t, positions)
        return out

    def emergency(self, fp, t, positions):
        return self.managers[self._register(fp)].emergency(fp, t, positions)

    # ------------------------------------------------------------- the Monitors, as one
    @property
    def plans(self):
        return _MonitorPlans(self)

    @property
    def blind(self):
        return set().union(*[m.blind for m in self.monitors.values()])

    @blind.setter
    def blind(self, ids):
        for m in self.monitors.values():
            m.blind = set(ids)

    @property
    def events(self):
        """All providers' events by time; an intruder seen by every provider is one event."""
        seen, out = set(), []
        for e in sorted((e for m in self.monitors.values() for e in m.events), key=lambda e: e['t']):
            k = (e['t'], str(e['flight']), e['state'], e['risk'])
            if e['state'] == 'unknown' and k in seen:
                continue
            seen.add(k)
            out.append(e)
        return out

    @property
    def state(self):
        out = {}
        for name in self.names:
            m = self.monitors[name]
            out.update({f: s for f, s in m.state.items() if self.dir.owner.get(f, name) == name})
        return out

    @property
    def risk(self):
        out = {}
        for name in self.names:
            m = self.monitors[name]
            out.update({f: r for f, r in m.risk.items() if self.dir.owner.get(f, name) == name})
        return out

    def summary(self):
        alerts = [e for e in self.events if e['state'] != 'ok']
        return {'alerts': len(alerts),
                'high_risk': sum(e['risk'] == 'high' for e in alerts),
                'by_state': {s: sum(e['state'] == s for e in alerts) for s in STATES if s != 'ok'},
                'flights_alerted': len({e['flight'] for e in alerts})}

    # ------------------------------------------------------------- what was exchanged
    def stats(self):
        """Directory size, flights and bookings per provider, and the exchange counters per phase."""
        n_dir, n_pairs = self.dir.entries()
        per = {}
        for name, p in self.planners.items():
            shared = sum(1 for rows in dict.values(p.ledger) for _, _, o in rows if not _local(o))
            per[name] = {'flights': sum(1 for o in self.dir.owner.values() if o == name),
                         'keys': len(self.dir._keys.get(name, ())), 'rows': shared}
        return {'providers': len(self.names), 'res': self.dir.res, 'directory_entries': n_dir,
                'directory_pairs': n_pairs, 'per_provider': per, 'phases': copy.deepcopy(self.dir.stats)}
