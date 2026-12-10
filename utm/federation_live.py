"""
federation_live.py
------------------
The live UTM as several providers (scripts/utm_server.py --providers), the way a multi-provider ("federated", in the
FAA UTM / ASTM F3548 sense) UTM runs: each provider is its own UTM for the operators it serves, with its own Planner,
Monitor and Responder (utm/federation.py: ProviderPlanner, ConformanceMonitor, FedContingency), and the providers find
each other's bookings only through the shared H3 directory.

    flights      a request goes to its operator's provider (the real-world split by default: op0 and op1 run their own,
                 the smaller operators and the hospital share the third), which books it in its own store
    monitoring   each provider's Monitor checks only its own flights
    responding   each provider's Responder re-plans only its own flights; a flight of another provider that must move
                 (an emergency displaced it) is re-planned by its owner
    zones        the authority's no-fly zone goes to every provider; each moves its own flights
    exchange     every look into another provider's store is counted per pair (Directory.pairs), every decision timed

The providers' stores are the truth: LiveUTM.sky keeps only the map's geometry and the settings. The decisions equal the
central Planner's for the same requests (utm/federation.py, tests/test_federation.py), so one provider is exactly the
central UTM.

    fed = LiveFederation(layout, sky, 'real')
    d, info = fed.submit(FlightPlan(...))       # decided by the operator's provider; info: time, peers asked, rows
    acts = fed.step(t, positions)               # every provider's Monitor and Responder; actions tagged by provider
    fed.view(operators)                         # what the consoles show
"""
import time

from utm.federation import REAL_WORLD_MAP, FederatedUTM, _local, parse_provider_map


class LiveFederation:
    def __init__(self, layout, sky, provider_map='real', risk='booking'):
        self.sky = sky                            # geometry and settings only; the bookings are the providers'
        text = REAL_WORLD_MAP if provider_map in (None, '', 'real') else provider_map
        self.map_text = text
        self.op_map = parse_provider_map(text)
        self.fed = FederatedUTM(layout, sky.bounds, assign=self.op_map, settings=sky.s)
        local = {k: [r for r in rows if _local(r[2])] for k, rows in sky.ledger.items()}   # zones booked before
        for p in self.fed.planners.values():      # what every provider knows of the map: the same zones, blocks, wires
            p.zone_keys = {z: set(ks) for z, ks in sky.zone_keys.items()}
            p.exempt = {f: set(v) for f, v in sky.exempt.items()}
            p.blocked = set(sky.blocked)
            p.wires = list(sky.wires)
            for k, rows in local.items():
                if rows:
                    p.ledger[k] = list(rows)
        self.fed.attach(risk=risk)
        self.stats = {n: {'approved': 0, 'rejected': 0, 'decisions': 0, 'decide_ms': 0.0, 'decide_ms_max': 0.0,
                          'alerts': 0, 'actions': 0} for n in self.fed.names}
        self._seen = {n: 0 for n in self.fed.names}    # Monitor events already handed out (new_alerts)

    # ------------------------------------------------------------- who is who
    @property
    def names(self):
        return list(self.fed.names)

    def provider_of(self, operator):
        """The provider that serves `operator` ('*' in the map: the rest, e.g. the hospital)."""
        return self.op_map.get(operator, self.op_map.get('*'))

    def refused(self, operator):
        """A request the operator's provider refused before planning it (its fleet all out, no drone free): counted with
        the provider's refusals. Returns the provider's name."""
        name = self.provider_of(operator)
        if name in self.stats:
            self.stats[name]['rejected'] += 1
        return name

    def operators_of(self, name, operators):
        """The operators (of `operators`) that provider `name` serves."""
        return [o for o in operators if self.provider_of(o) == name]

    def owner(self, fid):
        return self.fed.dir.owner.get(fid)

    def planner_of(self, fid):
        return self.fed.planners[self.fed.dir.owner[fid]]

    def monitor_of(self, fid):
        return self.fed.monitors[self.fed.dir.owner[fid]]

    def manager_of(self, fid):
        return self.fed.managers[self.fed.dir.owner[fid]]

    @property
    def grace(self):                              # the Responders' settings: the same for every provider
        return self.fed.managers[self.fed.names[0]].grace

    @property
    def refile_wait(self):
        return self.fed.managers[self.fed.names[0]].refile_wait

    @property
    def risk(self):
        return self.fed.risk

    # ------------------------------------------------------------- deciding, measured
    def _measured(self, name, call):
        """call() (a decision by provider `name`); (its result, info): how long it took, whom it asked, what came back."""
        before = {k: dict(v) for k, v in self.fed.dir.pairs.items() if k[0] == name}
        t0 = time.perf_counter()
        out = call()
        ms = (time.perf_counter() - t0) * 1000.0
        peers = {}
        for (a, b), v in self.fed.dir.pairs.items():
            if a != name:
                continue
            was = before.get((a, b), {'requests': 0, 'rows': 0})
            got = {'requests': v['requests'] - was['requests'], 'rows': v['rows'] - was['rows']}
            if got['requests'] or got['rows']:
                peers[b] = got
        st = self.stats[name]
        st['decisions'] += 1
        st['decide_ms'] += ms
        st['decide_ms_max'] = max(st['decide_ms_max'], ms)
        return out, {'provider': name, 'decide_ms': round(ms, 1), 'peers': peers,
                     'requests': sum(v['requests'] for v in peers.values()), 'rows': sum(v['rows'] for v in peers.values())}

    def submit(self, fp):
        """A request, decided and booked by its operator's provider: (Decision, info)."""
        name = self.fed._register(fp)
        d, info = self._measured(name, lambda: self.fed.planners[name].submit(fp))
        self.stats[name]['approved' if d.status == 'approved' else 'rejected'] += 1
        return d, info

    def emergency(self, fp, t, positions):
        """An emergency, filed with its operator's provider; the flights it displaces are re-planned by their owners.
        (actions as ContingencyManager.emergency, each tagged with the provider that acted; info)"""
        name = self.fed._register(fp)
        acts, info = self._measured(name, lambda: self.fed.managers[name].emergency(fp, t, positions))
        d = acts[0]['decision']
        self.stats[name]['approved' if d.status == 'approved' else 'rejected'] += 1
        acts[0]['provider'] = name
        self.tagged(acts[1:])
        return acts, info

    def book_zone(self, zone, t):
        """The authority's zone, booked by every provider: (the flights it clashes with, each found by its own provider;
        how long a grounded one may wait it out)."""
        fids, wait = [], None
        for name in self.fed.names:
            with self.fed.dir.tx('respond'):
                f, w = self.fed.managers[name].book_zone(zone, t)
            fids += f
            wait = w if wait is None else wait
        return sorted(set(fids)), wait

    def step(self, t, positions):
        """Every provider's Monitor and Responder, once, on its own flights (positions: everyone's, as a re-plan must
        know who is airborne). The actions, tagged with the provider that acted."""
        out = []
        for name in self.fed.names:
            acts = self.fed.managers[name].step(t, positions)
            for a in acts:
                a.setdefault('provider', name)
            self.stats[name]['actions'] += len(acts)
            out += acts
        return out

    def tagged(self, acts, counted=True):
        """Actions of a Responder made outside step() (an emergency's re-plans, the server's background re-plans):
        tagged with the flight's provider and counted. Returns acts."""
        for a in acts:
            a.setdefault('provider', self.owner(a['flight']))
            if counted and a['provider'] in self.stats:
                self.stats[a['provider']]['actions'] += 1
        return acts

    def new_alerts(self):
        """[(provider, Monitor event)] since the last call: each provider's own Monitor's events."""
        out = []
        for name in self.fed.names:
            ev = self.fed.monitors[name].events
            for e in ev[self._seen[name]:]:
                out.append((name, e))
                if e.get('state') != 'ok' and e.get('risk') == 'high':
                    self.stats[name]['alerts'] += 1
            self._seen[name] = len(ev)
        return out

    # ------------------------------------------------------------- what the consoles show
    def view(self, operators=()):
        """Per provider: whom it serves, its decisions and their time, what it exchanged with the other providers, its
        Monitor's alerts and its Responder's actions, its map cells listed in the directory; and the exchange in all."""
        d = self.fed.dir
        st = self.fed.stats()
        plan = st['phases'].get('plan', {})
        out = []
        for name in self.fed.names:
            s = self.stats[name]
            sent = [v for (a, _), v in d.pairs.items() if a == name]
            got = [v for (_, b), v in d.pairs.items() if b == name]
            out.append({'name': name, 'operators': sorted(o for o, p in self.op_map.items() if p == name and o != '*'),
                        'others': self.op_map.get('*') == name,
                        'serves': self.operators_of(name, operators),
                        'approved': s['approved'], 'rejected': s['rejected'],
                        'active': len(self.fed.planners[name].current),
                        'decide_ms_mean': round(s['decide_ms'] / s['decisions'], 1) if s['decisions'] else None,
                        'decide_ms_max': round(s['decide_ms_max'], 1),
                        'asked': sum(v['requests'] for v in sent), 'rows_in': sum(v['rows'] for v in sent),
                        'was_asked': sum(v['requests'] for v in got), 'rows_out': sum(v['rows'] for v in got),
                        'alerts': s['alerts'], 'actions': s['actions'], 'cells': st['per_provider'][name]['keys']})
        return {'map': self.map_text, 'providers': out,
                'pairs': [{'from': a, 'to': b, **v} for (a, b), v in sorted(d.pairs.items())],
                'bookings': sum(p['approved'] for p in out), 'lookups': plan.get('lookups', 0),
                'peer_requests': plan.get('peer_requests', 0), 'rows_fetched': plan.get('rows', 0),
                'directory_entries': st['directory_entries']}
