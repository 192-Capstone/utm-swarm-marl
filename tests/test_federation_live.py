"""
Tests for utm/federation_live.py: the live UTM as several providers, each with its own Planner, Monitor and Responder.
Every request is decided by its operator's provider and must equal what the central Planner decides; an emergency and a
no-fly zone must move the same flights as the central Responder, each moved by its own provider; each provider holds only
its own flights, and the consoles' view counts what each one decided and exchanged.
"""
import dataclasses
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from utm.airspace_zones import Zone                                   # noqa: E402
from utm.conformance import ConformanceMonitor                        # noqa: E402
from utm.contingency import ZONE_PREFIX, ContingencyManager           # noqa: E402
from utm.federation_live import LiveFederation                        # noqa: E402
from utm.strategic_planner import FlightPlan, StrategicPlanner        # noqa: E402

OPS = ('op0', 'op1', 'op2', 'Hospital')


def same(a, b):
    return (a.status, a.t_dep, a.layer, a.waypoints) == (b.status, b.t_dep, b.layer, b.waypoints)


@pytest.fixture(scope='module')
def city():
    from preview_route import load_map
    from preview_strategic import random_requests
    layout, bounds = load_map(types.SimpleNamespace(map='city', level='medium', seed=20))
    reqs = random_requests(np.random.RandomState(20), StrategicPlanner(layout, bounds), 14, window=10.0)
    reqs = [dataclasses.replace(fp, operator=OPS[k % len(OPS)]) for k, fp in enumerate(reqs)]
    return layout, bounds, reqs


def both(layout, bounds, reqs):
    """The central UTM (Planner, Monitor, Responder) and the providers, with the same requests booked."""
    central = StrategicPlanner(layout, bounds)
    e4 = ContingencyManager(central, ConformanceMonitor(central, risk='booking'))
    live = LiveFederation(layout, StrategicPlanner(layout, bounds), 'real')
    for fp in reqs:
        a, (b, _) = central.submit(fp), live.submit(fp)
        assert same(a, b)
    return central, e4, live


def test_each_request_is_decided_by_its_providers_like_the_central_planner(city):
    layout, bounds, reqs = city
    central, _, live = both(layout, bounds, [])
    names = set(live.names)
    for fp in reqs:
        a, (b, info) = central.submit(fp), live.submit(fp)
        assert same(a, b)
        assert live.owner(fp.id) == live.provider_of(fp.operator) == info['provider']
        assert info['decide_ms'] >= 0 and set(info['peers']) <= names - {info['provider']}
        assert info['requests'] == sum(v['requests'] for v in info['peers'].values())
    assert sum(d.status == 'approved' for d in central.decisions) >= 8
    assert live.sky.ledger == {}                        # the server's own planner books nothing: the providers do


def test_each_provider_holds_only_its_own_flights_and_the_view_counts_them(city):
    layout, bounds, reqs = city
    _, _, live = both(layout, bounds, reqs)
    for name, p in live.fed.planners.items():
        owners = {o for rows in dict.values(p.ledger) for _, _, o in rows}
        assert all(live.owner(o) == name for o in owners)
    v = live.view(OPS)
    by = {p['name']: p for p in v['providers']}
    assert set(by) == {'P0', 'P1', 'P2'} and by['P0']['operators'] == ['op0'] and by['P2']['others']
    assert by['P2']['serves'] == ['op2', 'Hospital'] and by['P0']['serves'] == ['op0']
    assert sum(p['approved'] + p['rejected'] for p in v['providers']) == len(reqs) == v['bookings']
    assert v['lookups'] > 0 and all(p['decide_ms_mean'] is not None for p in v['providers'])
    assert sum(p['asked'] for p in v['providers']) == sum(p['was_asked'] for p in v['providers']) > 0
    assert sum(p['rows_in'] for p in v['providers']) == sum(p['rows_out'] for p in v['providers'])
    assert {(x['from'], x['to']) for x in v['pairs']} <= {(a, b) for a in by for b in by if a != b}


def test_an_emergency_moves_the_same_flights_each_by_its_own_provider(city):
    layout, bounds, reqs = city
    central, e4, live = both(layout, bounds, reqs)
    flying = [fp for fp in reqs if central.current.get(fp.id) is not None]
    t = min(central.current[fp.id].t_dep for fp in flying) + 4.0
    pos = {fp.id: np.array([*central.current[fp.id].waypoints[0][:2], 3.0]) for fp in flying
           if central.current[fp.id].t_dep <= t}
    a, b = flying[0], flying[-1]
    em = FlightPlan('em0', a.start, b.goal, a.layer, t, 1, 'Hospital')
    want = e4.emergency(em, t, pos)
    got, info = live.emergency(em, t, pos)
    assert same(want[0]['decision'], got[0]['decision']) and got[0]['provider'] == info['provider'] == 'P2'
    assert [x['flight'] for x in want[1:]] == [x['flight'] for x in got[1:]]
    for w, g in zip(want[1:], got[1:]):
        assert same(w['decision'], g['decision']) and g['provider'] == live.owner(g['flight'])


def test_a_zone_holds_the_same_flights_each_found_by_its_own_provider(city):
    layout, bounds, reqs = city
    central, e4, live = both(layout, bounds, reqs)
    d = next(central.current[fp.id] for fp in reqs if central.current.get(fp.id) is not None)
    x, y = d.waypoints[len(d.waypoints) // 2][:2]
    z = Zone('z0', 'test', polygon=[(x - 3, y - 3), (x + 3, y - 3), (x + 3, y + 3), (x - 3, y + 3)])
    fids, wait = e4.book_zone(z, 0.0)
    got, wait2 = live.book_zone(z, 0.0)
    assert sorted(fids) == got and d.id in got and wait == wait2
    assert all(ZONE_PREFIX + z.id in p.zone_keys for p in live.fed.planners.values())       # every provider was told


def test_alerts_come_from_each_providers_own_monitor(city):
    layout, bounds, reqs = city
    _, _, live = both(layout, bounds, reqs[:4])
    e = {'t': 1.0, 'flight': reqs[1].id, 'state': 'off_route', 'risk': 'high', 'other': None}
    owner = live.owner(reqs[1].id)
    live.fed.monitors[owner].events.append(e)
    assert live.new_alerts() == [(owner, e)] and live.new_alerts() == []      # each event once
    assert live.view(OPS)['providers'][live.names.index(owner)]['alerts'] == 1


def test_a_shadow_replan_on_the_owner_books_only_when_committed(city):
    layout, bounds, reqs = city
    _, _, live = both(layout, bounds, reqs)
    fid = next(fp.id for fp in reqs if live.planner_of(fp.id).current.get(fp.id) is not None)
    p = live.planner_of(fid)
    before, entries = {k: list(v) for k, v in dict.items(p.ledger)}, live.fed.dir.entries()
    d0 = p.current[fid]
    s = p.shadow()
    d = s.replan(fid, (*d0.waypoints[1][:2], d0.waypoints[1][2]), d0.t_dep + 3.0)
    assert {k: list(v) for k, v in dict.items(p.ledger)} == before and live.fed.dir.entries() == entries
    assert live.fed.dir.ledgers[p.name] is p.ledger
    if d.status == 'approved':
        assert p.commit(d, release_from=d0.t_dep + 3.0) and p.current[fid] is d
