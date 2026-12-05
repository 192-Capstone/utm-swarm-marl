"""
Tests for utm/federation.py: several providers with a shared H3 directory instead of one central UTM.
The federation must decide exactly what the central planner decides, while each provider stores
only its own bookings; cross-provider cases (priority, intrusion, zones, intruders) must reach the
flight's owner.
"""
import copy
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from utm.airspace_zones import Zone                                    # noqa: E402
from utm.federation import FederatedUTM, FedContingency, _local       # noqa: E402
from utm.strategic_planner import FlightPlan, StrategicPlanner         # noqa: E402

OPEN = ([], ((-40.0, 40.0), (-40.0, 40.0)))


def same(a, b):
    return (a.status, a.t_dep, a.layer, a.waypoints) == (b.status, b.t_dep, b.layer, b.waypoints)


@pytest.fixture(scope='module')
def city():
    from preview_route import load_map
    from preview_strategic import random_requests
    layout, bounds = load_map(types.SimpleNamespace(map='city', level='medium', seed=20))
    sky = StrategicPlanner(layout, bounds)
    reqs = random_requests(np.random.RandomState(20), sky, 14, window=10.0)
    return layout, bounds, reqs, [sky.submit(fp) for fp in reqs]


@pytest.mark.parametrize('n', [1, 2, 3])
def test_federation_decides_exactly_like_the_central_planner(city, n):
    layout, bounds, reqs, central = city
    fed = FederatedUTM(layout, bounds, n_providers=n)
    fed_d = [fed.submit(fp) for fp in reqs]
    assert all(same(a, b) for a, b in zip(central, fed_d))
    assert sum(d.status == 'approved' for d in central) >= 8          # a busy enough sky to have conflicts


def test_each_provider_stores_only_its_own_flights(city):
    layout, bounds, reqs, _ = city
    fed = FederatedUTM(layout, bounds, n_providers=3)
    for fp in reqs:
        fed.submit(fp)
    for name, p in fed.planners.items():
        owners = {o for rows in dict.values(p.ledger) for _, _, o in rows}
        assert owners and all(fed.dir.owner[o] == name for o in owners)
        assert set(dict.keys(p.plans)) == {f for f, o in fed.dir.owner.items() if o == name}


def test_directory_lists_exactly_the_coarse_cells_with_bookings(city):
    layout, bounds, reqs, _ = city
    fed = FederatedUTM(layout, bounds, n_providers=3, res=13)
    for fp in reqs:
        fed.submit(fp)
    fed.dir.sync()
    want = {}
    for name, p in fed.planners.items():
        for key, rows in dict.items(p.ledger):
            if any(not _local(o) for _, _, o in rows):
                slot = want.setdefault(fed.dir.parent(key), {})
                slot[name] = slot.get(name, 0) + 1
    assert fed.dir.index == want
    victim = next(f for f, o in fed.dir.owner.items() if fed.planners[o].current.get(f))
    fed.planners[fed.dir.owner[victim]].release(victim, -np.inf)       # freed air leaves the directory too
    fed.dir.sync()
    assert sum(c for slot in fed.dir.index.values() for c in slot.values()) < sum(
        c for slot in want.values() for c in slot.values())


def test_peers_never_see_each_others_zone_copies():
    fed = FederatedUTM(*OPEN, n_providers=2).attach()
    zone = Zone('z1', 'test zone', polygon=[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)])
    fed.add_zone(zone, 0.0, {})
    key = next(iter(fed.planners['P0'].zone_keys['zone:z1']))
    for p in fed.planners.values():
        rows = p.ledger.get(key, ())
        assert [o for _, _, o in rows] == ['zone:z1']                   # its own copy only, not the peer's too
    fp = FlightPlan('f0', (-20.0, 0.0), (20.0, 0.0))
    d = fed.submit(fp)
    assert d.status == 'approved' and d.around_zones


def test_priority_reaches_across_providers_and_the_owner_refiles():
    cen = StrategicPlanner(*OPEN)
    fed = FederatedUTM(*OPEN, n_providers=2)
    a = FlightPlan('a', (-20.0, 0.0), (20.0, 0.0), t_earliest=10.0)
    em = FlightPlan('em', (-20.0, 1.0), (20.0, 1.0), t_earliest=10.0, priority=1)
    for sky in (cen, fed):
        sky.submit(a)
    ca, fa = cen.submit(em, now=0.0), fed.submit(em, now=0.0)
    assert fed.dir.owner['a'] == 'P0' and fed.dir.owner['em'] == 'P1'
    assert same(ca, fa) and fa.t_dep == 10.0                             # the emergency took a's slot
    assert fa.displaced == [] == ca.displaced                            # a was on the ground: filed again
    again = fed.decision('a')
    assert same(again, cen.current['a']) and again.t_dep > 10.0
    assert again in fed.planners['P0'].decisions                         # by its owner, not by P1


def crossing():
    """Two providers' flights crossing at the origin, a drone of P0 sitting in P1's booking."""
    fed = FederatedUTM(*OPEN, n_providers=2)
    fed.submit(FlightPlan('a', (-20.0, 0.0), (20.0, 0.0)))
    fed.submit(FlightPlan('b', (0.0, -20.0), (0.0, 20.0), layer=0, t_earliest=0.0))
    fed.attach()
    db = fed.decision('b')
    key, ivs = next((k, v) for k, v in db.reservation.items() if k not in fed.decision('a').reservation
                    and k[1] == db.layer and v[0][0] > 3.0)
    x, y = fed.planners['P0'].sky.center(key[0])
    return fed, (x, y, fed.planners['P0'].layer_z(key[1])), ivs[0][0] + 0.1


def test_intrusion_into_another_providers_booking_is_seen_and_its_owner_replans():
    fed, pos, t = crossing()
    acts = []
    for k in range(4):                                   # the monitor's 1 s debounce, then the Responder
        acts += fed.step(t + k * 0.5, {'a': pos})
    ev = [e for e in fed.events if e['state'] == 'intrusion']
    assert ev and ev[0]['flight'] == 'a' and ev[0]['other'] == 'b'      # found through the directory
    moved = [x for x in acts if x['flight'] == 'b']
    assert moved and moved[0]['why'] == 'intrusion by a'
    assert moved[0] in fed.managers['P1'].actions and moved[0] not in fed.managers['P0'].actions


def test_an_unknown_drone_is_one_event_and_every_provider_protects_against_it():
    fed, pos, t = crossing()
    for k in range(4):
        fed.step(t + k * 0.5, {'x9': pos})
    assert sum(e['state'] == 'unknown' for e in fed.events) == 1
    for p in fed.planners.values():
        assert any(o == 'intruder:x9' for rows in dict.values(p.ledger) for _, _, o in rows)
    assert fed.summary()['by_state']['unknown'] == 1


def test_a_copy_is_independent_and_unsupported_parts_refuse():
    fed, pos, t = crossing()
    twin = copy.deepcopy(fed)
    twin.planners['P1'].release('b', -np.inf)
    assert fed.planners['P1'].ledger and not any(o == 'b' for rows in dict.values(twin.planners['P1'].ledger)
                                                   for _, _, o in rows)
    assert fed.dir.entries() != twin.dir.entries()
    with pytest.raises(NotImplementedError):
        fed.planners['P0'].shadow()
    with pytest.raises(ValueError):
        FedContingency('P0', fed.dir, fed.planners['P0'], fed.monitors['P0'], failures=True)


def test_exchange_is_counted_per_transaction(city):
    layout, bounds, reqs, _ = city
    fed = FederatedUTM(layout, bounds, n_providers=3)
    for fp in reqs:
        fed.submit(fp)
    st = fed.stats()['phases']['plan']
    assert st['transactions'] == len(reqs)
    assert 0 < st['peer_requests'] <= st['fetches'] and st['rows'] > 0
    one = FederatedUTM(layout, bounds, n_providers=1)
    for fp in reqs:
        one.submit(fp)
    assert one.stats()['phases']['plan']['peer_requests'] == 0         # alone, nothing to ask


def test_eval_layered_offers_fed_but_not_with_failures(monkeypatch, capsys):
    import eval_layered as ev
    monkeypatch.setattr(sys, 'argv', ['eval_layered.py', '--config', 'x.yaml', '--checkpoint', 'x.pth',
                                      '--modes', 'e4', 'fed', '--failures', '0.1'])
    with pytest.raises(SystemExit):
        ev.main()
    assert '--failures is not federated' in capsys.readouterr().err
