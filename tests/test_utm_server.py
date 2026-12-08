"""E5 phase 3: the live UTM (scripts/utm_server.py) on a small scene, without the HTTP layer."""

import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from utm import scenario  # noqa: E402

SCENE = {'name': 'live-test', 'map': {'map': 'osm-crop'},
         'places': {'Depot': {'kind': 'hub', 'operator': 'op0', 'pads': [[-10.0, -13.0], [-7.0, -13.0]]},
                    'Shop': {'kind': 'drop', 'at': [8.0, -13.0]}, 'Clinic': {'kind': 'hospital', 'at': [-13.0, 15.0]}},
         'requests': [{'t': 0, 'operator': 'op0', 'to': 'Shop'}],
         'sim': {'checkpoint': '../utm-swarm-marl/checkpoints/stage2_r1_crowd_rl_r7v3ft_s0_lab/checkpoint_final.pth'}}


@pytest.fixture(scope='module')
def live():
    import run_scenario
    sc = scenario.load(SCENE)
    try:
        run_scenario.checkpoint_path(sc['sim']['checkpoint'])
    except FileNotFoundError:
        pytest.skip('the shipped checkpoint is not on this machine')
    import utm_server
    return utm_server.LiveUTM(sc, slots=2)


def test_a_booking_flies_lands_and_frees_its_drone(live):
    r = live.request('op0', 'Shop')
    assert r['status'] == 'approved' and r['from'] == 'Depot' and len(live.free) == 1
    f = live.flights[r['flight']]
    assert f['route'][0][:2] in ([-10.0, -13.0], [-7.0, -13.0]) and f['route'][-1][:2] == [8.0, -13.0]
    off = None
    for _ in range(int(120 / live.dt)):
        live.step()
        if off is None and f['status'] == 'flying':
            off = round(live.t, 2)
        if f['status'] == 'landed':
            break
    assert f['status'] == 'landed' and len(live.free) == 2
    assert off is not None and f['t_off'] == off                      # its real take-off, kept to the end
    assert [e['type'] for e in live.events] == ['booked', 'arrived']
    st = live.state()
    assert st['n_events'] == 2 and live.state(since=1)['events'][0]['type'] == 'arrived'


def test_bookings_are_refused_with_a_reason(live):
    assert live.request('op0', 'Nowhere')['status'] == 'rejected'
    assert live.request('op9', 'Shop')['status'] == 'rejected'          # no hub for op9
    live.free.clear()
    try:
        assert live.request('op0', 'Shop') == {'status': 'rejected', 'reason': 'no drone free'}
    finally:
        live.free.extend(range(live.n))


def test_the_scene_lists_places_and_client_nodes(live):
    s = live.scene()
    assert {p['name'] for p in s['places']} == {'Depot', 'Shop', 'Clinic'}
    assert s['operators'][0] == 'op0' and s['slots'] == 2 and s['buildings']


def test_an_operator_flies_no_more_drones_than_it_has(live):
    n = len(live.events)
    assert live.set_fleet('op0', 1) == {'status': 'ok', 'operator': 'op0', 'size': 1} and live.state()['fleet'] == {'op0': 1}
    a = live.request('op0', 'Shop')
    b = live.request('op0', 'Shop')
    assert a['status'] == 'approved' and b['status'] == 'rejected' and 'all 1 drones of op0 are out, the next is back' in b['reason']
    live.set_fleet('op0', 99)                                       # no more than the simulator holds
    assert live.fleet['op0'] == 2 and live.request('op0', 'Shop')['status'] == 'approved'
    assert live.set_fleet('nobody', 1)['status'] == 'error'
    assert [e['text'] for e in live.events[n:] if e['type'] == 'fleet'] == ['op0 now has 1 drones (was 2)', 'op0 now has 2 drones (was 1)']


def test_the_pad_queue_switch(live):
    assert live.state()['pad_queue'] is False and live.env.pad_queue_m is None and live.hold.stall_dist == 0.0
    n = len(live.events)
    assert live.pad_queue(True) == {'status': 'ok', 'pad_queue': True}
    assert live.state()['pad_queue'] and live.env.pad_queue_m == 6.0 and live.hold.stall_dist == 2.0
    live.pad_queue(True)                                            # already on: nothing happens
    live.pad_queue(False)
    assert not live.state()['pad_queue'] and live.env.pad_queue_m is None and live.hold.stall_dist == 0.0
    assert [e['text'] for e in live.events[n:]] == ['Pad queue on (admin)', 'Pad queue off (admin)']


def test_a_zone_is_listed_and_logged(live):
    assert live.zone([[0, 0], [1, 0]])['status'] == 'error'         # two corners are no zone
    r = live.zone([[30, 30], [34, 30], [34, 34]], for_s=20)
    assert r['status'] == 'approved' and live.state()['zones'][-1]['id'] == r['zone']
    assert live.events[-1]['type'] == 'zone_on' and 'for 20 s' in live.events[-1]['text']


def _flying(live, to='Shop'):
    for _ in range(int(300 / live.dt)):                            # the earlier tests' flights finish first
        if len(live.free) == live.n:
            break
        live.step()
    r = live.request('op0', to)
    assert r['status'] == 'approved'
    f = live.flights[r['flight']]
    for _ in range(int(60 / live.dt)):
        live.step()
        if f['status'] == 'flying' and f['pos'][2] > 2.0:
            return f
    raise AssertionError('it never took off')


def _shop_zone(h=3.0):
    return [[8.0 - h, -13.0 - h], [8.0 + h, -13.0 - h], [8.0 + h, -13.0 + h], [8.0 - h, -13.0 + h]]


def test_a_zone_over_its_goal_sends_a_flying_drone_home_and_says_so(live):
    f = _flying(live)
    r = live.zone(_shop_zone(), for_s=60, background=False)
    assert r['replanning'] == 1 and not live.pending and 'holding' not in f
    texts = [e['text'] for e in live.events if e.get('flight') == f['id']]
    assert texts[-1] == f"{f['id']} can't reach Shop past the no-fly zone: flying back to Depot" and f['returning']
    for _ in range(int(90 / live.dt)):
        live.step()
        if f['status'] != 'flying':
            break
    assert f['status'] == 'landed' and f['returned'] and f['pos'][:2] == f['route'][-1][:2]
    assert live.events[-1]['text'] == f"{f['id']} returned to Depot: Shop was not reached"


def test_a_zone_is_replanned_in_the_background_while_the_simulation_runs(live):
    """zone() returns at once: the drone hovers where it is (no landing there), the clock goes on, and the new plan
    is booked by the background thread."""
    import time
    f = _flying(live)
    i = f['slot']
    t0 = live.t
    r = live.zone(_shop_zone(), for_s=60)
    assert r['replanning'] == 1 and f.get('holding') and i in live.env._hold
    deadline = time.time() + 120
    while live.pending and time.time() < deadline:                  # the simulation keeps stepping meanwhile
        live.step()
    assert not live.pending and live.t > t0 and 'holding' not in f and i not in live.env._hold
    assert f['returning'] and f['status'] == 'flying'


def test_a_zone_is_replanned_in_the_planner_process(live):
    """The live server's way: the decision comes from utm/replan_worker.py's own process, and is booked here."""
    import time
    from utm import replan_worker
    live.planner = replan_worker.PlannerProcess(live.layout, live.bounds, live.sky.s, layers=range(live.sky.s.n_layers))
    try:
        f = _flying(live)
        n = len(live.e4.actions)
        r = live.zone(_shop_zone(), for_s=60)
        assert r['replanning'] == 1 and f.get('holding')
        deadline = time.time() + 120
        while live.pending and time.time() < deadline:
            live.step()
        assert not live.pending and live.planner is not None                # decided there, not in the fallback
        assert f['returning'] and live.e4.actions[n]['flight'] == f['id']
        assert live.sky.current[f['id']] is live.e4.actions[n]['decision']  # booked in the server's planner
    finally:
        live.planner.close()
        live.planner = None


FED_SCENE = {**SCENE, 'places': {**SCENE['places'],
                                 'Yard': {'kind': 'hub', 'operator': 'op1', 'pads': [[-4.0, -16.0], [-1.0, -16.0]]}}}


@pytest.fixture(scope='module')
def live_fed():
    import run_scenario
    sc = scenario.load(FED_SCENE)
    try:
        run_scenario.checkpoint_path(sc['sim']['checkpoint'])
    except FileNotFoundError:
        pytest.skip('the shipped checkpoint is not on this machine')
    import utm_server
    return utm_server.LiveUTM(sc, slots=4, providers='real')


def test_with_providers_each_operator_books_through_its_own(live_fed):
    s = live_fed.scene()['providers']
    assert s['of']['op0'] == 'P0' and s['of']['op1'] == 'P1' and s['of']['Hospital'] == 'P2'
    a, b = live_fed.request('op0', 'Shop'), live_fed.request('op1', 'Shop')
    assert a['status'] == b['status'] == 'approved' and (a['provider'], b['provider']) == ('P0', 'P1')
    assert live_fed.flights[a['flight']]['provider'] == 'P0'
    assert ' via P1: ' in live_fed.events[-1]['text']
    v = live_fed.state()['providers']
    by = {p['name']: p for p in v['providers']}
    assert by['P0']['approved'] == by['P1']['approved'] == 1 and v['bookings'] == 2 and v['lookups'] > 0


def test_with_providers_an_emergency_and_a_zone_stay_in_step(live_fed):
    e = live_fed.emergency('Hospital', 'Shop', 'Depot')            # the hospital's provider books it (its Responder)
    assert e['status'] == 'approved' and live_fed.fed.owner(e['flight']) == 'P2' and e['provider'] == 'P2'
    assert live_fed.zone([[30, 30], [34, 30], [34, 34]], for_s=20)['status'] == 'approved'
    assert all('zone:zone_0' in p.zone_keys for p in live_fed.fed.fed.planners.values())     # every provider was told
    live_fed.free.extend(i for i in range(live_fed.n) if i not in live_fed.free)
    r = live_fed.request('op0', 'Shop')                             # still decided by P0, around the zone
    v = live_fed.fed_view
    assert r['status'] in ('approved', 'rejected') and sum(p['approved'] + p['rejected'] for p in v['providers']) == 4
    assert live_fed.sky.ledger == {} or all(o.startswith('zone:') for rows in live_fed.sky.ledger.values() for *_, o in rows)


def test_with_providers_every_event_says_who_logged_it(live_fed):
    plan = [e for e in live_fed.events if e['type'] in ('booked', 'rejected') and 'flight' in e]
    assert plan and all(e['source'] == 'planner' and e['provider'] == live_fed.fed.owner(e['flight']) for e in plan)
    assert all(e['detail']['decide_ms'] >= 0 and 'peers' in e['detail'] for e in plan)
    zone = [e for e in live_fed.events if e['type'] == 'zone_on']
    assert zone and all(e['source'] == 'authority' and 'provider' not in e for e in zone)


def test_with_providers_a_zone_is_replanned_by_the_flights_own_provider(live_fed):
    f = _flying(live_fed)                                           # op0's: P0's
    mgr, plan = live_fed.fed.manager_of(f['id']), live_fed.fed.planner_of(f['id'])
    n, acts = len(mgr.actions), live_fed.fed.stats['P0']['actions']
    r = live_fed.zone(_shop_zone(), for_s=60, background=False)
    assert r['replanning'] >= 1 and not live_fed.pending and f['returning']
    a = next(x for x in mgr.actions[n:] if x['flight'] == f['id'])
    assert a['provider'] == 'P0' and plan.current[f['id']] is a['decision']
    assert live_fed.fed.stats['P0']['actions'] == acts + len(mgr.actions) - n
    e = [e for e in live_fed.events if e.get('flight') == f['id'] and e['type'] == 'replan'][-1]
    assert e['provider'] == 'P0' and e['source'] == 'responder' and e['detail']['status'] == 'approved'
    zon = [x for x in live_fed.events if x['type'] == 'zone_on'][-1]          # each held flight, under its own provider
    by = zon['detail']['by_provider']
    assert f['id'] in by['P0'] and sorted(sum(by.values(), [])) == sorted(zon['detail']['flights'])
    assert all(live_fed.fed.owner(x) == p for p, xs in by.items() for x in xs)


def test_with_providers_a_refusal_before_any_plan_is_its_providers(live_fed):
    n, was = len(live_fed.events), live_fed.fed.stats['P1']['rejected']
    live_fed.set_fleet('op1', 0)
    try:
        r = live_fed.request('op1', 'Shop')
    finally:
        live_fed.set_fleet('op1', live_fed.n)
    assert r['status'] == 'rejected' and 'all 0 drones of op1 are out' in r['reason']
    e = next(e for e in live_fed.events[n:] if e['type'] == 'rejected')
    assert (e['provider'], e['source'], e['node'], e['detail']) == ('P1', 'planner', 'op1', {'rule': 'fleet'}) and ' via P1: ' in e['text']
    assert live_fed.fed.stats['P1']['rejected'] == was + 1


def test_an_operator_sees_only_its_own_provider():
    from utm.access import filter_state
    st = {'flights': [], 'events': [], 'providers': {'providers': [
        {'name': 'P0', 'operators': ['op0'], 'others': False, 'approved': 3, 'rejected': 0, 'cells': 9},
        {'name': 'P2', 'operators': ['op2'], 'others': True, 'approved': 1, 'rejected': 1, 'cells': 4}],
        'bookings': 5, 'lookups': 40}}
    assert filter_state(st, 'op0')['providers'] == {'providers': [{'name': 'P0', 'operators': ['op0'], 'others': False}]}
    assert filter_state(st, 'Hospital')['providers']['providers'][0]['name'] == 'P2'      # not listed: the shared one
    assert filter_state(st, 'admin', admin=True)['providers']['bookings'] == 5
