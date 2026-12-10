"""
The UTM's answer to reported wires (utm/wire_response.py): reports along one wire make one learned wire; then
  1 a flight still on its pad with a learned wire over its take-off or landing pad is booked from / to clear pads,
  2 a drone stuck under one at its take-off pad slides out sideways and is re-planned from the clear spot,
  3 a drone whose landing pad is under one lands beside it and slides in low to its pad (no room: another pad);
a refused re-plan is tried again every RETRY_S.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utm.strategic_planner import Decision, FlightPlan, Settings, StrategicPlanner  # noqa: E402
from utm.wire_response import (CLEAR_M, N_SPOTS, RETRY_S, SLIDE_S, SLIDE_Z_M, STUCK_S, Flight,  # noqa: E402
                               WireResponder)

B = ((-20.0, 20.0), (-20.0, 20.0))
INSIDE = lambda x, y: -20.0 <= x <= 20.0 and -20.0 <= y <= 20.0        # noqa: E731


def report(x0, x1, y=0.0, z=3.0):
    x = np.arange(x0, x1 + 1e-9, 0.25)
    return np.c_[x, np.full_like(x, y), np.full_like(x, z)]


def setup(*plans, free=INSIDE, **kw):
    sky = StrategicPlanner([], B, settings=Settings(n_layers=2))
    for fp in plans:
        assert sky.submit(fp).status == 'approved'
    return sky, WireResponder(sky, free, **kw)


def test_reports_along_one_wire_make_one_wire_the_planner_routes_around():
    sky, r = setup(walls=True)
    assert sky.route((0.0, -10.0), (0.0, 10.0), 0) is not None
    r.learn(report(-15.0, -5.0))
    r.learn(report(-5.0, 15.0))                                    # the same wire, further along: joined
    r.learn(report(-15.0, 15.0, y=12.0))                           # another wire
    assert r.stats['wires'] == 2 and len(sky.wires) == 2
    (a, b) = sorted(r.wires[0].points)
    assert a[0] == pytest.approx(-15.0) and b[0] == pytest.approx(15.0)
    assert r.wires[0].z_lo == pytest.approx(2.0) and r.wires[0].reaches(1.0, 3.0)
    r0 = sky.route((0.0, -10.0), (0.0, 10.0), 0)                     # the 1-3 m layer may not cross it now:
    assert min(x for x, _ in r0) < -15.0                             #   round its end


def test_by_default_learned_wires_stay_off_the_planners_map():
    sky, r = setup()
    r.learn(report(-15.0, 15.0))
    assert r.stats['wires'] == 1 and sky.wires == []


def test_a_wire_above_the_cruise_height_needs_nothing():
    sky, r = setup(FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=0))
    r.learn(report(-15.0, 15.0, z=4.5))                               # band from 3.5 m: the 2 m flight passes under
    up = Flight(0, 'a', (0.0, 0.5, 1.2), (0.0, 0.5), (0.0, 15.0), 2.0, True)
    down = Flight(0, 'a', (0.0, 8.0, 2.0), (0.0, -15.0), (0.0, 0.5), 2.0, True)
    wait = Flight(0, 'a', (0.0, 0.5, 1.0), (0.0, 0.5), (0.0, 15.0), 2.0, False, True)
    assert r.check(5.0, [up]) == [] and r.check(6.0 + STUCK_S, [up]) == [] and r.check(7.0, [down]) == []
    assert r.check(8.0, [wait]) == []


# ------------------------------------------------------------------ 1: a flight still on its pad
def test_a_waiting_flight_gets_the_nearest_clear_pad():
    sky, r = setup(FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1), pads=[(0.0, 0.5), (6.0, 6.0), (0.0, 15.0)])
    r.learn(report(-15.0, 15.0))
    f = Flight(0, 'a', (0.0, 0.5, 1.0), (0.0, 0.5), (0.0, 15.0), 4.0, False, True)
    (_, what, (d, start)), = r.check(2.0, [f])
    assert what == 'repad' and d.status == 'approved' and start == (6.0, 6.0)
    assert d.waypoints[0][:2] == pytest.approx((6.0, 6.0)) and d.waypoints[-1][:2] == pytest.approx((0.0, 15.0))
    assert sky.plans['a'].start == (6.0, 6.0) and r.check(3.0, [f]) == []      # once


def test_a_waiting_flight_whose_landing_pad_is_under_a_wire_gets_another():
    sky, r = setup(FlightPlan('a', (0.0, -15.0), (0.0, 0.5), layer=1), pads=[(0.0, -15.0), (0.0, 0.5), (-7.0, 5.0)])
    r.learn(report(-15.0, 15.0))
    f = Flight(0, 'a', (0.0, -15.0, 1.0), (0.0, -15.0), (0.0, 0.5), 4.0, False, True)
    (_, what, (d, start)), = r.check(2.0, [f])
    assert what == 'repad' and start is None and d.waypoints[-1][:2] == pytest.approx((-7.0, 5.0))


def fed_setup(*plans, free=INSIDE, **kw):
    """The same, the UTM being 2 providers (flights dealt in turn) sharing a directory."""
    from utm.federation import FederatedUTM
    fed = FederatedUTM([], B, n_providers=2, settings=Settings(n_layers=2))
    for fp in plans:
        assert fed.submit(fp).status == 'approved'
    return fed, WireResponder(fed, free, **kw)


def test_federated_each_provider_rebooks_its_own_flight_as_the_central_utm_would():
    pads = [(0.0, 0.5), (6.0, 6.0), (0.0, 15.0), (-6.0, -6.0)]
    fps = [FlightPlan('x', (-6.0, -6.0), (-15.0, -15.0), layer=0), FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1)]
    sky, r = setup(*fps, pads=pads)
    fed, rf = fed_setup(*fps, pads=pads)
    assert fed.dir.owner['a'] == 'P1'
    f = Flight(0, 'a', (0.0, 0.5, 1.0), (0.0, 0.5), (0.0, 15.0), 4.0, False, True)
    for resp in (r, rf):
        resp.learn(report(-15.0, 15.0))
    (_, w1, (d1, s1)), = r.check(2.0, [f])
    (_, w2, (d2, s2)), = rf.check(2.0, [f])
    assert (w1, s1) == (w2, s2) == ('repad', (6.0, 6.0))
    assert (d1.status, d1.t_dep, d1.layer, d1.waypoints) == (d2.status, d2.t_dep, d2.layer, d2.waypoints)
    p0, p1 = fed.planners['P0'], fed.planners['P1']
    assert p1.plans['a'].start == (6.0, 6.0) and p1.current['a'] is d2 and 'a' not in p0.current
    assert {o for rows in dict.values(p0.ledger) for _, _, o in rows} <= {'x'}


def test_federated_a_stuck_take_off_is_replanned_by_its_own_provider():
    fps = [FlightPlan('x', (-6.0, -6.0), (-15.0, -15.0), layer=0), FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1)]
    sky, r = setup(*fps)
    fed, rf = fed_setup(*fps)
    f = Flight(0, 'a', (0.0, 0.5, 1.8), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    out = []
    for resp in (r, rf):
        resp.learn(report(-15.0, 15.0, z=3.5))
        resp.check(5.0, [f])
        (_, what, p), = resp.check(5.0 + STUCK_S, [f])
        there = Flight(0, 'a', (p[0], p[1], 1.8), (0.0, 0.5), (0.0, 15.0), 4.0, True)
        (_, what, d), = resp.check(7.0 + STUCK_S, [there])
        out.append((what, d))
    (w1, d1), (w2, d2) = out
    assert w1 == w2 == 'takeoff'
    assert (d1.status, d1.t_dep, d1.layer, d1.waypoints) == (d2.status, d2.t_dep, d2.layer, d2.waypoints)
    assert fed.planners['P1'].current['a'] is d2 and fed.dir.stats['respond']['transactions'] >= 1


def test_federated_learned_wires_reach_every_provider():
    fed, r = fed_setup(walls=True)
    r.learn(report(-15.0, 15.0))
    assert all(len(p.wires) == 1 for p in fed.planners.values()) and len(fed.wires) == 1


# ------------------------------------------------------------------ 2: stuck at its take-off pad
def test_a_stuck_take_off_slides_out_then_climbs_from_there():
    sky, r = setup(FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1))
    r.learn(report(-15.0, 15.0, z=3.5))
    f = Flight(0, 'a', (0.0, 0.5, 1.8), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    assert r.check(5.0, [f]) == [] and r.check(5.0 + STUCK_S - 1.0, [f]) == []     # climbing past it, maybe
    (_, what, p), = r.check(5.0 + STUCK_S, [f])                         # stuck under it: out sideways, at 1.8 m
    assert what == 'slide' and p[2] == pytest.approx(1.8) and abs(p[1]) >= CLEAR_M - 1e-6
    assert np.hypot(p[0], p[1] - 0.5) < 3.0
    on_the_way = Flight(0, 'a', (0.0, 0.5 + 0.5 * (p[1] - 0.5), 1.8), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    assert r.check(6.0 + STUCK_S, [on_the_way]) == []
    there = Flight(0, 'a', (p[0], p[1], 1.8), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    (_, what, d), = r.check(7.0 + STUCK_S, [there])                     # clear of it: a normal climb from here
    assert what == 'takeoff' and d.status == 'approved' and d.waypoints[0][:2] == pytest.approx(p[:2])
    assert d.waypoints[-1][:2] == pytest.approx((0.0, 15.0))                 # on to its goal (any layer)
    climbed = Flight(0, 'a', (0.0, 0.5, 3.9), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    assert setup(FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1))[1].check(5.0, [climbed]) == []


def test_a_slide_that_does_not_get_there_is_called_off():
    sky, r = setup(FlightPlan('a', (0.0, 0.5), (0.0, 0.5 + 15.0), layer=1))
    r.learn(report(-15.0, 15.0, z=3.5))
    r.learn(report(-15.0, 15.0, y=15.5, z=3.5))                       # its landing pad is under a wire too
    f = Flight(0, 'a', (0.0, 0.5, 1.8), (0.0, 0.5), (0.0, 15.5), 4.0, True)
    r.check(5.0, [f])
    (_, what, _), = r.check(5.0 + STUCK_S, [f])
    assert what == 'slide'
    (_, what, route), = r.check(6.0 + STUCK_S + SLIDE_S, [f])
    assert what == 'back_to_pad' and route[-1] == (0.0, 0.5, sky.s.start_z)
    assert r.check(7.0 + STUCK_S + SLIDE_S, [f]) == []                  # called off: nothing more


def test_no_clear_spot_sends_it_back_down_on_its_pad():
    sky, r = setup(FlightPlan('a', (0.0, 0.5), (0.0, 15.0), layer=1), free=lambda x, y: False)
    r.learn(report(-15.0, 15.0, z=3.5))
    f = Flight(0, 'a', (0.0, 0.5, 1.5), (0.0, 0.5), (0.0, 15.0), 4.0, True)
    r.check(5.0, [f])
    (_, what, route), = r.check(5.0 + STUCK_S, [f])
    assert what == 'back_to_pad' and route[-1] == (0.0, 0.5, sky.s.start_z)


# ------------------------------------------------------------------ 3: a wire over its landing pad
def test_room_under_the_wire_land_beside_it_then_slide_in():
    sky, r = setup(FlightPlan('a', (0.0, -15.0), (0.0, 0.5), layer=1))
    r.learn(report(-15.0, 15.0, z=3.5))                               # 3.5 m: room to slide in at 1.3 m
    f = Flight(0, 'a', (0.0, -8.0, 4.0), (0.0, -15.0), (0.0, 0.5), 4.0, True)
    (_, what, d), = r.check(10.0, [f])
    assert what == 'landing' and d.status == 'approved'
    spot = tuple(d.waypoints[-1][:2])
    assert abs(spot[1]) >= CLEAR_M - 1e-6 and np.hypot(spot[0], spot[1] - 0.5) < 3.0
    high = Flight(0, 'a', (spot[0], spot[1], 3.5), (0.0, -15.0), spot, 4.0, True)
    assert r.check(15.0, [high]) == []                                   # still coming down
    low = Flight(0, 'a', (spot[0], spot[1], 1.8), (0.0, -15.0), spot, 4.0, True)
    (_, what, route), = r.check(16.0, [low])
    assert what == 'slide_in' and route[-1] == (0.0, 0.5, SLIDE_Z_M) and route[0][2] == SLIDE_Z_M
    assert r.check(17.0, [low]) == []


def test_no_room_under_the_wire_lands_at_another_pad():
    sky, r = setup(FlightPlan('a', (0.0, -15.0), (0.0, 0.5), layer=1), pads=[(0.0, -15.0), (0.0, 0.5), (-7.0, 5.0)])
    r.learn(report(-15.0, 15.0, z=2.0))                               # 2 m: no room under it
    f = Flight(0, 'a', (0.0, -8.0, 4.0), (0.0, -15.0), (0.0, 0.5), 4.0, True)
    (_, what, d), = r.check(10.0, [f])
    assert what == 'landing' and d.waypoints[-1][:2] == pytest.approx((-7.0, 5.0))
    there = Flight(0, 'a', (-7.0, 5.0, 1.5), (0.0, -15.0), (-7.0, 5.0), 4.0, True)
    assert r.check(20.0, [there]) == []                                  # lands there: no slide in


def test_a_refused_landing_is_tried_again_and_other_spots_too():
    sky, r = setup(FlightPlan('a', (0.0, -15.0), (0.0, 0.5), layer=1))
    r.learn(report(-15.0, 15.0))
    real, goals = sky.replan, []

    def busy_then_free(fid, pos, t, **kw):                         # traffic in the way until t = 16
        goals.append(kw.get('goal'))
        if t < 16.0:
            return Decision(fid, 'rejected', reason='no conflict-free option within 0.0 s')
        return real(fid, pos, t, **kw)
    sky.replan = busy_then_free
    f = Flight(0, 'a', (0.0, -8.0, 4.0), (0.0, -15.0), (0.0, 0.5), 4.0, True)
    assert r.check(10.0, [f]) == [] and len(set(goals)) == N_SPOTS     # every spot tried, all refused
    assert r.check(10.0 + RETRY_S / 2, [f]) == [] and len(goals) == N_SPOTS     # not before retry_s
    assert r.check(10.0 + RETRY_S, [f]) == []                           # tried again, refused again (t < 16)
    (_, what, d), = r.check(10.0 + 2 * RETRY_S, [f])
    assert what == 'landing' and d.status == 'approved'
    assert r.stats['retries'] == 2 and r.stats['failed'] == 0
