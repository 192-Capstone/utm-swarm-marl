"""
Tests for utm/conformance_log.py: how far (s, m) a drone is from its booking. Built on a real
booking (StrategicPlanner on an open map), so the numbers are checked against the planner's own profile.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)

from utm.conformance_log import ConformanceLog                       # noqa: E402
from utm.strategic_planner import FlightPlan, StrategicPlanner       # noqa: E402

OPEN = ([], ((-40.0, 40.0), (-40.0, 40.0)))


@pytest.fixture
def booked():
    sky = StrategicPlanner(*OPEN)
    d = sky.submit(FlightPlan('a', (-20.0, 0.0), (20.0, 0.0), t_earliest=5.0))
    assert d.status == 'approved'
    route = [(x, y) for x, y, _ in d.waypoints[1:-1]]
    prof = np.asarray(sky.profile(route, d.layer, d.waypoints[0][2])[0])
    log = ConformanceLog(lambda fid: sky.current.get(fid), sky.profile, sky.s.radius)
    return sky, d, prof, log


def at(prof, d, tau):
    """Where the booking has the drone tau s after its departure, and the absolute time."""
    k = int(np.argmin(np.abs(prof[:, 0] - tau)))
    return prof[k, 1:].copy(), d.t_dep + prof[k, 0]


def test_on_its_booking_is_zero(booked):
    _, d, prof, log = booked
    for tau in (2.0, 10.0, 20.0):
        p, t = at(prof, d, tau)
        log.record(t, {'a': p})
    f = log.flight('a')
    assert f['samples'] == 3 and abs(f['max_late_s']) < 1e-9 and f['max_xy_m'] < 1e-9 and f['outside_share'] == 0


def test_behind_its_times_is_late_and_ahead_is_early(booked):
    _, d, prof, log = booked
    p, t = at(prof, d, 15.0)
    log.record(t + 4.0, {'a': p})
    log.record(t - 2.0, {'a': p})
    late = [s[1] for s in log.samples['a']]
    assert late == pytest.approx([4.0, -2.0])
    assert log.flight('a')['final_late_s'] == pytest.approx(-2.0)


def test_sideways_is_distance_from_the_booked_path_and_outside_past_the_radius(booked):
    sky, d, prof, log = booked
    p, t = at(prof, d, 15.0)                       # the route runs along x: sideways is y
    log.record(t, {'a': p + [0.0, 1.0, 0.0]})
    log.record(t + 1.0, {'a': at(prof, d, 16.0)[0] + [0.0, sky.s.radius + 0.5, 0.0]})
    f = log.flight('a')
    assert f['max_xy_m'] == pytest.approx(sky.s.radius + 0.5, abs=0.2)
    assert f['outside_share'] == 0.5
    assert abs(log.samples['a'][0][1]) < 0.3       # sideways is not late


def test_a_replan_is_measured_against_the_new_booking(booked):
    sky, d, prof, log = booked
    p, t = at(prof, d, 10.0)
    log.record(t, {'a': p})
    sky.release('a', -np.inf)
    d2 = sky.submit(FlightPlan('a', (-20.0, 0.0), (20.0, 0.0), t_earliest=40.0))
    assert d2.status == 'approved' and d2.t_dep > d.t_dep
    log.record(t, {'a': p})                        # same place and time: now far ahead of the new booking
    assert log.samples['a'][1][1] < -20.0 and log.flight('a')['bookings'] == 2


def test_drones_without_a_booking_are_skipped(booked):
    _, d, prof, log = booked
    p, t = at(prof, d, 5.0)
    log.record(t, {'intruder_0': p, 'a': p})
    assert set(log.samples) == {'a'} and log.flight('intruder_0') is None


def test_report_pools_by_tag(booked):
    sky, d, prof, log = booked
    sky.submit(FlightPlan('b', (-20.0, 10.0), (20.0, 10.0), t_earliest=5.0))
    db = sky.current['b']
    pb = np.asarray(sky.profile([(x, y) for x, y, _ in db.waypoints[1:-1]], db.layer, db.waypoints[0][2])[0])
    for tau in (5.0, 10.0):
        p, t = at(prof, d, tau)
        log.record(t, {'a': p})
        q, u = at(pb, db, tau)
        log.record(u + 6.0, {'b': q})
    r = log.report({'b': 'disrupted'})
    assert r['flights']['a']['tag'] == 'clean' and r['flights']['b']['tag'] == 'disrupted'
    assert r['by_tag']['clean']['flights'] == 1 and r['by_tag']['clean']['late_s']['p95'] == pytest.approx(0.0, abs=1e-9)
    assert r['by_tag']['disrupted']['final_late_s']['p50'] == pytest.approx(6.0)
    assert r['radius_m'] == sky.s.radius
