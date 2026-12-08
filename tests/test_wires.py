"""
Overhead street wires in the Planner (utm/wires.py, StrategicPlanner(..., wires=...)): no route along or across
a street on a layer its wire band reaches into, and no climb from or descent to a pad under a wire through the
band. Layers of 2 m from 1 m (centres 2, 4, ..., 16 m); one street along y = 0 (corridor 2 m either side),
wires from 4.6 to 11 m: layer 0 (1-3 m) is under them, layers 1-4 (3-11 m) reach into them, 5+ are above.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utm.strategic_planner import FlightPlan, Settings, StrategicPlanner  # noqa: E402
import numpy as np  # noqa: E402
from utm.wires import Wire, under_wires, wires_across_open, wires_from_roads  # noqa: E402

B = ((-20.0, 20.0), (-20.0, 20.0))
STREET = Wire(((-30.0, 0.0), (30.0, 0.0)), half=2.0)


def sky(wires=(), **kw):
    kw.setdefault('layer_penalty', 100.0)        # s per layer: a flight keeps its preferred layer if it may
    return StrategicPlanner([], B, settings=Settings(n_layers=8, **kw), wires=wires)


def test_no_cruise_across_the_street_in_the_wire_band():
    fp = dict(start=(0.0, -10.0), goal=(0.0, 10.0), layer=3)       # wants 7-9 m, the middle of the band
    assert sky().submit(FlightPlan('a', **fp)).layer == 3          # no wires: books it
    d = sky([STREET]).submit(FlightPlan('a', **fp))
    assert d.status == 'approved' and d.layer not in (1, 2, 3, 4)  # under the wires or above them
    assert sky([STREET]).route((0.0, -10.0), (0.0, 10.0), 3) is None
    assert sky([STREET]).route((0.0, -10.0), (0.0, 10.0), 0) is not None   # under the band: crosses


def test_a_pad_under_a_wire_only_allows_cruising_below_the_band():
    fp = FlightPlan('a', start=(1.0, 0.5), goal=(0.0, 10.0), layer=6)      # take-off pad in the street
    assert sky().submit(fp).layer == 6
    d = sky([STREET]).submit(fp)
    assert d.status == 'approved' and d.layer == 0                 # the climb to 13 m would go through the wires
    d = sky([STREET], layers_open=(5, 6, 7)).submit(fp)           # nothing open below the band
    assert d.status == 'rejected'


def test_a_mid_air_replan_only_checks_the_goal_pad():
    s = sky([STREET])
    fp = FlightPlan('a', start=(1.0, 0.5), goal=(0.0, 10.0), layer=6)
    assert s._through_wires(fp, 6, from_pad=True) and not s._through_wires(fp, 6, from_pad=False)
    assert not s._through_wires(fp, 0, from_pad=True)              # cruising at 1-3 m stays under 4.6 m


def test_wires_from_roads_skips_footways_and_moves_into_the_map_frame():
    roads = [{'k': 'residential', 'w': 6.5, 'p': [[-73.0, 230.0], [-63.0, 230.0]]},
             {'k': 'footway', 'w': 1.8, 'p': [[-73.0, 240.0], [-63.0, 240.0]]}]
    ws = wires_from_roads(roads, offset=(73.0, -230.0))
    assert len(ws) == 1 and ws[0].points == ((0.0, 0.0), (10.0, 0.0)) and ws[0].half == pytest.approx(4.25)
    assert under_wires(ws, (5.0, 4.0)) and not under_wires(ws, (5.0, 4.5))
    assert ws[0].reaches(3.0, 5.0) and not ws[0].reaches(1.0, 3.0) and not ws[0].reaches(11.0, 13.0)


def test_lines_across_open_ground_go_straight_over_it_and_stop_at_buildings():
    house = lambda x, y: -5.0 <= x <= 5.0 and -5.0 <= y <= 5.0           # one building in the middle
    ws = wires_across_open(lambda x, y: not house(x, y), B, 3, np.random.RandomState(1), min_len=15.0)
    assert 1 <= len(ws) <= 3
    for w in ws:
        (ax, ay), (bx, by) = w.points
        assert np.hypot(bx - ax, by - ay) >= 15.0 and w.half == pytest.approx(1.5)
        for t in np.linspace(0.0, 1.0, 50):                              # never through the building
            assert not house(ax + t * (bx - ax), ay + t * (by - ay))
    assert wires_across_open(lambda x, y: False, B, 3, np.random.RandomState(1)) == []
    again = wires_across_open(lambda x, y: not house(x, y), B, 3, np.random.RandomState(1), min_len=15.0)
    assert [w.points for w in again] == [w.points for w in ws]              # the same seed, the same lines


def test_hidden_wires_hang_between_poles_and_sag_in_the_middle():
    from utm.wires import distance_to_segments, wire_segments
    segs = wire_segments([((0.0, 0.0), (20.0, 0.0))], np.random.RandomState(0), z_range=(5.0, 5.0),
                         sag_range=(0.5, 0.5), pieces=8)
    assert segs.shape == (8, 2, 3)
    assert segs[0, 0].tolist() == [0.0, 0.0, 5.0] and segs[-1, 1].tolist() == [20.0, 0.0, 5.0]   # at the poles
    assert segs[3, 1, 2] == pytest.approx(4.5)                                                 # lowest mid-span
    d = distance_to_segments(segs, [[10.0, 0.0, 4.5], [10.0, 1.0, 4.5], [10.0, 0.0, 2.5]])
    assert d == pytest.approx([0.0, 1.0, 2.0])
    assert distance_to_segments(np.zeros((0, 2, 3)), [[0.0, 0.0, 0.0]]).tolist() == [np.inf]


def test_a_wire_learned_later_is_routed_around_from_then_on():
    s = sky()
    assert s.route((0.0, -10.0), (0.0, 10.0), 3) is not None           # planned (and cached) before
    s.add_wires([STREET])
    assert s.route((0.0, -10.0), (0.0, 10.0), 3) is None
    assert s.submit(FlightPlan('a', start=(0.0, -10.0), goal=(0.0, 10.0), layer=3)).layer not in (1, 2, 3, 4)
