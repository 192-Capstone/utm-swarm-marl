"""
The wire guard (modules/wire_guard.py): a forward radar model sees wires the Planner does not know; a drone
whose path a seen wire crosses at its height stops closing on it and climbs over or drops under it, then
gets its pilot back. What the radar cannot see (behind, too far, missed, not yet reported) changes nothing.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from modules.wire_guard import WireGuardPolicy, pass_height, sample_wires, visible  # noqa: E402

WIRE = np.array([[[6.0, -10.0, 4.2], [6.0, 10.0, 4.2]]])      # a level wire across +x, 4.2 m up


def test_wires_are_sampled_end_to_end():
    pts, piece = sample_wires(WIRE, 0.25)
    assert len(pts) == 81 and pts[0].tolist() == [6.0, -10.0, 4.2] and pts[-1].tolist() == [6.0, 10.0, 4.2]
    assert set(piece) == {0}
    assert len(sample_wires(np.zeros((0, 2, 3)), 0.25)[0]) == 0


def test_the_radar_sees_ahead_within_its_cone_and_range():
    pts = np.array([[5.0, 0.0, 4.0], [-5.0, 0.0, 4.0], [12.0, 0.0, 4.0], [3.0, 5.0, 4.0], [2.0, 0.0, 6.0]])
    seen = visible(np.array([0.0, 0.0, 4.0]), np.array([1.0, 0.0]), pts, 10.0, 35.0, 25.0)
    assert seen.tolist() == [True, False, False, False, False]   # ahead; behind, too far, too wide, too steep


def test_pass_height_is_the_nearer_allowed_side():
    assert pass_height(4.0, [4.2], 1.0, 1.0, 20.0) == pytest.approx(3.2)        # under is nearer
    assert pass_height(4.5, [4.2], 1.0, 1.0, 20.0) == pytest.approx(5.2)        # over is nearer
    assert pass_height(4.0, [2.5], 1.0, 2.0, 20.0) == pytest.approx(3.5)        # 1.5 m is below the floor
    assert pass_height(4.0, [4.2], 1.0, 3.5, 5.0) is None                       # neither allowed


class Straight:
    def act(self, obs, env, n):
        return {f'drone_{i}': [1.5, 0.0, 0.0, 0.0] for i in range(n)}


def env_at(x, z, wires=WIRE):
    raw = {'drone_0': {'position': [x, 0.0, z], 'velocity': [1.5, 0.0, 0.0]}}
    return SimpleNamespace(hidden_wires=wires, last_obs_raw=raw, episode_index=0,
                           adapter=SimpleNamespace(goals={'drone_0': [50.0, 0.0, z]}))


def guard(**kw):
    block = {'p_detect': 1.0, 'latency_s': 0.0, 'noise_m': 0.0, **kw}
    return WireGuardPolicy(Straight(), {'environment': {'control_timestep': 0.1}, 'wire_guard': block})


def test_a_seen_wire_at_its_height_stops_it_and_it_drops_under_then_flies_on():
    g = guard(hold_s=0.15)
    env = env_at(2.0, 4.0)
    assert g.act({}, env, 1)['drone_0'] == [0.0, 0.0, -1.0, 0.0]     # stops closing, drops towards 3.0 m
    env.last_obs_raw['drone_0']['position'] = [2.0, 0.0, 2.9]        # under the wire with room: flies on
    assert g.act({}, env, 1)['drone_0'] == [1.5, 0.0, 0.0, 0.0]
    env.last_obs_raw['drone_0']['position'] = [8.0, 0.0, 3.2]        # past it: handed back after hold_s
    assert [g.act({}, env, 1)['drone_0'] for _ in range(3)][-1] == [1.5, 0.0, 0.0, 0.0]
    assert g.wire_stats['takeovers'] == 1 and g.wire_stats['pieces_detected'] == 1


class Vertical(Straight):
    def __init__(self, vz):
        self.vz = vz

    def act(self, obs, env, n):
        return {f'drone_{i}': [1.5, 0.0, self.vz, 0.0] for i in range(n)}


def test_the_pass_height_is_a_limit_under_it_may_go_lower_not_higher():
    for vz, want in ((-0.5, -0.5), (0.5, -0.45)):                   # under the wire at 3.3 m, limit 3.0 m
        g = guard()
        g.inner = Vertical(vz)
        g.act({}, env_at(2.0, 4.0), 1)                                # sees it, chooses under (3.0 m)
        assert g.act({}, env_at(2.0, 3.3), 1)['drone_0'][2] == pytest.approx(want)
    g = guard()
    g.inner = Vertical(-0.5)
    assert g.act({}, env_at(2.0, 4.5), 1)['drone_0'][2] == 1.0   # over (5.4 m): no lower; climbs (capped)


def test_a_wire_clear_of_its_height_changes_nothing():
    g = guard()
    assert g.act({}, env_at(2.0, 6.0), 1)['drone_0'] == [1.5, 0.0, 0.0, 0.0]
    assert g.wire_stats['takeovers'] == 0


def test_what_the_radar_does_not_report_changes_nothing():
    assert guard(p_detect=0.0).act({}, env_at(2.0, 4.0), 1)['drone_0'] == [1.5, 0.0, 0.0, 0.0]   # missed
    assert guard().act({}, env_at(9.0, 4.0), 1)['drone_0'] == [1.5, 0.0, 0.0, 0.0]              # behind it
    g = guard(latency_s=0.2)                                          # reported 0.2 s after the scan
    acts = [g.act({}, env_at(2.0, 4.0), 1)['drone_0'] for _ in range(3)]
    assert acts[0] == acts[1] == [1.5, 0.0, 0.0, 0.0] and acts[2] == [0.0, 0.0, -1.0, 0.0]


def test_no_wires_no_guard_and_unknown_settings_are_refused():
    assert guard().act({}, env_at(2.0, 4.0, wires=None), 1)['drone_0'] == [1.5, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        guard(range=5.0)


def two_drones():
    """Drone 0 flies at the wire (sees it); drone 1 is past it, flying away (its radar never sees it)."""
    raw = {'drone_0': {'position': [2.0, 0.0, 4.0], 'velocity': [1.5, 0.0, 0.0]},
           'drone_1': {'position': [9.0, 0.0, 4.0], 'velocity': [1.5, 0.0, 0.0]}}
    return SimpleNamespace(hidden_wires=WIRE, last_obs_raw=raw, episode_index=0,
                           adapter=SimpleNamespace(goals={'drone_0': [50.0, 0.0, 4.0], 'drone_1': [50.0, 0.0, 4.0]}))


def test_shared_reports_reach_the_other_drones_after_share_s():
    g = guard(share=True, share_s=0.2)
    env = two_drones()
    g.act({}, env, 2)
    assert np.isfinite(g.ready[0]).sum() > 0 and not np.isfinite(g.ready[1]).any() and g.reports == []
    g.act({}, env, 2)
    assert not np.isfinite(g.ready[1]).any()
    g.act({}, env, 2)                                                 # 0.2 s on: drone 1 knows what drone 0 saw
    seen = np.isfinite(g.ready[0])
    assert (np.isfinite(g.ready[1]) == seen).all() and np.allclose(g.known[1][seen], g.known[0][seen])
    assert len(g.reports) == 1 and g.wire_stats['shared_points'] == seen.sum()
    off = guard()                                                     # off by default
    for _ in range(3):
        off.act({}, env, 2)
    assert not np.isfinite(off.ready[1]).any() and off.reports == []


def test_a_report_becomes_a_wire_for_the_planners_map():
    from utm.wires import wire_from_points
    x = np.linspace(0.0, 10.0, 41)
    w = wire_from_points(np.c_[x, np.full_like(x, 1.0), 4.0 + 0.05 * x])
    assert sorted(w.points) == [pytest.approx((0.0, 1.0)), pytest.approx((10.0, 1.0))]
    assert (w.z_lo, w.z_hi) == (pytest.approx(3.0), pytest.approx(5.5)) and w.half == pytest.approx(1.5)
    assert wire_from_points([[0.0, 0.0, 4.0]]) is None

