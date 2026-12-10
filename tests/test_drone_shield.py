"""
The learned pilot's last-moment give-way rule (modules/drone_shield.py): a drone about to meet another one stops
closing and slides to its right; every other drone keeps the pilot's command; control goes back hold_s after
the last threat.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from modules.drone_shield import DroneShieldPolicy, clearance, give_way, threats, wall_guard  # noqa: E402

KW = dict(horizon_s=2.0, miss_m=1.0, near_m=0.8, vertical_m=0.6)


def one(p, v, empty=False):
    return threats(np.array([[p]], float), np.array([[v]], float), np.array([[empty]]), **KW)[0] >= 0


def test_head_on_at_the_same_height_is_a_threat():
    assert one((3.0, 0.0, 0.0), (-2.0, 0.0, 0.0))              # meet in 1.5 s
    assert not one((3.0, 0.0, 0.0), (2.0, 0.0, 0.0))           # moving apart
    assert not one((6.0, 0.0, 0.0), (-2.0, 0.0, 0.0))          # 3 s away: beyond the horizon, 2 m apart then
    assert not one((3.0, 0.0, 1.0), (-2.0, 0.0, 0.0))          # a layer apart
    assert not one((3.0, 2.0, 0.0), (-2.0, 0.0, 0.0))          # passes 2 m to the side
    assert not one((3.0, 0.0, 0.0), (-2.0, 0.0, 0.0), empty=True)


def test_already_close_is_a_threat_even_when_still():
    assert one((0.5, 0.0, 0.2), (0.0, 0.0, 0.0))
    assert not one((1.5, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_the_most_urgent_of_two_threats_is_picked():
    p = np.array([[(3.0, 0.0, 0.0), (1.0, 0.3, 0.0)]])
    v = np.array([[(-2.0, 0.0, 0.0), (-1.0, 0.0, 0.0)]])
    assert threats(p, v, np.array([[False, False]]), **KW)[0] == 1


def test_head_on_both_keep_right_and_move_apart():
    a = give_way([1.5, 0.0], [3.0, 0.0], 1.0, 2.0)          # flying at the other one, which is ahead on +x
    b = give_way([-1.5, 0.0], [-3.0, 0.0], 1.0, 2.0)        # the other one, flying back at it
    assert a.tolist() == [0.0, -1.0] and b.tolist() == [0.0, 1.0]   # each to its own right: apart
    c = give_way([-1.0, 0.5], [3.0, 0.0], 1.0, 2.0)         # already flying away: only the sideways step
    assert c.tolist() == [-1.0, -0.5]
    assert np.hypot(*give_way([0.0, -2.0], [3.0, 0.0], 1.0, 2.0)) == pytest.approx(2.0)   # capped at v_max


class Fixed:
    def __init__(self, v):
        self.v, self.calls = v, 0

    def act(self, obs, env, n):
        self.calls += 1
        return {f'drone_{i}': [self.v, 0.0, 0.0, 0.3] for i in range(n)}


def env_obs(rel, wall_right=None):
    """Two drones; drone 0 sees drone 1 at rel (relative position, closing at 2 m/s); drone 1's slot empty.
    Goal along +x; an 8-ray LiDAR ring (ray 0 along +x, counter-clockwise) that sees a wall wall_right m away
    to drone 0's right (-y, ray 6), or nothing."""
    proc = SimpleNamespace(neighbor_pos_scale=1.0, neighbor_vel_scale=1.0, ring_rays=8)
    ns = np.zeros((2, 1, 6))
    ns[0, 0, :3] = rel
    ns[0, 0, 3:6] = (-2.0, 0.0, 0.0)
    lf = np.zeros((2, 50))
    lf[:, 9] = 1.0
    if wall_right is not None:
        lf[0, 42 + 6] = 1.0 - wall_right / 10.0
    return SimpleNamespace(obs_processor=proc, episode_index=0, lidar_range=10.0), {
        'neighbor_states': ns, 'neighbor_mask': np.array([[False], [True]]), 'local_fixed': lf}


def test_only_the_threatened_drone_gives_way_and_then_gets_control_back():
    cfg = {'environment': {'control_timestep': 0.1, 'v_max': 2.0}, 'shield': {'hold_s': 0.25}}
    sh = DroneShieldPolicy(Fixed(1.0), cfg)
    env, obs = env_obs((3.0, 0.0, 0.0))
    a = sh.act(obs, env, 2)
    assert a['drone_0'] == [0.0, -1.0, 0.0, 0.3] and a['drone_1'] == [1.0, 0.0, 0.0, 0.3]   # height, yaw: the pilot's
    env, obs = env_obs((30.0, 0.0, 0.0))                       # gone: held for hold_s, then handed back
    assert [sh.act(obs, env, 2)['drone_0'][:2] for _ in range(4)] == [[0.0, -1.0], [0.0, -1.0], [1.0, 0.0], [1.0, 0.0]]
    assert sh.stats['takeovers'] == 1 and sh.stats['shield_steps'] == 3


def test_no_sideways_step_into_a_wall():
    cfg = {'environment': {'control_timestep': 0.1, 'v_max': 2.0}}
    env, obs = env_obs((3.0, 0.0, 0.0), wall_right=0.8)
    sh = DroneShieldPolicy(Fixed(1.0), cfg)
    assert sh.act(obs, env, 2)['drone_0'][:2] == [0.0, 0.0]   # only stops closing
    assert sh.stats['wall_steps'] == 1
    env, obs = env_obs((3.0, 0.0, 0.0), wall_right=3.0)        # the wall is far enough: gives way as usual
    assert DroneShieldPolicy(Fixed(1.0), cfg).act(obs, env, 2)['drone_0'][:2] == [0.0, -1.0]


def test_clearance_reads_the_rays_on_that_side():
    ring = np.zeros(8)
    ring[2] = 0.9                                              # 1 m away along +y (heading +x)
    assert clearance(ring, 0.0, (0.0, 1.0), 10.0) == pytest.approx(1.0)
    assert clearance(ring, 0.0, (0.0, -1.0), 10.0) == np.inf
    assert clearance(ring, np.pi / 2, (-1.0, 0.0), 10.0) == pytest.approx(1.0)   # heading +y: ray 2 is -x


def test_unknown_settings_are_refused():
    with pytest.raises(ValueError):
        DroneShieldPolicy(Fixed(1.0), {'environment': {}, 'shield': {'miss': 1.0}})


def test_wall_guard_removes_only_the_motion_towards_a_close_wall():
    ring = np.zeros(8)
    ring[0] = 0.92                                             # 0.8 m ahead (+x, heading +x)
    v, hit = wall_guard((1.0, 0.5), ring, 0.0, 10.0, 1.2)
    assert hit and v == pytest.approx((0.0, 0.5))              # stops closing, keeps sliding along it
    v, hit = wall_guard((-1.0, 0.5), ring, 0.0, 10.0, 1.2)     # moving away: untouched
    assert not hit and v == pytest.approx((-1.0, 0.5))
    v, hit = wall_guard((1.0, 0.5), ring, 0.0, 10.0, 0.5)      # further than guard_m: untouched
    assert not hit and v == pytest.approx((1.0, 0.5))
    ring[2] = 0.95                                             # and 0.5 m to the left (+y): a corner
    v, hit = wall_guard((1.0, 1.0), ring, 0.0, 10.0, 1.2)
    assert hit and v == pytest.approx((0.0, 0.0))


def test_wall_guard_acts_on_every_drone_without_a_threat_and_is_off_by_default():
    env, obs = env_obs((30.0, 0.0, 0.0))                       # no threat
    obs['local_fixed'][1, 42 + 0] = 0.95                       # drone 1: a wall 0.5 m ahead
    off = DroneShieldPolicy(Fixed(1.0), {'environment': {'control_timestep': 0.1, 'v_max': 2.0}})
    assert off.act(obs, env, 2)['drone_1'][:2] == [1.0, 0.0] and off.stats['wall_guard_steps'] == 0
    on = DroneShieldPolicy(Fixed(1.0), {'environment': {'control_timestep': 0.1, 'v_max': 2.0},
                                        'shield': {'wall_guard_m': 1.2}})
    a = on.act(obs, env, 2)
    assert a['drone_1'][:2] == pytest.approx([0.0, 0.0]) and a['drone_1'][2:] == [0.0, 0.3]   # height, yaw kept
    assert a['drone_0'] == [1.0, 0.0, 0.0, 0.3]                 # no wall: untouched
    assert on.stats['wall_guard_steps'] == 1 and on.stats['shield_steps'] == 0
    with pytest.raises(ValueError):
        DroneShieldPolicy(Fixed(1.0), {'environment': {}, 'shield': {'wall_guard_m': -1.0}})
