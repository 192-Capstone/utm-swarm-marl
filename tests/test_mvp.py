"""
test_mvp.py
-----------
B2 baseline: MVP, the air-traffic conflict-resolution method (baselines/mvp.py).

Core (plain 2D maths):
  A. Detection: approaching inside rpz within the look-ahead is a conflict; diverging, passing wide,
     too far ahead in time, or already past is not; two drones inside rpz with no relative motion are.
  B. One drone applying the correction alone (the other keeps flying) ends up passing at least at the
     resolution radius, for random conflict geometries.
  C. The two drones of a pair compute opposite corrections; a perfect head-on gives perpendicular
     pushes that separate them (no division by zero).
  D. Point-mass flights: head-on, crossing and a symmetric 4-drone swap keep their separation and
     every drone reaches its goal.

The policy (real observation layout, scripted MockAdapter, no noise):
  E. Bad settings are refused.
  F. Alone, it flies straight at the goal at pref_speed (no conflict, no correction).
  G. Two drones head-on through SwarmEnv: they avoid each other using only the neighbour slots.
  H. MVP-map flies around a pillar (obstacle points as static intruders) without touching it.
  I. resolution 'speed_alt' (urban variant): drone conflicts only change the speed along the route or
     make one drone climb; head-on and crossing pairs keep to their lines (an even 90 deg crossing
     also ends in a climb) and stay apart.

Run with:
    python -m pytest tests/test_mvp.py -q
"""

import copy
import math
import os
import sys

import numpy as np
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)

from baselines.mvp import DEFAULTS, MvpPolicy, along_route, climbs, detect, mvp_velocity, resolve  # noqa: E402
from envs.scenario_manager import DRONE_RADIUS                                  # noqa: E402
from envs.swarm_env import SwarmEnv                                             # noqa: E402
from tests.test_env_validation import MockAdapter                               # noqa: E402

ROUND7 = os.path.join(ROOT, 'configs', 'config_stage2_round7_teacher.yaml')
DT = 0.032


def config(n_agents=1, **mvp):
    with open(ROUND7, encoding='utf-8') as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg['environment']['n_agents'] = n_agents
    sn = cfg['environment'].setdefault('sensor_noise', {})
    for k in ('position', 'velocity', 'orientation', 'lidar'):
        sn[k] = 0.0
    if mvp:
        cfg['mvp'] = mvp
    return cfg


def cpa_distance(drel, vrel):
    vv = vrel @ vrel
    t = max(0.0, -(drel @ vrel) / vv) if vv > 1e-12 else 0.0
    return float(np.linalg.norm(drel + vrel * t))


# ---------------------------------------------------------------------------------------------- A
def test_detection():
    R, T = 0.5, 2.0
    assert detect([3.0, 0.1], [-2.0, 0.0], R, T)[0]                  # head-on, CPA 0.1 m, in 1.5 s
    assert not detect([3.0, 0.1], [2.0, 0.0], R, T)[0]                # flying apart
    assert not detect([3.0, 1.0], [-2.0, 0.0], R, T)[0]               # passes 1 m wide
    assert not detect([9.0, 0.1], [-2.0, 0.0], R, T)[0]               # enters rpz after 4.4 s > T
    assert not detect([-3.0, 0.1], [-2.0, 0.0], R, T)[0]              # CPA was in the past
    assert detect([0.3, 0.0], [0.0, 0.0], R, T)[0]                    # inside, no relative motion
    assert not detect([2.0, 0.0], [0.0, 0.0], R, T)[0]                # outside, no relative motion
    assert detect([0.2, 0.0], [1.0, 0.0], R, T)[0]                    # inside, leaving: still in conflict
    ok, tcpa = detect([3.0, 0.0], [-2.0, 0.0], R, T)
    assert ok and tcpa == pytest.approx(1.5)


# ---------------------------------------------------------------------------------------------- B
def test_one_drone_resolving_alone_clears_the_zone():
    """MVP's correction is a geometric approximation: resolving to radius r alone, the new miss
    distance is at least ~0.96 r (median exactly r, 20,000 random conflicts). BlueSky therefore
    resolves to rpz x resofach; with our margin 1.05 the miss is always at least rpz."""
    rng = np.random.default_rng(0)
    R, T = 0.5, 3.0
    checked, ratios = 0, []
    while checked < 2000:
        drel = rng.uniform(-4, 4, 2)
        vrel = rng.uniform(-2, 2, 2)
        if np.linalg.norm(drel) <= R * 1.2:
            continue
        conflict, tcpa = detect(drel, vrel, R, T)
        if not conflict or tcpa <= 0:
            continue
        # own velocity becomes v - dv, so the relative velocity (intruder - own) becomes vrel + dv
        assert cpa_distance(drel, vrel + resolve(drel, vrel, tcpa, R * 1.05)) >= R - 1e-6, (drel, vrel)
        ratios.append(cpa_distance(drel, vrel + resolve(drel, vrel, tcpa, R)) / R)
        checked += 1
    assert min(ratios) > 0.95 and abs(np.median(ratios) - 1.0) < 1e-3


# ---------------------------------------------------------------------------------------------- C
def test_pair_corrections_are_opposite():
    rng = np.random.default_rng(1)
    for _ in range(200):
        drel, vrel = rng.uniform(-3, 3, 2), rng.uniform(-2, 2, 2)
        ok, tcpa = detect(drel, vrel, 0.5, 3.0)
        if not ok:
            continue
        a = resolve(drel, vrel, tcpa, 0.5)
        b = resolve(-drel, -vrel, detect(-drel, -vrel, 0.5, 3.0)[1], 0.5)
        assert np.allclose(a, -b)


def test_perfect_head_on_pushes_sideways_and_separates():
    drel, vrel = np.array([3.0, 0.0]), np.array([-2.0, 0.0])
    ok, tcpa = detect(drel, vrel, 0.5, 2.0)
    a = resolve(drel, vrel, tcpa, 0.5)
    b = resolve(-drel, -vrel, tcpa, 0.5)
    assert np.all(np.isfinite(a)) and abs(a[0]) < 1e-9 and abs(a[1]) > 0.1   # purely sideways
    assert np.allclose(a, -b)
    # own moves at +1 m/s, intruder at -1 m/s; both apply their corrections
    own, intr = np.array([1.0, 0.0]) - a, np.array([-1.0, 0.0]) - b
    assert cpa_distance(drel, intr - own) >= 0.5


# ---------------------------------------------------------------------------------------------- D
def simulate(pos, goals, steps, rpz=0.5, look=2.0, v_max=2.0):
    """Drones that fly exactly the MVP velocity (no lag)."""
    pos, goals = np.array(pos, dtype=float), np.array(goals, dtype=float)
    vel = np.zeros_like(pos)
    seps = []
    for _ in range(steps):
        new = []
        for i in range(len(pos)):
            g = goals[i] - pos[i]
            d = np.linalg.norm(g)
            pref = g / d * min(v_max, 1.2 * d) if d > 1e-9 else np.zeros(2)
            intr = [(pos[j] - pos[i], vel[j] - vel[i], rpz, rpz * 1.05, look, 1.0)
                    for j in range(len(pos)) if j != i]
            new.append(mvp_velocity(vel[i], pref, intr, v_max)[0])
        vel = np.array(new)
        pos = pos + vel * DT
        seps.append(min(np.linalg.norm(pos[a] - pos[b]) for a in range(len(pos)) for b in range(a + 1, len(pos))))
    return pos, seps


@pytest.mark.parametrize('name,start,goal', [
    ('head-on', [[-3.0, 0.02], [3.0, -0.02]], [[3.0, 0.02], [-3.0, -0.02]]),
    ('crossing', [[-3.0, 0.0], [0.0, -3.0]], [[3.0, 0.0], [0.0, 3.0]]),
    ('swap4', [[-3.0, 0.0], [3.0, 0.0], [0.0, -3.0], [0.0, 3.0]], [[3.0, 0.0], [-3.0, 0.0], [0.0, 3.0], [0.0, -3.0]]),
])
def test_point_mass_flights_keep_separation(name, start, goal):
    pos, seps = simulate(start, goal, 1500)
    assert min(seps) >= 0.45, f'{name}: closest approach {min(seps):.3f} m'
    assert np.max(np.linalg.norm(pos - np.array(goal), axis=1)) < 0.1, f'{name}: not all at their goals'


# ---------------------------------------------------------------------------------------------- E-H
def test_bad_settings_refused():
    with pytest.raises(ValueError, match='unknown'):
        MvpPolicy(config(rpzz=0.3))
    with pytest.raises(ValueError, match='pref_speed'):
        MvpPolicy(config(pref_speed=3.0))
    with pytest.raises(ValueError):
        MvpPolicy(config(margin=0.9))
    with pytest.raises(ValueError):
        MvpPolicy(config(responsibility=0.0))
    cfg = config()
    cfg['observation']['schema'] = 'v2'
    with pytest.raises(ValueError, match='schema'):
        MvpPolicy(cfg)
    assert set(DEFAULTS) >= {'rpz', 'margin', 'lookahead', 'responsibility'}


def test_alone_flies_at_the_goal():
    cfg = config()
    env = SwarmEnv(cfg, adapter=MockAdapter(1))
    obs = env.start_episode({'drone_0': [0.0, 0.0, 2.0]}, {'drone_0': [5.0, 0.0, 2.0]}, obstacles=[])
    policy = MvpPolicy(cfg)
    assert np.allclose(policy.act(obs, env, 1)['drone_0'], [2.0, 0.0, 0.0, 0.0], atol=1e-4)
    assert policy.conflicts == 0


def test_two_drones_head_on_in_the_env():
    cfg = config(n_agents=2)
    env = SwarmEnv(cfg, adapter=MockAdapter(2))
    obs = env.start_episode({'drone_0': [-3.0, 0.05, 2.0], 'drone_1': [3.0, -0.05, 2.0]},
                            {'drone_0': [3.0, 0.05, 2.0], 'drone_1': [-3.0, -0.05, 2.0]}, obstacles=[])
    policy = MvpPolicy(cfg)
    closest, info = np.inf, {}
    for _ in range(900):
        obs, _, done, info = env.step(policy.act(obs, env, 2))
        closest = min(closest, info['min_inter_drone_distance'])
        if done:
            break
    assert policy.conflicts > 0
    assert closest >= 0.45, f'closest approach {closest:.3f} m'
    assert info['reason'] == 'success', info['reason']


def test_mvp_map_flies_around_a_pillar():
    cfg = config()
    env = SwarmEnv(cfg, adapter=MockAdapter(1))
    pillar = {'type': 'pillar', 'center': (0.0, 0.15), 'radius': 0.4, 'height': 5.0}
    obs = env.start_episode({'drone_0': [-3.0, 0.0, 2.0]}, {'drone_0': [3.0, 0.0, 2.0]}, obstacles=[pillar])
    policy = MvpPolicy(cfg, use_map=True)
    gap, info = np.inf, {}
    for _ in range(900):
        obs, _, done, info = env.step(policy.act(obs, env, 1))
        gap = min(gap, info['obstacle_distance'][0])
        if done:
            break
    assert gap > DRONE_RADIUS, f'touched the pillar (gap {gap:.3f} m)'
    assert info['reason'] == 'success', info['reason']


# ---------------------------------------------------------------------------------------------- I
def test_speed_alt_parts_and_who_climbs():
    rng = np.random.default_rng(0)
    for _ in range(50):
        dv = rng.normal(size=2)
        a = rng.uniform(-math.pi, math.pi)
        u = np.array([math.cos(a), math.sin(a)])
        along, side = along_route(dv, u)
        assert np.allclose(along + side, dv) and abs(side @ u) < 1e-9
        assert climbs(u) != climbs(-u)                    # of two opposite headings exactly one climbs
    with pytest.raises(ValueError, match='resolution'):
        MvpPolicy(config(resolution='sideways'))
    with pytest.raises(ValueError, match='climb'):
        MvpPolicy(config(resolution='speed_alt', climb_m=-1.0))
    assert MvpPolicy(config()).resolution == 'horizontal'


def fly_pair(starts, goals, **mvp):
    cfg = config(n_agents=2, resolution='speed_alt', **mvp)
    env = SwarmEnv(cfg, adapter=MockAdapter(2))
    obs = env.start_episode({f'drone_{i}': s for i, s in enumerate(starts)},
                            {f'drone_{i}': g for i, g in enumerate(goals)}, obstacles=[])
    policy = MvpPolicy(cfg)
    closest, info, track = np.inf, {}, []
    for _ in range(1200):
        obs, _, done, info = env.step(policy.act(obs, env, 2))
        closest = min(closest, info['min_inter_drone_distance'])
        track.append(env.adapter.get_positions()[:2].copy())
        if done:
            break
    return policy, closest, info, np.asarray(track)


def test_speed_alt_head_on_one_climbs_nobody_steps_sideways():
    policy, closest, info, track = fly_pair([[-3.0, 0.0, 2.0], [3.0, 0.0, 2.0]], [[3.0, 0.0, 2.0], [-3.0, 0.0, 2.0]])
    assert policy.climbs >= 1
    assert np.abs(track[:, :, 1]).max() < 0.05, 'stepped sideways off its line'
    up = track[:, :, 2].max(axis=0) - 2.0
    assert (up > 0.5).sum() == 1, f'exactly one climbs (rose {up})'
    assert closest >= 0.45, f'closest approach {closest:.3f} m'
    assert info['reason'] == 'success', info['reason']


def test_speed_alt_crossing_keeps_both_on_their_lines():
    policy, closest, info, track = fly_pair([[-3.0, 0.0, 2.0], [0.0, -3.2, 2.0]], [[3.0, 0.0, 2.0], [0.0, 2.8, 2.0]])
    assert policy.conflicts > 0
    assert np.abs(track[:, 0, 1]).max() < 0.05 and np.abs(track[:, 1, 0]).max() < 0.05, 'left its line'
    assert closest >= 0.45, f'closest approach {closest:.3f} m'
    assert info['reason'] == 'success', info['reason']
