"""
Hidden wires in the simulator (envs/swarm_env.py hidden_wires, off by default): a flying drone that touches one
crashes (crash_kind 'wire'); one that passes near only has its closest distance recorded (wire_min_dist). And
eval_layered.crash_places counts wire strikes on their own. Drones are moved with adapter.place (teleport, still).
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from envs.swarm_env import SwarmEnv  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config_stage2_round7_teacher.yaml')
SPAWNS = {'drone_0': [0.0, 0.0, 1.0], 'drone_1': [0.0, 10.0, 1.0]}
GOALS = {'drone_0': [10.0, 0.0, 1.0], 'drone_1': [10.0, 10.0, 1.0]}
ZERO = {'drone_0': [0.0] * 4, 'drone_1': [0.0] * 4}
WIRE = np.array([[[5.0, -20.0, 4.0], [5.0, 20.0, 4.0]]])      # across both flights' way, 4 m up


def make_env(wires=WIRE):
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    cfg.pop('scenario_mix', None)
    cfg['environment'].update(n_agents=2, collision_physics=False, crash_mode='remove')
    cfg['environment'].pop('sensor_noise', None)
    cfg.setdefault('obstacles', {})['enabled'] = False
    env = SwarmEnv(cfg, device=torch.device('cpu'))
    env.hidden_wires = wires
    env.start_episode(SPAWNS, GOALS, obstacles=[])
    return env


def test_a_drone_that_touches_a_hidden_wire_crashes_one_that_passes_near_does_not():
    env = make_env()
    env.adapter.place(0, [5.05, 0.0, 4.0])           # into the wire
    env.adapter.place(1, [5.0, 10.0, 5.0])           # 1 m above it
    env.step(ZERO)
    assert env.crashed.tolist() == [True, False] and env.crash_kind[0] == 'wire'
    assert env.wire_min_dist[1] == np.float32(1.0) or abs(env.wire_min_dist[1] - 1.0) < 1e-3
    env.close()


def test_without_hidden_wires_nothing_changes():
    env = make_env(wires=None)
    env.adapter.place(0, [5.05, 0.0, 4.0])
    env.step(ZERO)
    assert not env.crashed.any() and np.isinf(env.wire_min_dist).all()
    env.close()


def test_crash_places_counts_wire_strikes_on_their_own():
    from eval_layered import crash_places
    env = SimpleNamespace(crashed=np.array([True, True]), crash_pos=np.array([[5.0, 0.0, 4.0], [5.0, 3.0, 4.0]]),
                          crash_kind=['wire', 'drone'], _cruise={'drone_0': 4.0, 'drone_1': 4.0},
                          _spawns=np.array([[0.0, 0.0, 1.0]] * 2), goals=np.array([[10.0, 0.0, 1.0]] * 2),
                          hidden_wires=WIRE, wire_min_dist=np.array([0.0, 0.5]))
    r = crash_places(env, 2, ['a', 'b'])
    assert r == {'crashed_pad': 0, 'crashed_building': 0, 'crashed_air': 1, 'crashed_wire': 1,
                 'wire_within_1m': 2, 'wire_within_2m': 2}


def test_stuck_flights_are_counted_with_where_they_are_stuck():
    from eval_layered import stuck_places
    # six flights; the wire runs along x = 5. Pads at x = 5 are under it, pads at x = 0 / 10 are not.
    spawns = np.array([[5.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
                       [0.0, 0.0, 1.0]])
    goals = np.array([[10.0, 0.0, 1.0], [5.0, 3.0, 1.0], [10.0, 0.0, 1.0], [10.0, 0.0, 1.0], [10.0, 0.0, 1.0],
                      [10.0, 0.0, 1.0]])
    pos = [[5.5, 0.0, 2.0], [5.2, 3.0, 4.0], [0.0, 0.0, 1.0], [7.0, 0.0, 4.0], [10.0, 0.0, 1.0], [8.0, 0.0, 4.0]]
    env = SimpleNamespace(hidden_wires=WIRE, _spawns=spawns, goals=goals,
                          crashed=np.array([False] * 5 + [True]), cancelled=np.zeros(6, bool),
                          waiting=np.array([False, False, True, False, False, False]))
    reached = np.array([False, False, False, False, True, False])
    r = stuck_places(env, 6, reached, [False] * 6, pos)
    assert r == {'stuck': 4, 'stuck_takeoff_wire': 1, 'stuck_landing_wire': 1, 'stuck_never_left': 1,
                 'stuck_other': 1}
