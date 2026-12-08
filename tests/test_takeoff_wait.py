"""
schedule.takeoff_wait_clear_m (envs/swarm_env.py, off by default): at its departure time a drone stays on its pad
while another flying drone is low over that pad, and takes off the first step it is clear. Also: every crash records
what it hit and where (crash_kind, crash_pos), and eval_layered.crash_places sorts the crashes into pad / building /
air.

Both drones share one pad; drone_0 is on it from the start, drone_1 is due a moment later. Drones are moved with
adapter.place (teleport, still) so each state is set exactly.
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
PAD = [0.0, 0.0, 1.0]
SPAWNS = {'drone_0': PAD, 'drone_1': PAD}
GOALS = {'drone_0': [10.0, 0.0, 1.0], 'drone_1': [0.0, 10.0, 1.0]}
ROUTES = {'drone_0': [(0.0, 0.0, 1.0), (0.0, 0.0, 4.0), (10.0, 0.0, 4.0), (10.0, 0.0, 1.0)],
          'drone_1': [(0.0, 0.0, 1.0), (0.0, 0.0, 4.0), (0.0, 10.0, 4.0), (0.0, 10.0, 1.0)]}
ZERO = {'drone_0': [0.0] * 4, 'drone_1': [0.0] * 4}


def make_env(**sched):
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    cfg.pop('scenario_mix', None)
    cfg['environment'].update(n_agents=2, collision_physics=False, crash_mode='remove')
    cfg['environment'].pop('sensor_noise', None)
    cfg.setdefault('obstacles', {})['enabled'] = False
    cfg['environment']['schedule'] = {'enabled': True, **sched}
    cfg['environment']['route_follow'] = {'enabled': True}
    env = SwarmEnv(cfg, device=torch.device('cpu'))
    env.start_episode(SPAWNS, GOALS, obstacles=[], routes=ROUTES, departures={'drone_0': 0.0, 'drone_1': 0.01})
    return env


def test_a_drone_waits_on_its_pad_while_another_is_low_over_it_then_takes_off():
    env = make_env(takeoff_wait_clear_m=1.5)
    env.adapter.place(0, [0.3, 0.0, 1.5])            # drone_0 still climbing out of the pad
    env.step(ZERO)
    assert env.waiting[1] and env.takeoff_held[1]    # due, but held on the ground
    assert not env.crashed.any()
    env.adapter.place(0, [0.3, 0.0, 4.0])            # at cruise over the pad: not low any more
    env.step(ZERO)
    assert not env.waiting[1]                        # took off
    assert not env.crashed.any()
    env.close()


def test_off_by_default_it_takes_off_onto_the_busy_pad_and_the_crash_is_recorded():
    env = make_env()
    env.adapter.place(0, [0.05, 0.0, 1.0])           # drone_0 still on the pad
    env.step(ZERO)
    assert env.crashed.all()                         # placed onto it: both crash
    assert env.crash_kind == ['drone', 'drone']
    assert np.hypot(*env.crash_pos[1][:2]) < 0.2 and env.crash_pos[1][2] < 2.0   # at the pad, not where it is parked
    assert not env.takeoff_held.any()
    env.close()


def test_crash_places_sorts_pad_building_and_air():
    from eval_layered import crash_places
    env = SimpleNamespace(
        crashed=np.array([True, True, True, True, False]),
        crash_kind=['drone', 'obstacle', 'drone', 'drone', None],
        crash_pos=np.array([[0.5, 0.0, 1.5],          # by its take-off pad, low: pad
                            [5.0, 0.0, 4.0],          # building on the way
                            [5.0, 0.0, 4.0],          # another drone on the way: air
                            [10.2, 0.0, 4.0],         # over its landing pad but at cruise: air
                            [np.nan] * 3]),
        _cruise={f'drone_{i}': 4.0 for i in range(5)},
        _spawns=np.zeros((5, 3)),
        goals=np.tile([10.0, 0.0, 1.0], (5, 1)))
    assert crash_places(env, 5, None) == {'crashed_pad': 1, 'crashed_building': 1, 'crashed_air': 2}
    assert crash_places(env, 1, None) == {'crashed_pad': 1, 'crashed_building': 0, 'crashed_air': 0}   # flights only


def test_pad_wait_max_s_a_drone_held_on_its_pad_takes_off_after_waiting_that_long():
    env = make_env(takeoff_wait_clear_m=1.5, pad_wait_max_s=0.2)
    held = 0
    for _ in range(30):
        env.adapter.place(0, [1.2, 0.0, 2.0])        # drone_0 stalled low beside the pad (it never clears)
        env.step(ZERO)
        if not env.waiting[1]:
            break
        held += 1
    assert not env.waiting[1] and env.pad_wait_gave_up[1]     # went anyway
    assert 0.2 / env.control_dt - 2 <= held <= 0.2 / env.control_dt + 2   # after about pad_wait_max_s, not at once
    assert not env.crashed.any()
    env.close()


def test_pad_wait_max_s_bad_value_is_refused():
    import pytest
    with pytest.raises(ValueError):
        make_env(takeoff_wait_clear_m=1.5, pad_wait_max_s=0.0)
