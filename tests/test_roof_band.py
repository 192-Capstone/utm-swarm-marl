"""
A band over the roofs (scripts/eval_layered.py --roof-z): the Planner may also book one high layer, routed around only
the buildings that reach into it, and counts leaving the preferred layer in open layers (layer_penalty_by 'open');
the high-flight settings (cruise_z_bias, land_step_m, altitude_cap) act only on the drones booked high
(schedule.high_from_m), the others fly exactly as without them.
"""
import os
import sys

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from envs.swarm_env import SwarmEnv  # noqa: E402
from modules.observation_processor import ObservationProcessor  # noqa: E402
from utm.strategic_planner import FlightPlan, Settings, StrategicPlanner  # noqa: E402

CONFIG = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config_stage2_round7_teacher.yaml')
B = ((-80.0, 80.0), (-30.0, 30.0))
WALL = [{'type': 'box', 'center': [0.0, 0.0], 'half': [74.0, 2.0], 'height': 12.0}]   # a 12 m row, gaps at the ends
ROOF = Settings(n_layers=7, layers_open=(0, 1, 6), layer_penalty_by='open')           # layer 6: 13-15 m


def test_open_layer_steps():
    sky = StrategicPlanner([], B, settings=ROOF)
    assert [sky._layer_steps(k, 0) for k in (0, 1, 6)] == [0, 1, 2]
    assert StrategicPlanner([], B, settings=Settings(n_layers=7, layers_open=(0, 1, 6)))._layer_steps(6, 0) == 6
    with pytest.raises(ValueError):
        StrategicPlanner([], B, settings=Settings(layer_penalty_by='open layers'))


def test_a_long_way_round_goes_over_the_roofs_a_short_trip_stays_low():
    sky = StrategicPlanner(WALL, B, settings=ROOF)
    over = sky.submit(FlightPlan('a', (0.0, -10.0), (0.0, 10.0)))               # round the row: ~155 m
    assert over.status == 'approved' and over.layer == 6
    assert max(abs(x) for x, _, _ in over.waypoints) < 1.0                       # straight over it
    short = sky.submit(FlightPlan('b', (-20.0, -10.0), (-10.0, -20.0)))         # nothing in the way
    assert short.status == 'approved' and short.layer in (0, 1)


def test_without_the_band_it_goes_round():
    sky = StrategicPlanner(WALL, B, settings=Settings())
    d = sky.submit(FlightPlan('a', (0.0, -10.0), (0.0, 10.0)))
    assert d.status == 'approved' and d.layer in (0, 1) and max(abs(x) for x, _, _ in d.waypoints) > 70.0


# ------------------------------------------------------------------ the drones
def make_env(**sched):
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    cfg.pop('scenario_mix', None)
    cfg['environment'].update(n_agents=2, collision_physics=False, crash_mode='remove')
    cfg['environment'].pop('sensor_noise', None)
    cfg.setdefault('obstacles', {})['enabled'] = False
    cfg.setdefault('observation', {})['altitude_cap'] = 3.5
    cfg['environment']['schedule'] = {'enabled': True, **sched}
    cfg['environment']['route_follow'] = {'enabled': True}
    env = SwarmEnv(cfg, device=torch.device('cpu'))
    spawns = {'drone_0': [-8.0, 0.0, 1.0], 'drone_1': [-8.0, 6.0, 1.0]}
    goals = {'drone_0': [8.0, 0.0, 1.0], 'drone_1': [8.0, 6.0, 1.0]}
    routes = {'drone_0': [(-8.0, 0.0, 1.0), (-8.0, 0.0, 4.0), (8.0, 0.0, 4.0), (8.0, 0.0, 1.0)],      # low
              'drone_1': [(-8.0, 6.0, 1.0), (-8.0, 6.0, 14.0), (8.0, 6.0, 14.0), (8.0, 6.0, 1.0)]}   # high
    env.start_episode(spawns, goals, obstacles=[], routes=routes)
    return env


@pytest.mark.parametrize('high_from', [None, 5.0])
def test_high_flight_settings_only_for_the_drones_booked_high(high_from):
    env = make_env(cruise_z_bias=0.9, **({} if high_from is None else {'high_from_m': high_from}))
    env.step({'drone_0': [0.0] * 4, 'drone_1': [0.0] * 4})
    low, high = (float(env.adapter.goals[k][2]) for k in ('drone_0', 'drone_1'))
    assert high == pytest.approx(14.9)                                   # climbing: aims 0.9 m higher
    assert low == pytest.approx(4.9 if high_from is None else 4.0)       # the low drone: only without high_from_m
    rows = env.obs_processor.altitude_cap_rows
    assert rows is None if high_from is None else list(rows) == [False, True]
    env.close()


def test_altitude_cap_only_on_the_rows_given():
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    proc = ObservationProcessor({**cfg, 'observation': {**cfg['observation'], 'altitude_cap': 3.5}},
                                torch.device('cpu'))
    raw = np.zeros((2, 13), dtype=np.float32)
    raw[:, 2] = [4.0, 14.0]
    raw[:, 12] = 1.0
    prox = np.zeros((2, 14), dtype=np.float32)
    every = proc._fixed_scale(raw, prox)[:, 2] * proc.position_scale[2]
    proc.altitude_cap_rows = np.array([False, True])
    some = proc._fixed_scale(raw, prox)[:, 2] * proc.position_scale[2]
    assert every == pytest.approx([3.5, 3.5]) and some == pytest.approx([4.0, 3.5])


def test_eval_roof_bands_like_the_demo():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    import types
    import eval_layered as ev
    s = ev.planner_settings(types.SimpleNamespace(separation=None, roof_z=[14.0, 16.0]))
    assert (s.n_layers, s.layers_open, s.layer_penalty_by) == (8, (0, 1, 6, 7), 'open')
    sky = StrategicPlanner([], B, settings=s)
    assert [sky.layer_z(k) for k in s.layers_open] == [2.0, 4.0, 14.0, 16.0]
    assert ev.planner_settings(types.SimpleNamespace(separation=None, roof_z=None)).layers_open is None
