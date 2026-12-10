"""
test_eval_layered_paper.py
--------------------------
The paper experiments' additions:
  A. Silent drones (RemoteIDNeighbourSource silent=...): nobody ever hears them over Remote ID, everything
     else is exactly the run without them (the same random draws, so the runs stay paired); a camera
     (FusedNeighbourSource) still sees them.
  B. scripts/eval_layered.py: ORCA / MVP pilots built with their tuned blocks; --silent-intruders marks the
     intruders (not emergencies) silent in the right place of the config; the test seeds need --final-test.
     Depot traffic (--demand hubs), one take-off per pad at a time without the Planner (--pad-gap), how
     long E1 may hold a flight (--max-delay); capacity_sweep passes them on.
  C. A short real flight with the ORCA pilot (PyBullet, E1 plans).
Run: python -m pytest tests/test_eval_layered_paper.py -q
"""
import os
import sys
import types

import numpy as np
import pytest
import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import eval_layered as ev                                                        # noqa: E402
from modules.neighbour_source import FusedNeighbourSource, RemoteIDNeighbourSource  # noqa: E402

DT = 0.032
CONFIG = os.path.join(ROOT, 'configs', 'config_stage2_round7_eval_goalhold.yaml')
WORST = {'rate_hz': 1, 'pos_noise_m': 0.3, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.1, 'drop_prob': 0.3,
         'latency_s': 0.3}


def flight(rng, n, steps, spread=4.0):
    p = np.zeros((steps, n, 3))
    v = np.zeros((steps, n, 3))
    p[0] = rng.uniform(-spread, spread, (n, 3))
    v[0] = rng.normal(0, 0.5, (n, 3))
    for s in range(1, steps):
        v[s] = 0.98 * v[s - 1] + rng.normal(0, 0.3, (n, 3)) * np.sqrt(DT)
        p[s] = p[s - 1] + v[s] * DT
    return p, v


# ---------------------------------------------------------------------------------------------- A
def test_silent_drones_are_never_heard_and_the_rest_is_unchanged():
    P, V = flight(np.random.default_rng(0), 6, 400)
    loud = RemoteIDNeighbourSource(DT, **WORST, seed=4)
    quiet = RemoteIDNeighbourSource(DT, **WORST, seed=4, silent=[2, 5, 99])      # 99: no such drone, ignored
    heard_before = 0
    for s in range(400):
        lp, lv, lk = loud.observe(P[s], V[s])
        qp, qv, qk = quiet.observe(P[s], V[s])
        assert not qk[:, [2, 5]].any()
        heard_before += int(lk[:, [2, 5]].sum())
        rest = np.ones(6, bool)
        rest[[2, 5]] = False
        assert np.array_equal(qk[:, rest], lk[:, rest])
        assert np.array_equal(qp[:, rest], lp[:, rest]) and np.array_equal(qv[:, rest], lv[:, rest])
    assert heard_before > 0                                                     # they would have been heard


def test_a_camera_still_sees_a_silent_drone():
    P = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
    V = np.zeros_like(P)
    cam = {'sigma_m': 0.0, 'latency_steps': 0, 'p_near': 1.0, 'p_far': 1.0, 'confirm_hits': 1, 'occlusion': False}
    src = FusedNeighbourSource(DT, remote_id={'rate_hz': 31.25, 'silent': [1]}, camera=cam)
    for _ in range(5):
        _, _, known = src.observe(P, V)
    assert known[0, 1] and known[1, 0]
    no_cam = FusedNeighbourSource(DT, remote_id={'rate_hz': 31.25, 'silent': [1]})
    for _ in range(5):
        _, _, known = no_cam.observe(P, V)
    assert not known[0, 1] and known[1, 0]


def test_silent_indices_must_be_valid():
    with pytest.raises(ValueError):
        RemoteIDNeighbourSource(DT, silent=[-1])


# ---------------------------------------------------------------------------------------------- B
def base_cfg():
    with open(CONFIG, encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_classical_pilots_use_their_tuned_blocks(tmp_path):
    args = types.SimpleNamespace(orca_config=os.path.join(ROOT, ev.ORCA_CONFIG), mvp_config=None)
    orca = ev.classical_pilot(base_cfg(), args, 'orca')
    assert (orca.time_horizon, orca.time_horizon_obst, orca.radius, orca.obstacle_radius) == (4, 2, 0.35, 0.45)
    from baselines.mvp import DEFAULTS
    mvp = ev.classical_pilot(base_cfg(), args, 'mvp')
    assert mvp.rpz == DEFAULTS['rpz'] and mvp.lookahead == DEFAULTS['lookahead']
    p = tmp_path / 'mvp.yaml'
    p.write_text('mvp:\n  rpz: 0.7\n  lookahead: 4\n')
    mvp = ev.classical_pilot(base_cfg(), types.SimpleNamespace(orca_config=None, mvp_config=str(p)), 'mvp')
    assert mvp.rpz == 0.7 and mvp.lookahead == 4.0
    p.write_text('other: 1\n')
    with pytest.raises(ValueError, match="no 'mvp' block"):
        ev.classical_pilot(base_cfg(), types.SimpleNamespace(orca_config=None, mvp_config=str(p)), 'mvp')


class Built(Exception):
    pass


def captured_cfg(monkeypatch, ns, extra):
    """The config fly() hands to SwarmEnv, with the run stopped there."""
    def fake_env(cfg, device=None):
        raise Built(cfg)
    monkeypatch.setattr(ev, 'SwarmEnv', fake_env)
    cfg = base_cfg()
    cfg['observation']['neighbour_source'] = ns
    args = types.SimpleNamespace(simulator='pybullet', silent_intruders=True, extra_time=0.0)
    flights = [{'id': 'f0', 'start': (0.0, 0.0), 'goal': (5.0, 0.0), 'e1': (0.0, [(0, 0, 0.5), (5, 0, 2.0)])}]
    sky = types.SimpleNamespace(s=types.SimpleNamespace(max_delay=60.0))
    with pytest.raises(Built) as e:
        ev.fly(cfg, args, [], sky, flights, extra, [0.0], [1.0], 'e1', 'learned', 20)
    assert 'silent' not in str(cfg['observation']['neighbour_source'])         # the caller's config is untouched
    return e.value.args[0]['observation']['neighbour_source']


def intruder(k, emergency=False):
    x = {'id': f'intruder_{k}', 'start': (0.0, 5.0), 'goal': (5.0, 5.0), 't': 1.0,
         'route': [(0, 5, 0.5), (5, 5, 2.0)]}
    return x | ({'emergency': True, 'operator': 'hospital'} if emergency else {})


def test_silent_intruders_in_the_config(monkeypatch):
    ns = captured_cfg(monkeypatch, {'kind': 'remote_id', 'rate_hz': 1}, [intruder(0), intruder(1)])
    assert ns['silent'] == [1, 2]
    ns = captured_cfg(monkeypatch, {'kind': 'fused', 'remote_id': {'rate_hz': 1}, 'camera': {}},
                      [intruder(0), intruder(1, emergency=True), intruder(2)])
    assert ns['remote_id']['silent'] == [1, 3] and 'silent' not in ns          # the emergency still broadcasts


def cli(monkeypatch, tmp_path, *extra):
    seen = []
    res = {'flights': 3, 'intruders': 0, 'arrived': 3, 'crashed': 0, 'crashed_all': 0, 'pairs_below_1.4': 0,
           'pairs_below_1.4_with_intruder': 0, 'min_separation_m': None, 'zone_entries': 0, 'zone_seconds': 0.0,
           'emergencies': [], 'cancelled': 0, 'returned': 0, 'replans': [], 'e3': {'alerts': 0},
           'close_pair_warning_s': [], 'close_pair_high_warning_s': [], 'high_alerts': 0, 'high_alerts_followed': 0,
           'alerts_followed_by_close_pass': 0}
    monkeypatch.setattr(ev, 'fly', lambda *a, **k: seen.append(a[9]) or res)
    monkeypatch.setattr(sys, 'argv', ['x', '--config', CONFIG, '--checkpoint', 'none', '--flights', '3',
                                      '--modes', 'e1', '--out', str(tmp_path / 'o.json'), *extra])
    ev.main()
    return seen


def test_cli_test_seeds_need_final_test(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli(monkeypatch, tmp_path, '--seeds', '15', '--pilots', 'simple')
    assert cli(monkeypatch, tmp_path, '--seeds', '15', '--pilots', 'simple', '--final-test') == ['simple']
    assert 'FINAL TEST RUN' in capsys.readouterr().out


def test_cli_trace_hands_fly_a_flight_log_and_saves_it(monkeypatch, tmp_path):
    from utm.flight_log import FlightLog
    recs = []
    monkeypatch.setattr(FlightLog, 'save', lambda self, path: recs.append((type(self).__name__, path)))
    seen = cli(monkeypatch, tmp_path, '--seeds', '20', '--pilots', 'simple', '--trace', str(tmp_path / 't.json'))
    assert seen == ['simple'] and recs == [('FlightLog', str(tmp_path / 't.json'))]
    recs.clear()
    cli(monkeypatch, tmp_path, '--seeds', '20', '--pilots', 'simple')
    assert recs == []                             # no --trace: nothing recorded or saved


def test_cli_pilots_and_silent_needs_broadcasts(monkeypatch, tmp_path):
    assert cli(monkeypatch, tmp_path, '--seeds', '20', '--pilots', 'orca', 'mvp', 'learned') == ['orca', 'mvp', 'learned']
    with pytest.raises(SystemExit):
        cli(monkeypatch, tmp_path, '--seeds', '20', '--pilots', 'learned', '--silent-intruders')


def test_refused_flights_are_built_as_no_e1_would_fly_them():
    sky = types.SimpleNamespace(s=types.SimpleNamespace(start_z=0.5), layer_z=lambda l: 2.0 + l,
                                route=lambda a, b, l: None if b == (9.0, 9.0) else [a, b],
                                profile=lambda r, l: (None, 10.0))
    fp = lambda i, g: types.SimpleNamespace(id=f'f{i}', start=(0.0, 0.0), goal=g, layer=1, t_earliest=3.0)
    reqs = [fp(0, (5.0, 0.0)), fp(1, (5.0, 5.0)), fp(2, (9.0, 9.0))]
    dec = [types.SimpleNamespace(status=s) for s in ('approved', 'rejected', 'rejected')]
    out = ev.refused_flights(sky, reqs, dec)
    assert [f['id'] for f in out] == ['f1']                                     # f2 has no route at all
    t, route = out[0]['no_e1']
    assert t == 3.0 and route == [(0.0, 0.0, 0.5), (0.0, 0.0, 3.0), (5.0, 5.0, 3.0), (5.0, 5.0, 0.5)]
    assert out[0]['arrival']['no_e1'] == 13.0 and 'e1' not in out[0]


def test_cli_no_e1_all_flies_the_refused_flights_without_the_planner_only(monkeypatch, tmp_path):
    seen = []
    extra = {'id': 'refused_0', 'start': (0.0, 0.0), 'goal': (1.0, 0.0), 'no_e1': (0.0, []), 'arrival': {'no_e1': 1.0}}
    monkeypatch.setattr(ev, 'refused_flights', lambda sky, reqs, dec: [extra])
    res = {'flights': 3, 'intruders': 0, 'arrived': 3, 'crashed': 0, 'crashed_all': 0, 'pairs_below_1.4': 0,
           'pairs_below_1.4_with_intruder': 0, 'min_separation_m': None, 'zone_entries': 0, 'zone_seconds': 0.0,
           'emergencies': [], 'cancelled': 0, 'returned': 0, 'replans': [], 'e3': {'alerts': 0},
           'close_pair_warning_s': [], 'close_pair_high_warning_s': [], 'high_alerts': 0, 'high_alerts_followed': 0,
           'alerts_followed_by_close_pass': 0}
    monkeypatch.setattr(ev, 'fly', lambda *a, **k: seen.append((a[8], [f['id'] for f in a[4]], len(a[6]))) or res)
    base = ['x', '--config', CONFIG, '--checkpoint', 'none', '--flights', '3', '--seeds', '20', '--pilots', 'learned',
            '--modes', 'no_e1', 'e1', '--out', str(tmp_path / 'o.json')]
    monkeypatch.setattr(sys, 'argv', base)
    ev.main()
    before = list(seen)
    seen.clear()
    monkeypatch.setattr(sys, 'argv', base + ['--no-e1-all'])
    ev.main()
    (m0, ids0, n0), (m1, ids1, n1) = seen
    assert m0 == 'no_e1' and ids0[-1] == 'refused_0' and n0 == len(ids0)     # late/slow drawn for it too
    assert m1 == 'e1' and (m1, ids1, n1) == before[1]                         # the Planner runs are unchanged
    assert ids0[:-1] == before[0][1]                                          # the approved flights are the same


def test_pad_spacing_launches_one_drone_per_pad_at_a_time():
    def f(i, x, t):
        return {'id': f'f{i}', 'start': (x, 0.0), 'no_e1': (t, ['w']), 'arrival': {'no_e1': t + 10.0}}
    fl = [f(0, 0.0, 0.0), f(1, 0.0, 1.0), f(2, 0.0, 20.0), f(3, 3.0, 0.5), f(4, 0.0, 2.0)]
    assert ev.pad_spacing(fl, 5.0) == 2
    assert [x['no_e1'][0] for x in fl] == [0.0, 5.0, 20.0, 0.5, 10.0]       # the other pad's flight keeps its time
    assert fl[1]['arrival']['no_e1'] == 15.0 and fl[1]['no_e1'][1] == ['w']    # the route is unchanged
    assert ev.pad_spacing(fl, 5.0) == 0                                       # already spaced


def hub_args(**kw):
    return types.SimpleNamespace(**({'hubs': 3, 'pads_per_hub': 4, 'drops': 60, 'hub_share': 0.8} | kw))


def test_hub_requests_leave_from_and_return_to_the_depots():
    from preview_route import load_map
    from utm.strategic_planner import StrategicPlanner
    layout, bounds = load_map(types.SimpleNamespace(map='city', level='medium', seed=20))
    sky = StrategicPlanner(layout, bounds)
    reqs, rep = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args())
    assert len(rep['depot_pads']) == 3 and all(2 <= k <= 4 for k in rep['depot_pads'])   # the city fits 2-4
    assert rep['pads_placed']['drop'] > 45
    assert 40 <= len(reqs) <= 80                                               # Poisson around 60
    assert all(0.0 <= r.t_earliest < 60.0 for r in reqs)
    assert [r.t_earliest for r in reqs] == sorted(r.t_earliest for r in reqs)
    from collections import Counter
    use = Counter(p for r in reqs for p in (r.start, r.goal))
    depots = {p for p, _ in use.most_common(sum(rep['depot_pads']))}           # the depots' pads, the busiest
    assert all((r.start in depots) != (r.goal in depots) for r in reqs)        # every flight: one end at a depot
    out = sum(r.start in depots for r in reqs) / len(reqs)
    assert 0.6 < out < 0.95                                                    # hub_share 0.8 go out, the rest back
    again, _ = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args())
    assert [(r.start, r.goal, r.t_earliest) for r in again] == [(r.start, r.goal, r.t_earliest) for r in reqs]
    same, _ = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args(pad_clearance=None))   # None: the default
    assert [(r.start, r.goal) for r in same] == [(r.start, r.goal) for r in reqs]
    _, wide = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args(pad_clearance=2.0))   # --pad-clearance 2
    assert wide['pad_clearance_min'] >= 2.0 > rep['pad_clearance_min']
    same2, _ = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args(open_pads=False, drop_sep=6.0))
    assert [(r.start, r.goal) for r in same2] == [(r.start, r.goal) for r in reqs]      # --open-pads off: as before
    _, opn = ev.hub_requests(20, layout, bounds, sky, 60, 60.0, hub_args(open_pads=True, drop_sep=6.0, drops=20))
    assert opn['pads_placed']['drop'] == 20 and opn['pad_clearance_min'] >= rep['pad_clearance_min']


def test_cli_hubs_max_delay_and_pad_gap(monkeypatch, tmp_path):
    import json
    seen, real = [], ev.hub_requests
    monkeypatch.setattr(ev, 'hub_requests', lambda *a: real(*a[:4], 12, *a[5:]))   # a few flights only
    res = {'flights': 1, 'intruders': 0, 'arrived': 1, 'crashed': 0, 'crashed_all': 0, 'pairs_below_1.4': 0,
           'pairs_below_1.4_with_intruder': 0, 'min_separation_m': None, 'zone_entries': 0, 'zone_seconds': 0.0,
           'emergencies': [], 'cancelled': 0, 'returned': 0, 'replans': [], 'e3': {'alerts': 0},
           'close_pair_warning_s': [], 'close_pair_high_warning_s': [], 'high_alerts': 0, 'high_alerts_followed': 0,
           'alerts_followed_by_close_pass': 0}
    monkeypatch.setattr(ev, 'fly', lambda *a, **k: seen.append((a[3].s.max_delay, a[4], a[8])) or res)
    out = tmp_path / 'o.json'
    monkeypatch.setattr(sys, 'argv', ['x', '--config', CONFIG, '--checkpoint', 'none', '--flights', '40', '--seeds',
                                      '20', '--pilots', 'learned', '--modes', 'no_e1', 'e1', '--demand', 'hubs',
                                      '--max-delay', '180', '--out', str(out)])
    ev.main()
    (md0, fl, m0), (md1, _, m1) = seen
    assert (md0, md1, m0, m1) == (180.0, 180.0, 'no_e1', 'e1')
    last = {}
    for f in sorted(fl, key=lambda f: f['no_e1'][0]):                          # default gap 5 s with hubs
        k = tuple(f['start'])
        assert f['no_e1'][0] >= last.get(k, -1e9) + 5.0 - 1e-9
        last[k] = f['no_e1'][0]
    row = json.load(open(out, encoding='utf-8'))['trials'][0]
    assert len(row['demand']['depot_pads']) == 3 and row['delay_mean'] is not None
    assert row['requested'] == row['demand']['kept'] and 'pads_moved' in row


def test_capacity_sweep_passes_the_demand_options_on(monkeypatch, tmp_path):
    import capacity_sweep as cs
    cmds = []
    monkeypatch.setattr(cs.subprocess, 'call', lambda cmd, **k: cmds.append(cmd) or 0)
    monkeypatch.setattr(cs, 'summarise', lambda *a: None)
    monkeypatch.setattr(sys, 'argv', ['x', '--name', 'h', '--maps', 'city', '--flights', '40', '--root', str(tmp_path),
                                      '--checkpoint', CONFIG, '--demand', 'hubs', '--max-delay', '180', '--hubs', '2'])
    cs.main()
    (cmd,) = cmds
    i = cmd.index
    assert cmd[i('--demand') + 1] == 'hubs' and cmd[i('--max-delay') + 1] == '180.0' and cmd[i('--hubs') + 1] == '2'
    assert '--pads-per-hub' not in cmd and '--pad-gap' not in cmd               # eval_layered's defaults


def test_remote_id_sweep_flies_the_classical_pilots(monkeypatch, tmp_path):
    import remote_id_sweep as rs
    cmds = []
    monkeypatch.setattr(rs.subprocess, 'call', lambda cmd, **k: cmds.append(cmd) or 0)
    monkeypatch.setattr(rs, 'summarise', lambda *a: None)
    argv = ['x', '--name', 'r', '--root', str(tmp_path), '--groups', 'standard', '--tests', 'headon',
            '--conditions', 'net2']
    monkeypatch.setattr(sys, 'argv', argv + ['--policy', 'orca', '--config', ev.ORCA_CONFIG])
    rs.main()
    (cmd,) = cmds
    assert cmd[cmd.index('--policy') + 1] == 'orca' and '--checkpoint' not in cmd
    assert cmd[cmd.index('--config') + 1] == ev.ORCA_CONFIG
    assert os.path.basename(cmd[cmd.index('--out-dir') + 1]).startswith('orca_headon_net2')
    assert cmd[cmd.index('--neighbour-set') + 1].startswith('rate_hz=')     # the same Remote ID as the policy's
    cmds.clear()
    monkeypatch.setattr(sys, 'argv', argv)
    rs.main()
    assert cmds[0][cmds[0].index('--policy') + 1] == 'mappo' and '--checkpoint' in cmds[0]
    monkeypatch.setattr(sys, 'argv', ['x', '--name', 'r', '--root', str(tmp_path), '--conditions', 'blind',
                                      '--policy', 'mvp'])
    with pytest.raises(SystemExit):
        rs.main()


# ---------------------------------------------------------------------------------------------- C
def test_short_real_flight_with_the_orca_pilot():
    from eval_e1_flown import plans
    from preview_route import load_map
    from preview_strategic import random_requests
    from utm.strategic_planner import StrategicPlanner
    cfg = base_cfg()
    cfg.pop('scenario_mix', None)
    cfg['environment']['collision_physics'] = False
    cfg.setdefault('obstacles', {})['enabled'] = False
    args = types.SimpleNamespace(map='city', level='medium', seed=20, simulator='pybullet', telemetry=None,
                                 risk='booking', horizon=20.0, checkpoint=None, extra_time=0.0,
                                 orca_config=os.path.join(ROOT, ev.ORCA_CONFIG), mvp_config=None)
    layout, bounds = load_map(args)
    sky = StrategicPlanner(layout, bounds)
    _, flights = plans(sky, random_requests(np.random.RandomState(20), sky, 3, window=10.0))
    r = ev.fly(cfg, args, layout, sky, flights, [], [0.0] * len(flights), [1.0] * len(flights), 'e1', 'orca', 20)
    assert r['flights'] == len(flights) and r['arrived'] + r['crashed'] <= len(flights)
    assert r['arrived'] >= 1


def test_a_real_flight_records_how_far_each_drone_strays_from_its_booking():
    from eval_e1_flown import plans
    from preview_route import load_map
    from preview_strategic import random_requests
    from utm.strategic_planner import StrategicPlanner
    cfg = base_cfg()
    cfg.pop('scenario_mix', None)
    cfg['environment']['collision_physics'] = False
    cfg.setdefault('obstacles', {})['enabled'] = False
    args = types.SimpleNamespace(map='city', level='medium', seed=20, simulator='pybullet', telemetry=None,
                                 risk='booking', horizon=20.0, checkpoint=None, extra_time=0.0)
    layout, bounds = load_map(args)
    sky = StrategicPlanner(layout, bounds)
    _, flights = plans(sky, random_requests(np.random.RandomState(20), sky, 3, window=10.0))
    slow = [1.0] * len(flights)
    slow[0] = 0.6                                  # one drone flies at 60% speed: it must come out late
    r = ev.fly(cfg, args, layout, sky, flights, [], [0.0] * len(flights), slow, 'e1', 'simple', 20)
    c = r['conformance']
    assert set(c['flights']) == {f['id'] for f in flights}
    tag = {fid: f['tag'] for fid, f in c['flights'].items()}
    assert tag[flights[0]['id']] == 'disrupted' and sum(t == 'clean' for t in tag.values()) == len(flights) - 1
    slowpoke = c['flights'][flights[0]['id']]
    assert slowpoke['max_late_s'] > 5.0
    assert all(f['max_late_s'] < slowpoke['max_late_s'] for fid, f in c['flights'].items() if f['tag'] == 'clean')
    assert c['by_tag']['clean']['xy_m']['p50'] < sky.s.radius     # the simple pilot follows its route


def test_classical_speed_sets_the_cruise_speed_of_orca_and_mvp():
    args = types.SimpleNamespace(orca_config=os.path.join(ROOT, ev.ORCA_CONFIG), mvp_config=None, classical_speed=1.5)
    orca = ev.classical_pilot(base_cfg(), args, 'orca')
    mvp = ev.classical_pilot(base_cfg(), args, 'mvp')
    assert orca.pref_speed == 1.5 and mvp.pref_speed == 1.5
    assert orca.time_horizon == 4                                 # the tuned block is kept
    args.classical_speed = None
    assert ev.classical_pilot(base_cfg(), args, 'orca').pref_speed == 2.0


def test_cli_cruise_speed_books_the_same_requests_at_another_speed(monkeypatch, tmp_path, capsys):
    res = {'flights': 1, 'intruders': 0, 'arrived': 1, 'crashed': 0, 'crashed_all': 0, 'pairs_below_1.4': 0,
           'pairs_below_1.4_with_intruder': 0, 'min_separation_m': None, 'zone_entries': 0, 'zone_seconds': 0.0,
           'emergencies': [], 'cancelled': 0, 'returned': 0, 'replans': [], 'e3': {'alerts': 0},
           'close_pair_warning_s': [], 'close_pair_high_warning_s': [], 'high_alerts': 0, 'high_alerts_followed': 0,
           'alerts_followed_by_close_pass': 0}
    seen = []
    monkeypatch.setattr(ev, 'fly', lambda *a, **k: seen.append((a[3].s.v_cruise, a[4])) or res)

    def run(*extra):
        seen.clear()
        monkeypatch.setattr(sys, 'argv', ['x', '--config', CONFIG, '--checkpoint', 'none', '--flights', '6',
                                          '--seeds', '20', '--pilots', 'learned', '--modes', 'e1',
                                          '--out', str(tmp_path / 'o.json'), *extra])
        ev.main()
        (v, fl), = seen
        return v, {f['id']: f for f in fl}

    v0, slow = run()
    v1, fast = run('--cruise-speed', '2.0')
    assert (v0, v1) == (1.5, 2.0)
    assert set(slow) == set(fast) and all(slow[k]['start'] == fast[k]['start'] for k in slow)   # same requests
    k = next(k for k in slow if slow[k]['arrival']['e1'] is not None and fast[k]['arrival']['e1'] is not None)
    assert fast[k]['arrival']['e1'] - fast[k]['e1'][0] < slow[k]['arrival']['e1'] - slow[k]['e1'][0]   # booked shorter
    for bad in (('--cruise-speed', '2.5'), ('--classical-speed', '0')):
        with pytest.raises(SystemExit):
            run(*bad)
        assert 'must be in (0, 2]' in capsys.readouterr().err


def test_cli_separation_widens_the_booking_radius_and_the_planner_holds_more(monkeypatch, tmp_path, capsys):
    res = {'flights': 1, 'intruders': 0, 'arrived': 1, 'crashed': 0, 'crashed_all': 0, 'pairs_below_1.4': 0,
           'pairs_below_1.4_with_intruder': 0, 'min_separation_m': None, 'zone_entries': 0, 'zone_seconds': 0.0,
           'emergencies': [], 'cancelled': 0, 'returned': 0, 'replans': [], 'e3': {'alerts': 0},
           'close_pair_warning_s': [], 'close_pair_high_warning_s': [], 'high_alerts': 0, 'high_alerts_followed': 0,
           'alerts_followed_by_close_pass': 0}
    seen = []
    monkeypatch.setattr(ev, 'fly', lambda *a, **k: seen.append((a[3].s.radius, a[4])) or res)

    def run(*extra):
        seen.clear()
        monkeypatch.setattr(sys, 'argv', ['x', '--config', CONFIG, '--checkpoint', 'none', '--flights', '12',
                                          '--window', '20', '--seeds', '20', '--pilots', 'learned', '--modes', 'e1',
                                          '--out', str(tmp_path / 'o.json'), *extra])
        ev.main()
        (r, fl), = seen
        return r, {f['id']: f for f in fl}

    r0, near = run()
    r1, same = run('--separation', '2')
    r2, far = run('--separation', '6')
    assert r0 == r1 == pytest.approx(2.1) and r2 == pytest.approx(4.1)        # 6 / 2 + the 1.1 m tracking margin
    assert near.keys() == same.keys() and all(near[k]['e1'] == same[k]['e1'] for k in near)   # 2 m = the default
    both = near.keys() & far.keys()          # the same requests; wider bookings clash more, so the Planner
    t_near = sum(near[k]['e1'][0] for k in both)       # refuses some and holds the rest longer
    t_far = sum(far[k]['e1'][0] for k in both)
    assert len(far) <= len(near) and t_far >= t_near and (len(far) < len(near) or t_far > t_near)
    for bad in ('0', '-1'):
        with pytest.raises(SystemExit):
            run('--separation', bad)
        assert '--separation must be positive' in capsys.readouterr().err


def test_route_margin_widens_the_planners_wall_margin():
    from envs.scenario_manager import DRONE_RADIUS
    base = ev.planner_settings(types.SimpleNamespace())
    wide = ev.planner_settings(types.SimpleNamespace(route_margin=1.1))
    assert base.inflate == pytest.approx(DRONE_RADIUS + 0.35) and wide.inflate == pytest.approx(DRONE_RADIUS + 1.1)


def test_200m_crops_load_inside_their_bounds():
    from preview_route import load_map
    from envs.downtown import _corners
    for m, n_min in (('osm-ecity200', 50), ('osm-chickpet200', 200)):
        layout, bounds = load_map(types.SimpleNamespace(map=m, level='medium', seed=30))
        assert bounds == ((-100, 100), (-100, 100)) and len(layout) >= n_min
        assert all(np.abs(_corners(ob)).max() <= 100.0 + 1e-6 for ob in layout)          # clipped to the crop
        assert max(ob['height'] for ob in layout) > 15.0                                  # varied (assumed) heights
