"""
test_fused_source.py
--------------------
FusedNeighbourSource (modules/neighbour_source.py): Remote ID plus the drone's own cameras, and
optional padding of Remote ID neighbours.

  A. Without a camera and padding it is exactly the Remote ID source (same seed, same answers).
  B. A perfect camera (no noise, no delay, always detects, alpha 1) puts every drone in range exactly
     where it is; drones out of range keep their Remote ID answer; a drone never "sees" itself.
  C. With Remote ID off (remote_id False) the camera alone finds the drones, and only within its range.
  D. Buildings in the way (attach(blocked)) hide every drone from the camera.
  E. A 120 deg camera sees only ahead of the drone's motion; 360 sees all round.
  F. Padding moves a Remote ID neighbour closer along the line of sight by pad_m + pad_per_s * age,
     never closer than min_gap_m, and never moves a camera track.
  G. Bad settings are refused (oracle, share, negative padding).
  H. Through the real ObservationProcessor (make_source), episode after episode, with float32 states.

Run with:
    python -m pytest tests/test_fused_source.py -q
"""

import os
import sys

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from modules.neighbour_source import FusedNeighbourSource, RemoteIDNeighbourSource, make_source  # noqa: E402
from modules.observation_processor import ObservationProcessor                                    # noqa: E402

DT = 0.032
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config_stage2_round7_eval_goalhold.yaml')
PERFECT = {'sigma_m': 0.0, 'latency_steps': 0, 'p_near': 1.0, 'p_far': 1.0, 'confirm_hits': 1, 'alpha': 1.0,
           'beta': 1.0, 'occlusion': False, 'coast_s': 0.0}
WORST = {'rate_hz': 1, 'pos_noise_m': 0.3, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.1, 'drop_prob': 0.3,
         'latency_s': 0.3}


def flight(rng, n, steps, spread=6.0):
    p = np.zeros((steps, n, 3))
    v = np.zeros((steps, n, 3))
    p[0] = rng.uniform(-spread, spread, (n, 3))
    v[0] = rng.normal(0, 0.5, (n, 3))
    for s in range(1, steps):
        v[s] = 0.98 * v[s - 1] + rng.normal(0, 0.3, (n, 3)) * np.sqrt(DT)
        p[s] = p[s - 1] + v[s] * DT
    return p, v


# ---------------------------------------------------------------------------------------------- A
def test_without_camera_or_padding_it_is_remote_id():
    rng = np.random.default_rng(0)
    P, V = flight(rng, 6, 400)
    fused = FusedNeighbourSource(DT, remote_id=WORST, seed=3)
    rid = RemoteIDNeighbourSource(DT, **WORST, seed=3)
    for s in range(400):
        a, b = fused.observe(P[s], V[s]), rid.observe(P[s], V[s])
        for x, y in zip(a, b):
            assert np.array_equal(x, y), s


# ---------------------------------------------------------------------------------------------- B
def test_perfect_camera_in_range_is_exact_and_out_of_range_is_remote_id():
    rng = np.random.default_rng(1)
    P, V = flight(rng, 7, 300, spread=10.0)
    fused = FusedNeighbourSource(DT, remote_id=WORST, camera={**PERFECT, 'range_m': 6.0}, seed=5)
    rid = RemoteIDNeighbourSource(DT, **WORST, seed=5)
    eye = np.eye(7, dtype=bool)
    in_range_seen = out_seen = 0
    for s in range(300):
        kp, kv, known = fused.observe(P[s], V[s])
        rp, rv, rk = rid.observe(P[s], V[s])
        assert not known[eye].any()
        d = np.linalg.norm(P[s][None] - P[s][:, None], axis=2)
        near = (d <= 6.0) & ~eye
        assert known[near].all()
        assert np.allclose(kp[near], np.broadcast_to(P[s][None], kp.shape)[near], atol=1e-12)
        far = ~near & ~eye
        assert np.array_equal(known[far], rk[far])
        assert np.array_equal(kp[far & rk], rp[far & rk])
        in_range_seen += near.sum()
        out_seen += (far & rk).sum()
    assert in_range_seen > 0 and out_seen > 0
    assert fused.from_camera == in_range_seen


# ---------------------------------------------------------------------------------------------- C
def test_camera_alone_finds_drones_within_its_range():
    rng = np.random.default_rng(2)
    P, V = flight(rng, 5, 200, spread=8.0)
    fused = FusedNeighbourSource(DT, remote_id=False, camera={**PERFECT, 'range_m': 5.0})
    for s in range(200):
        _, _, known = fused.observe(P[s], V[s])
        d = np.linalg.norm(P[s][None] - P[s][:, None], axis=2)
        assert np.array_equal(known, (d <= 5.0) & ~np.eye(5, dtype=bool))


# ---------------------------------------------------------------------------------------------- D
def test_buildings_hide_drones_from_the_camera():
    P = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0]])
    V = np.zeros_like(P)
    fused = FusedNeighbourSource(DT, remote_id=False, camera={**PERFECT, 'occlusion': True})
    fused.attach(blocked=lambda a, b: np.ones(len(a), dtype=bool))
    for _ in range(20):
        _, _, known = fused.observe(P, V)
        assert not known.any()
    fused.reset()
    fused.attach(blocked=lambda a, b: np.zeros(len(a), dtype=bool))
    _, _, known = fused.observe(P, V)
    assert known[0, 1] and known[1, 0]


# ---------------------------------------------------------------------------------------------- E
def test_field_of_view():
    # drone 0 flies +x; drone 1 ahead, drone 2 behind; both still
    P = np.array([[0.0, 0.0, 2.0], [3.0, 0.0, 2.0], [-3.0, 0.0, 2.0]])
    V = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    narrow = FusedNeighbourSource(DT, remote_id=False, camera={**PERFECT, 'fov_deg': 120})
    wide = FusedNeighbourSource(DT, remote_id=False, camera=dict(PERFECT))
    for _ in range(5):
        _, _, kn = narrow.observe(P, V)
        _, _, kw = wide.observe(P, V)
    assert kn[0, 1] and not kn[0, 2]
    assert kw[0, 1] and kw[0, 2]


# ---------------------------------------------------------------------------------------------- F
def test_padding_moves_remote_id_neighbours_closer_by_the_expected_error():
    rng = np.random.default_rng(4)
    P, V = flight(rng, 6, 300)
    pad_m, pad_per_s, gap = 0.3, 0.2, 0.05
    fused = FusedNeighbourSource(DT, remote_id=WORST, pad_m=pad_m, pad_per_s=pad_per_s, min_gap_m=gap, seed=7)
    rid = RemoteIDNeighbourSource(DT, **WORST, seed=7)
    checked = 0
    for s in range(300):
        kp, kv, known = fused.observe(P[s], V[s])
        rp, rv, rk = rid.observe(P[s], V[s])
        assert np.array_equal(known, rk) and np.array_equal(kv, rv)
        age = (rid.t - rid.dt) - rid.msg_t
        for i, j in zip(*np.nonzero(rk)):
            d0 = np.linalg.norm(rp[i, j] - P[s][i])
            d1 = np.linalg.norm(kp[i, j] - P[s][i])
            want = max(d0 - (pad_m + pad_per_s * age[i, j]), min(d0, gap))
            assert d1 == pytest.approx(want, abs=1e-9)
            if d0 > 1e-6:                                       # same direction from the observer
                u0 = (rp[i, j] - P[s][i]) / d0
                u1 = (kp[i, j] - P[s][i]) / max(d1, 1e-12)
                assert np.allclose(u0, u1, atol=1e-6)
            checked += 1
    assert checked > 100


def test_padding_never_moves_a_camera_track():
    rng = np.random.default_rng(6)
    P, V = flight(rng, 5, 200, spread=4.0)
    fused = FusedNeighbourSource(DT, remote_id=WORST, camera={**PERFECT, 'range_m': 100.0}, pad_m=1.0, pad_per_s=1.0)
    for s in range(200):
        kp, _, known = fused.observe(P[s], V[s])
        off = ~np.eye(5, dtype=bool)
        assert known[off].all()
        assert np.allclose(kp[off], np.broadcast_to(P[s][None], kp.shape)[off], atol=1e-12)


# ---------------------------------------------------------------------------------------------- G
def test_bad_settings_refused():
    with pytest.raises(ValueError, match='oracle'):
        FusedNeighbourSource(DT, camera={'mode': 'oracle'})
    with pytest.raises(ValueError, match='share'):
        FusedNeighbourSource(DT, camera={'share': True})
    with pytest.raises(ValueError):
        FusedNeighbourSource(DT, pad_m=-0.1)
    with pytest.raises(ValueError, match='unknown'):
        FusedNeighbourSource(DT, camera={'rnage_m': 5})
    with pytest.raises(TypeError):
        FusedNeighbourSource(DT, remote_id={'rate': 1})


# ---------------------------------------------------------------------------------------------- H
def processor(**ns):
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    return ObservationProcessor({**cfg, 'observation': {**cfg['observation'], 'neighbour_source': ns}},
                                torch.device('cpu'))


def test_through_the_observation_processor():
    proc = processor(kind='fused', remote_id=WORST, camera={})
    src = proc.neighbour_source
    assert isinstance(src, FusedNeighbourSource) and src.shared is False
    assert isinstance(make_source({'environment': {}, 'observation': {'neighbour_source': {'kind': 'fused'}}}),
                      FusedNeighbourSource)
    rng = np.random.default_rng(8)
    for episode in range(3):
        P, V = flight(rng, 8, 300, spread=5.0)
        P, V = P.astype(np.float32), V.astype(np.float32)
        proc.reset_history()
        for s in range(300):
            states, mask = proc._build_neighbor_states(P[s], V[s])
            assert states.dtype == np.float32 and np.isfinite(states).all()
            assert (~mask).sum() > 0 or s < 50
    assert src.from_camera > 0 and src.answers >= src.from_camera
