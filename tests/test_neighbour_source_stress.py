"""
test_neighbour_source_stress.py
-------------------------------
Hard tests for the Remote ID neighbour source (modules/neighbour_source.py), beyond the unit tests in
test_neighbour_source.py.

  A. Invariants over hundreds of random settings and random flights: shapes, nobody knows itself,
     nothing known is NaN, nothing older than max_age, and no information from the future.
  B. Every message is the true state at the moment it is labelled with (no noise), for any delay,
     including delays that are not a whole number of control steps.
  C. Statistics: broadcasts per second at every rate, lost messages independent per receiver,
     Gauss-Markov GPS error with the right spread and correlation.
  D. Physics bounds: dead-reckoning error on a turning drone within a^2 t^2 / 2, held-message error
     within v t.
  E. Edge cases: 0 and 1 drones, the drone count changing back and forth, a range of 0, a delay longer
     than max_age, a NaN drone, huge coordinates.
  F. Repeatability: same seed = same output; make_source is repeatable without a seed in the config.
  G. Speed: 100 drones at every step, 300 drones at 1 Hz.
  H. Through the real ObservationProcessor: broadcasts every step give exactly the truth observation,
     unknown drones never fill a slot, the sensing radius uses the believed position, reset forgets.

Run: python -m pytest tests/test_neighbour_source_stress.py -q
"""
import os
import sys
import time

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.neighbour_source import RemoteIDNeighbourSource, TruthNeighbourSource, make_source  # noqa: E402
from modules.observation_processor import ObservationProcessor                                  # noqa: E402

DT = 0.032
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config_stage2_round7_eval_goalhold.yaml')


def random_flight(rng, n, steps, dt=DT):
    """n drones with smooth random accelerations: positions and velocities (steps, n, 3)."""
    p = np.zeros((steps, n, 3))
    v = np.zeros((steps, n, 3))
    p[0] = rng.uniform(-20, 20, (n, 3))
    v[0] = rng.normal(0, 1, (n, 3))
    for s in range(1, steps):
        v[s] = 0.98 * v[s - 1] + rng.normal(0, 0.3, (n, 3)) * np.sqrt(dt)
        p[s] = p[s - 1] + v[s] * dt
    return p, v


def random_settings(rng):
    return dict(rate_hz=float(rng.choice([0.2, 0.5, 1, 2, 5, 10, 31.25, 60])),
                pos_noise_m=float(rng.choice([0, 0, 0.1, 1.0])),
                pos_noise_tau_s=float(rng.choice([0, 30])),
                vel_noise_ms=float(rng.choice([0, 0.2])),
                drop_prob=float(rng.choice([0, 0.1, 0.5, 0.9])),
                latency_s=float(rng.choice([0, 0.05, 0.1, 0.33, 1.0])),
                range_m=rng.choice([None, 10.0, 30.0]),
                max_age_s=float(rng.choice([0.5, 1.5, 3.0, 10.0])),
                dead_reckoning=bool(rng.integers(2)),
                seed=int(rng.integers(1 << 30)))


# --------------------------------------------------------------------------------------------- A
def test_invariants_over_random_settings_and_flights():
    rng = np.random.default_rng(0)
    for trial in range(250):
        cfg = random_settings(rng)
        n = int(rng.integers(2, 12))
        steps = int(rng.integers(50, 250))
        P, V = random_flight(rng, n, steps)
        src = RemoteIDNeighbourSource(DT, **cfg)
        for s in range(steps):
            t_now = s * DT
            kp, kv, known = src.observe(P[s], V[s])
            assert kp.shape == (n, n, 3) and kv.shape == (n, n, 3) and known.shape == (n, n), cfg
            assert known.dtype == bool and not known.diagonal().any(), cfg
            assert np.isfinite(kp[known]).all() and np.isfinite(kv[known]).all(), cfg
            age = t_now - src.msg_t
            assert (age[known] <= cfg['max_age_s'] + 1e-9).all(), cfg
            # nothing from the future: a message describes a moment at least the delay ago
            heard = np.isfinite(src.msg_t)
            assert (src.msg_t[heard] <= t_now - cfg['latency_s'] + 1e-9).all(), cfg


def test_everyone_known_when_nothing_is_lost():
    """No loss, no range limit, max_age covering a period plus the delay: after the first period plus
    the delay every drone knows every other, every step, and its newest message is never older than one
    period plus the delay plus one step."""
    rng = np.random.default_rng(1)
    for trial in range(80):
        rate = float(rng.choice([0.5, 1, 2, 5, 10, 31.25]))
        lat = float(rng.choice([0, 0.05, 0.33, 1.0]))
        period = 1 / rate
        src = RemoteIDNeighbourSource(DT, rate_hz=rate, latency_s=lat, max_age_s=period + lat + 2 * DT,
                                      seed=trial)
        n = int(rng.integers(2, 9))
        P, V = random_flight(rng, n, int((3 * period + lat) / DT) + 5)
        for s in range(len(P)):
            _, _, known = src.observe(P[s], V[s])
            if s * DT > period + lat + DT:
                assert known[~np.eye(n, dtype=bool)].all(), (rate, lat, s)
                age = s * DT - src.msg_t[~np.eye(n, dtype=bool)]
                assert age.max() <= period + lat + DT + 1e-9, (rate, lat, s, age.max())


# --------------------------------------------------------------------------------------------- B
@pytest.mark.parametrize('lat', [0.0, 0.01, 0.032, 0.05, 0.1, 0.2, 0.333, 1.0, 2.5])
def test_message_is_the_true_state_at_its_label(lat):
    """Without noise, a message is exactly the true state at the time it is labelled with, so the age
    the drone uses for dead reckoning is the real age, whatever the delay."""
    rng = np.random.default_rng(2)
    n, steps = 5, 300
    P, V = random_flight(rng, n, steps)
    src = RemoteIDNeighbourSource(DT, rate_hz=2.0, latency_s=lat, dead_reckoning=False, max_age_s=10, seed=3)
    times = np.arange(steps) * DT
    for s in range(steps):
        kp, kv, known = src.observe(P[s], V[s])
        for i in range(n):
            for j in range(n):
                if known[i, j]:
                    k = int(np.argmin(np.abs(times - src.msg_t[i, j])))
                    assert abs(times[k] - src.msg_t[i, j]) < 1e-9, 'label is not a simulated moment'
                    assert np.allclose(kp[i, j], P[k, j]) and np.allclose(kv[i, j], V[k, j])
                    assert times[s] - src.msg_t[i, j] >= lat - 1e-9


def test_delay_is_never_rounded_down():
    """A delay of 0.05 s with 0.032 s steps can only be served by a state 0.064 s old; the label must say
    0.064, not 0.05 (otherwise dead reckoning extrapolates too little)."""
    n, steps = 2, 100
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, latency_s=0.05, dead_reckoning=True, seed=0)
    for s in range(steps):
        pos = np.array([[s * DT * 1.0, 0, 0], [5 + s * DT * 1.0, 0, 0]])
        vel = np.array([[1.0, 0, 0], [1.0, 0, 0]])
        kp, _, known = src.observe(pos, vel)
        if s > 5:
            assert known[0, 1] and np.allclose(kp[0, 1], pos[1]), (s, kp[0, 1], pos[1])


# --------------------------------------------------------------------------------------------- C
@pytest.mark.parametrize('rate', [0.25, 0.5, 1, 2, 3, 5, 10, 20, 31.25, 50])
def test_broadcasts_per_second(rate):
    """Over 100 s a receiver gets min(rate, 1/dt) * 100 fresh messages from a sender, within 1."""
    src = RemoteIDNeighbourSource(DT, rate_hz=rate, dead_reckoning=False, max_age_s=100, seed=4)
    steps = int(round(100 / DT))
    last, fresh = -np.inf, 0
    for s in range(steps):
        pos = np.array([[0.0, 0, 0], [3.0, 0, 0]])
        src.observe(pos, np.zeros((2, 3)))
        if src.msg_t[0, 1] != last:
            fresh += 1
            last = src.msg_t[0, 1]
    expected = min(rate, 1 / DT) * steps * DT
    assert abs(fresh - expected) <= 1.0 + 1e-6, (rate, fresh, expected)


def test_lost_messages_are_independent_per_receiver():
    """One sender, two receivers, 20 % loss: each hears ~80 % of broadcasts, both hear ~64 %."""
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, drop_prob=0.2, dead_reckoning=False, max_age_s=0.0, seed=5)
    a = b = both = 0
    steps = 20000
    pos = np.array([[0.0, 0, 0], [3.0, 0, 0], [-3.0, 0, 0]])
    for s in range(steps):
        _, _, known = src.observe(pos, np.zeros((3, 3)))
        a += known[1, 0]
        b += known[2, 0]
        both += known[1, 0] and known[2, 0]
    assert abs(a / steps - 0.8) < 0.015 and abs(b / steps - 0.8) < 0.015
    assert abs(both / steps - 0.64) < 0.015


def test_gauss_markov_spread_and_correlation():
    """300 drones, sigma 0.5 m, tau 20 s, 1 Hz: across drones the error has standard deviation 0.5 at
    any moment, and one drone's error from one broadcast to the next correlates by exp(-1 / 20)."""
    n, sigma, tau = 300, 0.5, 20.0
    src = RemoteIDNeighbourSource(DT, rate_hz=1.0, pos_noise_m=sigma, pos_noise_tau_s=tau,
                                  dead_reckoning=False, max_age_s=5, seed=6)
    pos = np.column_stack([np.arange(n) * 2.0, np.zeros(n), np.zeros(n)])
    snaps = []
    for s in range(int(40 / DT)):
        kp, _, known = src.observe(pos, np.zeros((n, 3)))
        if s % int(round(1 / DT)) == 0 and s * DT > 2:
            snaps.append(src.bias.copy())
    snaps = np.array(snaps)                                         # (T, n, 3)
    assert abs(snaps.std(axis=1).mean() - sigma) < 0.05 * sigma
    x, y = snaps[:-1].ravel(), snaps[1:].ravel()
    assert abs(np.corrcoef(x, y)[0, 1] - np.exp(-1 / tau)) < 0.02


def test_every_receiver_hears_the_same_noisy_message():
    rng = np.random.default_rng(7)
    src = RemoteIDNeighbourSource(DT, rate_hz=2, pos_noise_m=1.0, vel_noise_ms=0.5, dead_reckoning=False,
                                  max_age_s=10, seed=7)
    n = 6
    P, V = random_flight(rng, n, 200)
    for s in range(200):
        kp, kv, known = src.observe(P[s], V[s])
        for j in range(n):
            rows = [i for i in range(n) if known[i, j] and src.msg_t[i, j] == src.msg_t[:, j][known[:, j]].max()]
            for i in rows[1:]:
                assert np.allclose(kp[i, j], kp[rows[0], j]) and np.allclose(kv[i, j], kv[rows[0], j])


# --------------------------------------------------------------------------------------------- D
@pytest.mark.parametrize('rate', [0.5, 1.0, 2.0])
def test_dead_reckoning_error_on_a_turning_drone(rate):
    """Drone on a circle (r 5 m, 2 m/s, a = v^2/r = 0.8 m/s^2): straight-line extrapolation is off by at
    most a * age^2 / 2; holding the message is off by at most v * age."""
    r, v = 5.0, 2.0
    w = v / r
    acc = v * v / r
    dr = RemoteIDNeighbourSource(DT, rate_hz=rate, dead_reckoning=True, max_age_s=10, seed=8)
    hold = RemoteIDNeighbourSource(DT, rate_hz=rate, dead_reckoning=False, max_age_s=10, seed=8)
    worst_dr = worst_hold = 0.0
    for s in range(int(30 / DT)):
        t = s * DT
        p1 = np.array([r * np.cos(w * t), r * np.sin(w * t), 3.0])
        v1 = np.array([-v * np.sin(w * t), v * np.cos(w * t), 0.0])
        pos, vel = np.stack([np.zeros(3), p1]), np.stack([np.zeros(3), v1])
        kd, _, known = dr.observe(pos, vel)
        kh, _, _ = hold.observe(pos, vel)
        if known[0, 1]:
            age = t - dr.msg_t[0, 1]
            e_dr = np.linalg.norm(kd[0, 1] - p1)
            e_hold = np.linalg.norm(kh[0, 1] - p1)
            assert e_dr <= acc * age ** 2 / 2 + 1e-6, (age, e_dr)
            assert e_hold <= v * age + 1e-6, (age, e_hold)
            worst_dr, worst_hold = max(worst_dr, e_dr), max(worst_hold, e_hold)
    assert worst_dr < worst_hold                                     # extrapolating helps here


# --------------------------------------------------------------------------------------------- E
def test_zero_and_one_drone():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, seed=9)
    kp, kv, known = src.observe(np.zeros((0, 3)), np.zeros((0, 3)))
    assert kp.shape == (0, 0, 3) and known.shape == (0, 0)
    for _ in range(50):
        kp, kv, known = src.observe(np.zeros((1, 3)), np.zeros((1, 3)))
        assert known.shape == (1, 1) and not known.any()


def test_drone_count_changing_back_and_forth():
    rng = np.random.default_rng(10)
    src = RemoteIDNeighbourSource(DT, rate_hz=5, drop_prob=0.2, latency_s=0.1, pos_noise_m=0.3,
                                  pos_noise_tau_s=10, seed=10)
    for n in [3, 5, 2, 5, 8, 1, 4] * 3:
        P, V = random_flight(rng, n, 40)
        for s in range(40):
            kp, kv, known = src.observe(P[s], V[s])
            assert known.shape == (n, n) and not known.diagonal().any()
            assert np.isfinite(kp[known]).all()


def test_no_range_and_delay_beyond_max_age_mean_nothing_known():
    for kw in ({'range_m': 0.0}, {'latency_s': 2.0, 'max_age_s': 1.0}):
        src = RemoteIDNeighbourSource(DT, rate_hz=10, seed=11, **kw)
        for s in range(200):
            P, V = random_flight(np.random.default_rng(s), 4, 1)
            _, _, known = src.observe(P[0], V[0])
            assert not known.any(), kw


def test_a_broken_drone_does_not_poison_the_others():
    """Drone 2 reports NaN (a broken state estimate): nobody hears it (range check fails), the others are
    unaffected."""
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, range_m=100, seed=12)
    for s in range(30):
        pos = np.array([[0.0, 0, 1], [3.0, 0, 1], [np.nan, np.nan, np.nan]])
        kp, kv, known = src.observe(pos, np.zeros((3, 3)))
    assert known[0, 1] and known[1, 0]
    assert not known[0, 2] and not known[1, 2]
    assert np.isfinite(kp[0, 1]).all() and np.isfinite(kp[1, 0]).all()


def test_huge_coordinates():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, dead_reckoning=True, seed=13)
    pos = np.array([[1e6, -1e6, 50.0], [1e6 + 3, -1e6, 50.0]])
    for s in range(10):
        kp, _, known = src.observe(pos, np.zeros((2, 3)))
    assert known[0, 1] and np.allclose(kp[0, 1], pos[1])


def test_settings_are_checked():
    for kw in ({'rate_hz': 0}, {'rate_hz': -1}, {'drop_prob': -0.1}, {'drop_prob': 1.0}):
        with pytest.raises(ValueError):
            RemoteIDNeighbourSource(DT, **kw)
    with pytest.raises(ValueError):
        RemoteIDNeighbourSource(0.0)
    with pytest.raises(TypeError):
        make_source({'observation': {'neighbour_source': {'kind': 'remote_id', 'rate': 1}}, 'environment': {}})


# --------------------------------------------------------------------------------------------- F
def test_same_seed_same_output_everything_on():
    rng = np.random.default_rng(14)
    P, V = random_flight(rng, 7, 400)
    kw = dict(rate_hz=1, pos_noise_m=0.5, pos_noise_tau_s=20, vel_noise_ms=0.2, drop_prob=0.3,
              latency_s=0.2, range_m=25, seed=99)
    a, b, c = (RemoteIDNeighbourSource(DT, **kw), RemoteIDNeighbourSource(DT, **kw),
               RemoteIDNeighbourSource(DT, **{**kw, 'seed': 100}))
    differs = False
    for s in range(400):
        ra, rb, rc = a.observe(P[s], V[s]), b.observe(P[s], V[s]), c.observe(P[s], V[s])
        assert all(np.array_equal(x, y) for x, y in zip(ra, rb))
        differs |= not np.array_equal(ra[2], rc[2])
    assert differs


def test_make_source_is_repeatable_without_a_seed():
    """An evaluation config usually gives no seed; two runs of the same config must still match."""
    cfg = {'observation': {'neighbour_source': {'kind': 'remote_id', 'rate_hz': 1, 'drop_prob': 0.3,
                                                'pos_noise_m': 0.3}},
           'environment': {'control_timestep': DT}}
    rng = np.random.default_rng(15)
    P, V = random_flight(rng, 5, 200)
    a, b = make_source(cfg), make_source(cfg)
    for s in range(200):
        assert all(np.array_equal(x, y) for x, y in zip(a.observe(P[s], V[s]), b.observe(P[s], V[s])))


# --------------------------------------------------------------------------------------------- G
def test_speed():
    rng = np.random.default_rng(16)
    P, V = random_flight(rng, 100, 300)
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, drop_prob=0.1, pos_noise_m=0.1, seed=16)
    t0 = time.perf_counter()
    for s in range(300):
        src.observe(P[s], V[s])
    every_step_100 = (time.perf_counter() - t0) / 300
    P, V = random_flight(rng, 300, 300)
    src = RemoteIDNeighbourSource(DT, rate_hz=1, drop_prob=0.1, pos_noise_m=0.1, seed=16)
    t0 = time.perf_counter()
    for s in range(300):
        src.observe(P[s], V[s])
    one_hz_300 = (time.perf_counter() - t0) / 300
    assert every_step_100 < 0.02, every_step_100                  # well under one 32 ms control step
    assert one_hz_300 < 0.02, one_hz_300


# --------------------------------------------------------------------------------------------- H
def processor(**ns):
    cfg = yaml.safe_load(open(CONFIG, encoding='utf-8'))
    obs = dict(cfg['observation'])
    if ns:
        obs['neighbour_source'] = ns
    return ObservationProcessor({**cfg, 'observation': obs}, torch.device('cpu'))


def test_processor_every_step_broadcast_equals_truth():
    """Bit for bit, over long flights, with the simulator's float32 states: any rounding difference
    grows over a flight and changes its outcome (seen in the sweep before the fix)."""
    truth = processor()
    rid = processor(kind='remote_id', rate_hz=1 / DT, dead_reckoning=False, seed=0)
    assert rid.neighbour_source.shared is False
    rng = np.random.default_rng(17)
    for n in (2, 5, 9, 20):
        P, V = random_flight(rng, n, 1500)
        P, V = (P * 0.15).astype(np.float32), (V * 0.3).astype(np.float32)   # lab scale, float32 like the sim
        truth.reset_history(); rid.reset_history()
        for s in range(1500):
            a = truth._build_neighbor_states(P[s], V[s])
            b = rid._build_neighbor_states(P[s], V[s])
            assert np.array_equal(a[1], b[1]), (n, s)
            assert np.array_equal(a[0], b[0]), (n, s)


def test_output_keeps_the_input_precision():
    for dtype in (np.float32, np.float64):
        src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, dead_reckoning=False, seed=0)
        pos = np.array([[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]], dtype=dtype)
        for _ in range(3):
            kp, kv, _ = src.observe(pos, pos)
        assert kp.dtype == dtype and kv.dtype == dtype and np.array_equal(kp[0, 1], pos[1])


def test_processor_never_fills_a_slot_with_an_unknown_drone():
    rid = processor(kind='remote_id', rate_hz=1, drop_prob=0.5, max_age_s=1.5, seed=1)
    K = rid.k_neighbors_max
    rng = np.random.default_rng(18)
    n = 12
    P, V = random_flight(rng, n, 300)
    P, V = P * 0.15, V * 0.3
    for s in range(300):
        ns, mask = rid._build_neighbor_states(P[s], V[s])
        src = rid.neighbour_source
        age = s * DT - src.msg_t
        known = np.isfinite(age) & (age <= 1.5 + 1e-9)
        np.fill_diagonal(known, False)
        for i in range(n):
            kp = src.msg_pos[i] + (src.msg_vel[i] * np.where(known[i], age[i], 0)[:, None])
            d = np.linalg.norm(kp - P[s, i], axis=1)
            visible = known[i] & (d <= (rid.sensing_radius if rid.sensing_radius is not None else np.inf))
            assert (~mask[i]).sum() == min(K, visible.sum()), (s, i)
            assert np.all(ns[i][mask[i]] == 0)


def test_processor_sensing_radius_uses_the_believed_position():
    rid = processor(kind='remote_id', rate_hz=1 / DT, latency_s=1.0, dead_reckoning=False, seed=2)
    if rid.sensing_radius is None:
        rid.sensing_radius = 2.0
    R = rid.sensing_radius
    # drone 1 flies away from drone 0 at 1 m/s; with a 1 s delay drone 0 believes it is 1 m closer
    for s in range(200):
        t = s * DT
        x1 = 0.5 * R + 1.0 * t
        pos = np.array([[0.0, 0, 2], [x1, 0, 2]], dtype=np.float32)
        vel = np.array([[0.0, 0, 0], [1.0, 0, 0]], dtype=np.float32)
        _, mask = rid._build_neighbor_states(pos, vel)
        believed = x1 - 1.0 - DT                                    # delay rounded up to whole steps
        if t > 1.2 and abs(x1 - R) < 0.5:                           # truly out of range, believed inside
            if believed < R - 0.05:
                assert not mask[0, 0], (t, x1, believed)
        if t > 1.2 and believed > R + 0.05:
            assert mask[0, 0], (t, x1, believed)


def test_processor_reset_forgets_everything():
    rid = processor(kind='remote_id', rate_hz=1, seed=3)
    rng = np.random.default_rng(19)
    P, V = random_flight(rng, 6, 80)
    P, V = P * 0.1, V * 0.3
    for s in range(80):
        _, mask = rid._build_neighbor_states(P[s], V[s])
    assert (~mask).sum() > 0
    rid.reset_history()
    _, mask = rid._build_neighbor_states(P[0], V[0])
    assert (~mask).sum() <= 6                                       # only first broadcasts falling in step 0
