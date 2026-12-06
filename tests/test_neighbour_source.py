"""Tests for modules/neighbour_source.py: the truth source and the Remote ID broadcast source."""
import numpy as np
import pytest

from modules.neighbour_source import RemoteIDNeighbourSource, TruthNeighbourSource, make_source

DT = 0.032


def line(n=3, t=0.0, speed=1.0):
    """n drones 10 m apart on the x axis, all flying +x at `speed`, at time t."""
    pos = np.array([[10.0 * k + speed * t, 0.0, 5.0] for k in range(n)])
    vel = np.tile([speed, 0.0, 0.0], (n, 1))
    return pos, vel


def run(src, steps, n=3, speed=1.0):
    out = None
    for s in range(steps):
        out = src.observe(*line(n, s * DT, speed))
    return out


def test_truth_source_is_exact():
    pos, vel = line()
    kp, kv, known = TruthNeighbourSource().observe(pos, vel)
    assert np.array_equal(kp[0], pos) and np.array_equal(kv[2], vel)
    assert not known.diagonal().any() and known[0, 1] and known[2, 0]


def test_every_step_with_no_degradation_matches_truth():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, dead_reckoning=False, seed=0)
    for s in range(20):
        pos, vel = line(t=s * DT)
        kp, kv, known = src.observe(pos, vel)
        tp, tv, tk = TruthNeighbourSource().observe(pos, vel)
        assert np.array_equal(known, tk)
        assert np.allclose(kp[known], tp[tk]) and np.allclose(kv[known], tv[tk])


def test_nothing_known_before_the_first_broadcast_then_everyone_within_a_period():
    src = RemoteIDNeighbourSource(DT, rate_hz=1.0, seed=1)
    _, _, known = src.observe(*line())
    assert known.sum() <= 4                     # at most the drones whose first broadcast fell in step 0
    _, _, known = run(src, int(1.0 / DT) + 2)
    assert known.sum() == 6                     # 3 drones, each knows the 2 others


def test_one_hertz_messages_are_held_and_dead_reckoning_moves_them():
    held = RemoteIDNeighbourSource(DT, rate_hz=1.0, dead_reckoning=False, seed=2)
    moved = RemoteIDNeighbourSource(DT, rate_hz=1.0, dead_reckoning=True, seed=2)
    steps = int(1.5 / DT)
    hp, _, hk = run(held, steps)
    mp, _, mk = run(moved, steps)
    true_pos, _ = line(t=(steps - 1) * DT)
    err_held = np.abs(hp[0, 1, 0] - true_pos[1, 0])
    err_moved = np.abs(mp[0, 1, 0] - true_pos[1, 0])
    assert hk[0, 1] and mk[0, 1]
    assert err_held > 0.05                     # a held message lags the drone (up to 1 s x 1 m/s)
    assert err_moved < 1e-6                    # constant velocity: extrapolation is exact
    # between two broadcasts a held message does not change
    a = held.observe(*line(t=steps * DT))[0][0, 1].copy()
    b = held.observe(*line(t=(steps + 1) * DT))[0][0, 1].copy()
    assert np.array_equal(a, b) or np.abs(b - a).max() > 0.5   # same, unless a new one just arrived


def test_messages_older_than_max_age_are_forgotten():
    src = RemoteIDNeighbourSource(DT, rate_hz=1.0, max_age_s=0.5, seed=3)
    seen_unknown = False
    for s in range(int(3 / DT)):
        _, _, known = src.observe(*line(t=s * DT))
        if s * DT > 1.2 and not known[0, 1]:
            seen_unknown = True                # in each 1 s period, ~0.5 s with nothing fresh enough
    assert seen_unknown


def test_lost_messages_rate():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, drop_prob=0.3, dead_reckoning=False, max_age_s=0.0, seed=4)
    fresh = []
    for s in range(400):
        _, _, known = src.observe(*line(n=4, t=s * DT))
        fresh.append(known[~np.eye(4, dtype=bool)].mean())
    assert abs(np.mean(fresh[5:]) - 0.7) < 0.05


def test_out_of_range_drones_are_not_heard():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, range_m=15.0, seed=5)
    _, _, known = run(src, 5)                  # drones at 0, 10, 20 m
    assert known[0, 1] and known[1, 2] and not known[0, 2] and not known[2, 0]


def test_gps_noise_size_and_same_error_for_every_receiver():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, pos_noise_m=1.0, dead_reckoning=False, seed=6)
    errs = []
    for s in range(600):
        pos, vel = line(n=3, t=s * DT, speed=0.0)
        kp, _, known = src.observe(pos, vel)
        assert np.allclose(kp[0, 2], kp[1, 2])  # one broadcast, one error, heard by both
        errs.append(kp[0, 2] - pos[2])
    assert abs(np.std(np.array(errs)) - 1.0) < 0.1


def test_gauss_markov_noise_drifts_slowly():
    white = RemoteIDNeighbourSource(DT, rate_hz=10, pos_noise_m=1.0, seed=7, dead_reckoning=False)
    slow = RemoteIDNeighbourSource(DT, rate_hz=10, pos_noise_m=1.0, pos_noise_tau_s=30.0, seed=7, dead_reckoning=False)

    def jumps(src):
        prev, d = None, []
        for s in range(int(20 / DT)):
            pos, vel = line(n=2, t=s * DT, speed=0.0)
            e = src.observe(pos, vel)[0][0, 1] - pos[1]
            if prev is not None and not np.array_equal(e, prev):
                d.append(np.linalg.norm(e - prev))
            prev = e
        return np.mean(d)
    assert jumps(slow) < 0.4 * jumps(white)


def test_delay_reports_an_earlier_state():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, latency_s=0.32, dead_reckoning=False, seed=8)
    steps = 40
    kp, _, _ = run(src, steps, speed=1.0)
    true_now, _ = line(t=(steps - 1) * DT)
    lag = true_now[1, 0] - kp[0, 1, 0]
    assert abs(lag - 0.32) < DT + 1e-6


def test_reset_forgets_and_seed_repeats():
    a = RemoteIDNeighbourSource(DT, rate_hz=1.0, pos_noise_m=1.0, drop_prob=0.2, seed=9)
    b = RemoteIDNeighbourSource(DT, rate_hz=1.0, pos_noise_m=1.0, drop_prob=0.2, seed=9)
    ra, rb = run(a, 60), run(b, 60)
    assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[2], rb[2])
    a.reset()
    _, _, known = a.observe(*line())
    assert known.sum() <= 4


def test_drone_count_change_restarts():
    src = RemoteIDNeighbourSource(DT, rate_hz=1 / DT, seed=10)
    run(src, 3, n=3)
    kp, kv, known = src.observe(*line(n=5))
    assert kp.shape == (5, 5, 3) and known.shape == (5, 5)


def test_make_source():
    assert isinstance(make_source({'observation': {}, 'environment': {}}), TruthNeighbourSource)
    src = make_source({'observation': {'neighbour_source': {'kind': 'remote_id', 'rate_hz': 1.0, 'seed': 1}},
                       'environment': {'control_timestep': 0.05}})
    assert isinstance(src, RemoteIDNeighbourSource) and src.dt == 0.05 and src.period == 1.0
    with pytest.raises(ValueError):
        make_source({'observation': {'neighbour_source': {'kind': 'radar'}}, 'environment': {}})
    with pytest.raises(ValueError):
        RemoteIDNeighbourSource(DT, drop_prob=1.0)


def hover(n=3):
    """n drones 10 m apart, at rest: where an episode starts them."""
    pos = np.array([[10.0 * k, 0.0, 5.0] for k in range(n)])
    return pos, np.zeros((n, 3))


def test_warm_start_knows_everyone_from_the_first_step_even_with_a_delay():
    for lat in (0.0, 2.0):
        cold = RemoteIDNeighbourSource(DT, rate_hz=1.0, latency_s=lat, max_age_s=5.0, seed=3)
        warm = RemoteIDNeighbourSource(DT, rate_hz=1.0, latency_s=lat, max_age_s=5.0, seed=3, warm_start=True)
        pos, vel = hover()
        _, _, ck = cold.observe(pos, vel)
        kp, kv, wk = warm.observe(pos, vel)
        assert ck.sum() <= 4 if lat == 0 else ck.sum() == 0
        assert wk.sum() == 6 and not wk.diagonal().any()
        assert np.allclose(kp[0, 1], pos[1]) and np.allclose(kv[0, 1], 0.0)


def take_off(n, s):
    """At rest on the start line for step 0, then flying +x at 1 m/s (pos = start + t)."""
    t = s * DT
    pos, _ = hover(n)
    if s == 0:
        return pos, np.zeros((n, 3))
    return pos + [t, 0.0, 0.0], np.tile([1.0, 0.0, 0.0], (n, 1))


def test_warm_start_delayed_messages_carry_the_start_state_until_real_ones_arrive():
    warm = RemoteIDNeighbourSource(DT, rate_hz=1.0, latency_s=2.0, max_age_s=5.0, seed=4, warm_start=True)
    start, _ = hover()
    for s in range(int(1.9 / DT)):
        kp, kv, known = warm.observe(*take_off(3, s))
        assert known[0, 1]                         # never deaf
        assert abs(kp[0, 1, 0] - start[1, 0]) < 1e-9 and np.allclose(kv[0, 1], 0.0)   # the start state, 2 s old
    for s in range(int(1.9 / DT), int(4.5 / DT)):
        kp, _, known = warm.observe(*take_off(3, s))
    true_now, _ = take_off(3, int(4.5 / DT) - 1)
    assert known[0, 1] and abs(kp[0, 1, 0] - true_now[1, 0]) < 1e-6   # real messages now, dead reckoned


def test_warm_start_respects_silent_drones_and_off_keeps_the_old_behaviour():
    warm = RemoteIDNeighbourSource(DT, rate_hz=1.0, seed=5, warm_start=True, silent=[2])
    _, _, known = warm.observe(*hover())
    assert not known[:, 2].any() and known[0, 1] and known[2, 0]
    a = RemoteIDNeighbourSource(DT, rate_hz=1.0, latency_s=0.2, seed=6)
    b = RemoteIDNeighbourSource(DT, rate_hz=1.0, latency_s=0.2, seed=6, warm_start=False)
    for s in range(60):
        pa, va, ka = a.observe(*line(t=s * DT))
        pb, vb, kb = b.observe(*line(t=s * DT))
        assert np.array_equal(ka, kb) and np.array_equal(pa, pb)
