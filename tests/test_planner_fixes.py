"""
Tests for the Planner fixes (--planner-fixes): any free pad of a depot (StrategicPlanner.submit_best) and asking
again instead of refusing (scripts/eval_layered.py plans_fixed). Off, the Planner decides exactly as before.
"""
import dataclasses
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from utm.strategic_planner import FlightPlan, Settings, StrategicPlanner   # noqa: E402

OPEN = ([], ((-40.0, 40.0), (-40.0, 40.0)))
A, B, GOAL = (-20.0, 0.0), (-20.0, 8.0), (20.0, 0.0)          # two pads of one depot, 8 m apart


def sky(**kw):
    return StrategicPlanner(*OPEN, settings=Settings(**kw))


def test_one_pair_is_just_submit():
    s1, s2 = sky(), sky()
    fp = FlightPlan('f0', A, GOAL)
    d, q = s1.submit_best(fp)
    e = s2.submit(fp)
    assert q is fp and (d.status, d.t_dep, d.layer, d.waypoints) == (e.status, e.t_dep, e.layer, e.waypoints)


def test_a_busy_pad_sends_the_flight_from_the_free_one():
    far, other = (-20.0, -12.0), (20.0, -12.0)                    # a depot pad 12 m away, off f0's way
    def booked():
        s = sky(n_layers=1)
        s.submit(FlightPlan('f0', A, GOAL))
        return s
    plain = booked().submit(FlightPlan('f1', A, other))            # the same pad: must wait for f0 to leave it
    s = booked()
    d, q = s.submit_best(FlightPlan('f1', A, other), starts=[far])
    assert plain.status == 'approved' and plain.delay > 0
    assert d.status == 'approved' and q.start == far and d.delay == 0.0 and d.arrival < plain.arrival
    assert s.plans['f1'].start == far and 'f1' in s.current        # booked here, with its pad


def test_own_pad_wins_a_tie():
    s = sky()
    d, q = s.submit_best(FlightPlan('f0', A, GOAL), starts=[B, A])
    assert q.start == A


def test_no_pair_fits_gives_the_own_refusal():
    s = sky(n_layers=1, max_delay=0.0)
    s.submit(FlightPlan('f0', A, GOAL))
    s.submit(FlightPlan('f1', B, GOAL))
    d, q = s.submit_best(FlightPlan('f2', A, GOAL), starts=[B])
    assert d.status == 'rejected' and q.start == A and 'f2' not in s.current


def requests(n=12, seed=3):
    rng = np.random.RandomState(seed)
    return [FlightPlan(f'f{k}', A if k % 2 else B, GOAL, t_earliest=float(rng.uniform(0, 20))) for k in range(n)]


def test_plans_fixed_without_fixes_matches_plans():
    from eval_e1_flown import plans
    from eval_layered import plans_fixed
    reqs = sorted(requests(), key=lambda fp: fp.t_earliest)
    d1, f1 = plans(sky(n_layers=2, max_delay=20.0), reqs)
    d2, f2, asked = plans_fixed(sky(n_layers=2, max_delay=20.0), reqs, [])
    assert [(a.status, a.t_dep, a.waypoints) for a in d1] == [(b.status, b.t_dep, b.waypoints) for b in d2]
    assert [f['e1'] for f in f1] == [f['e1'] for f in f2] and asked == reqs


def test_queue_serves_what_was_refused_and_counts_the_wait_from_the_first_ask():
    from eval_e1_flown import plans
    from eval_layered import plans_fixed
    reqs = sorted(requests(), key=lambda fp: fp.t_earliest)
    d1, f1 = plans(sky(n_layers=1, max_delay=5.0), reqs)
    d2, f2, asked = plans_fixed(sky(n_layers=1, max_delay=5.0), reqs, ['queue'])
    assert len(f1) < len(reqs) and len(f2) == len(reqs)
    late = [f for f in f2 if f['retries'] > 0]
    assert late and all(f['delay'] > 5.0 for f in late)
    assert all(q.t_earliest == fp.t_earliest for q, fp in zip(asked, reqs))


def test_pad_fix_moves_flights_to_the_depots_other_pad():
    from eval_layered import plans_fixed
    reqs = sorted(requests(), key=lambda fp: fp.t_earliest)
    _, plain, _ = plans_fixed(sky(n_layers=1, max_delay=60.0), reqs, [])
    _, fixed, _ = plans_fixed(sky(n_layers=1, max_delay=60.0), reqs, ['pad'], depots=[[A, B]])
    assert np.mean([f['delay'] for f in fixed]) <= np.mean([f['delay'] for f in plain])
    assert any(tuple(f['start']) != tuple(fp.start) for f, fp in zip(fixed, reqs))


def test_federated_providers_with_the_fixes_decide_as_the_central_planner():
    from eval_layered import plans_fixed
    from utm.federation import FederatedUTM
    reqs = sorted(requests(16), key=lambda fp: fp.t_earliest)
    fixes, depots = ['pad', 'queue'], [[A, B]]
    d1, f1, q1 = plans_fixed(sky(n_layers=1, max_delay=5.0), reqs, fixes, depots)
    fed = FederatedUTM(*OPEN, n_providers=3, settings=Settings(n_layers=1, max_delay=5.0))
    d2, f2, q2 = plans_fixed(fed, reqs, fixes, depots)
    assert [(a.status, a.t_dep, a.layer, a.waypoints) for a in d1] == [(b.status, b.t_dep, b.layer, b.waypoints)
                                                                        for b in d2]
    assert [(q.start, q.goal) for q in q1] == [(q.start, q.goal) for q in q2]
    assert any(f['retries'] for f in f2) and any(q.start != fp.start for q, fp in zip(q2, reqs))   # both fixes at work
    for name, p in fed.planners.items():          # the trial pads left nothing behind: each holds its own flights only
        mine = {fid for fid, o in fed.dir.owner.items() if o == name}
        assert {o for rows in dict.values(p.ledger) for _, _, o in rows} <= mine
        assert set(p.current) <= mine and set(dict.keys(p.plans)) <= mine


def test_planner_fixes_are_allowed_with_fed(monkeypatch, capsys):
    import eval_layered as ev
    monkeypatch.setattr(sys, 'argv', ['eval_layered.py', '--config', 'x.yaml', '--checkpoint', 'x.pth',
                                      '--modes', 'e1', 'fed', '--planner-fixes', 'pad'])
    with pytest.raises((SystemExit, FileNotFoundError)):
        ev.main()                                 # gets past the checks (no config file here)
    assert 'not federated' not in capsys.readouterr().err


def test_prof_fix_books_the_scenario_climb_and_descent():
    import argparse
    from eval_layered import PROFILE, planner_settings
    plain = planner_settings(argparse.Namespace(planner_fixes=None))
    fixed = planner_settings(argparse.Namespace(planner_fixes=['prof']))
    for k, v in PROFILE.items():
        assert getattr(fixed, k) == v
    assert any(getattr(plain, k) != v for k, v in PROFILE.items())    # the fix changes what is booked


def test_pad_queue_turns_on_the_queue_and_the_stall_hold():
    import argparse
    from eval_layered import PAD_QUEUE_M, PAD_QUEUE_STALL_M, apply_pad_queue
    args, cfg = argparse.Namespace(), {'goal_hold': {'enabled': True}}
    apply_pad_queue(args, cfg)
    assert args.pad_queue_m == PAD_QUEUE_M
    assert cfg['goal_hold'] == {'enabled': True, 'stall_dist': PAD_QUEUE_STALL_M}


def test_bird_block_is_a_valid_birds_config_with_the_guard_only_when_asked():
    from envs import birds as birds_mod
    from eval_layered import bird_block
    off = birds_mod.validate_block(bird_block(6, False, 15, ((-40, 40), (-30, 30))))
    on = birds_mod.validate_block(bird_block(6, True, 15, ((-40, 40), (-30, 30))))
    assert off['count'] == on['count'] == 6 and off['seed'] == 15
    assert off['detector'] is not None and on['detector'] is not None     # same sensing either way
    assert off['guard'] is None and on['guard'] is not None


def test_bird_guard_needs_birds(monkeypatch, capsys):
    import eval_layered as ev
    cfg = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config_stage2_round7_eval_goalhold.yaml')
    monkeypatch.setattr(sys, 'argv', ['eval_layered.py', '--config', cfg, '--checkpoint', 'x.pth',
                                      '--modes', 'e1', '--bird-guard'])
    with pytest.raises(SystemExit):
        ev.main()
    assert '--bird-guard needs --birds' in capsys.readouterr().err
