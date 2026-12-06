"""Remote ID sweep: how the avoidance policy does when it learns about other drones from broadcasts
(modules/neighbour_source.py) instead of the simulator's exact states.

Runs eval_suite.py on the multi-drone tests (the 1-drone obstacle tests have no neighbours) for each
condition below, one job at a time, at low priority, and prints one table. Tests that already have a
summary.json are skipped, so a stopped sweep resumes.

    standard : random headon crossing swap flythrough, 3 drones, obstacles
    crowd    : headon crossing swap flythrough, 8 drones, no obstacles
    crowd16 / crowd24 : the same with 16 / 24 drones (more than the policy was trained with)

Examples (from the repo root):
    python scripts/remote_id_sweep.py --name rid_quick --seeds 20 --episodes 10
    python scripts/remote_id_sweep.py --name rid_quick --summary-only
    python scripts/remote_id_sweep.py --name rid_full --seeds 20 21 22 23 24 --episodes 20 --conditions truth rate1 rate1_nodr

Scale: the policy flies at Crazyflie lab scale (drones about 1 m apart, 0.3 m/s), so the position
errors here are tenths of a metre, not the metres of a phone GPS.
Results: <root>/<name>/<condition>/<group>/<test folder>/summary.json, logs next to them.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

CKPT = '../utm-swarm-marl/checkpoints/stage2_r1_crowd_rl_r7v3ft_s0_lab/checkpoint_final.pth'
CONFIG = 'configs/config_stage2_round7_eval_goalhold.yaml'

REALISTIC = {'rate_hz': 1, 'pos_noise_m': 0.1, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.05, 'drop_prob': 0.1,
             'latency_s': 0.2}
WORST = {'rate_hz': 1, 'pos_noise_m': 0.3, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.1, 'drop_prob': 0.3,
         'latency_s': 0.3}

# name -> neighbour_source settings (None = the exact truth source). Every Remote ID condition keeps the
# last message for at most 3 s.
CONDITIONS = {
    'truth':       None,
    'every_step':  {'rate_hz': 31.25, 'dead_reckoning': False},          # plumbing check: should equal truth
    'rate10':      {'rate_hz': 10},
    'rate1':       {'rate_hz': 1},                                        # the ASTM F3411 broadcast rate
    'rate1_nodr':  {'rate_hz': 1, 'dead_reckoning': False},               # hold the last message, no extrapolation
    'rate1_n0.1':  {'rate_hz': 1, 'pos_noise_m': 0.1, 'pos_noise_tau_s': 30},
    'rate1_n0.3':  {'rate_hz': 1, 'pos_noise_m': 0.3, 'pos_noise_tau_s': 30},
    'rate1_n1':    {'rate_hz': 1, 'pos_noise_m': 1.0, 'pos_noise_tau_s': 30},
    'rate1_loss10': {'rate_hz': 1, 'drop_prob': 0.1},
    'rate1_loss30': {'rate_hz': 1, 'drop_prob': 0.3},
    'realistic':   {'rate_hz': 1, 'pos_noise_m': 0.1, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.05,
                    'drop_prob': 0.1, 'latency_s': 0.2},
    # hard conditions
    'rate0.5':     {'rate_hz': 0.5},
    'rate1_lat0.3': {'rate_hz': 1, 'latency_s': 0.3},
    'rate1_loss50': {'rate_hz': 1, 'drop_prob': 0.5},
    'rate1_range2': {'rate_hz': 1, 'range_m': 2.0},                       # short radio: heard only when close
    'rate1_vel0.2': {'rate_hz': 1, 'vel_noise_ms': 0.2},                  # bad velocity spoils dead reckoning
    'worst':       {'rate_hz': 1, 'pos_noise_m': 0.3, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.1,
                    'drop_prob': 0.3, 'latency_s': 0.3},
    'blind':       'blind',                                               # lower bound: sees no other drone
    # Remote ID + the drone's own cameras (FusedNeighbourSource): the camera model of envs/bird_detector.py
    # pointed at drones, 8 m range, 360 deg unless said, its default detection odds / noise / delay / tracker
    'realistic_cam': {'kind': 'fused', 'remote_id': REALISTIC, 'camera': {}},
    'worst_cam':     {'kind': 'fused', 'remote_id': WORST, 'camera': {}},
    'worst_cam120':  {'kind': 'fused', 'remote_id': WORST, 'camera': {'fov_deg': 120}},   # one forward camera
    'worst_pad':     {'kind': 'fused', 'remote_id': WORST, 'pad_m': 0.3, 'pad_per_s': 0.2},  # no camera, padding
    'worst_cam_pad': {'kind': 'fused', 'remote_id': WORST, 'camera': {}, 'pad_m': 0.3, 'pad_per_s': 0.2},
    'camera_only':   {'kind': 'fused', 'remote_id': False, 'camera': {}},                 # no Remote ID at all
    # Network Remote ID (India's preferred kind, National UTM Policy Framework 2021, 6.2): each drone sends
    # its state over the mobile network to its UTM service provider, which passes it on. Same message as
    # REALISTIC, but 1-2 s old on arrival; kept up to 5 s (at 1 Hz and 2 s delay the newest is up to 3 s old).
    'net1':          {**REALISTIC, 'latency_s': 1.0, 'max_age_s': 5.0},
    'net2':          {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0},
    'net2_loss30':   {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0, 'drop_prob': 0.3},  # weak coverage
    'net2_cam':      {'kind': 'fused', 'remote_id': {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0},
                      'camera': {}},
    # the same, but the drones were broadcasting before the episode began (warm_start): nobody starts
    # deaf, so an encounter soon after take-off is not a blind start
    'realistic_w':   {**REALISTIC, 'warm_start': True},
    'net1_w':        {**REALISTIC, 'latency_s': 1.0, 'max_age_s': 5.0, 'warm_start': True},
    'net2_w':        {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0, 'warm_start': True},
    'net2_loss30_w': {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0, 'drop_prob': 0.3, 'warm_start': True},
    'net2_cam_w':    {'kind': 'fused', 'remote_id': {**REALISTIC, 'latency_s': 2.0, 'max_age_s': 5.0,
                                                     'warm_start': True}, 'camera': {}},
}
STANDARD = ['random', 'headon', 'crossing', 'swap', 'flythrough']
CROWD = ['headon', 'crossing', 'swap', 'flythrough']
GROUPS = ['standard', 'crowd', 'crowd16', 'crowd24']


def jobs(groups):
    out = []
    if 'standard' in groups:
        out += [('standard', t, []) for t in STANDARD]
    for g, n in (('crowd', 8), ('crowd16', 16), ('crowd24', 24)):
        if g in groups:
            out += [(g, t, ['--n-agents', str(n), '--no-obstacles']) for t in CROWD]
    return out


def low_priority_kwargs():
    if os.name == 'nt':
        return {'creationflags': subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {'preexec_fn': lambda: os.nice(10)}


def summarise(root, name, conditions, groups):
    rows = {}
    for c in conditions:
        for f in glob.glob(os.path.join(root, name, c, '*', '*', 'summary.json')):
            group = os.path.basename(os.path.dirname(os.path.dirname(f)))
            rows.setdefault(c, []).append((group, json.load(open(f))))
    if not rows:
        return
    groups = [g for g in groups if any(gg == g for r in rows.values() for gg, _ in r)]
    print(f"\n{name}   per group, pooled over its tests: flights / success / crash / near miss (< 0.3 m)")
    print(f"{'condition':14s}" + "".join(f" | {g:^31s}" for g in groups))
    for c in conditions:
        if c not in rows:
            continue
        line = f"{c:14s}"
        for group in groups:
            g = [s for gg, s in rows[c] if gg == group]
            n = sum(s['episodes'] for s in g)
            if not n:
                line += f" | {'-':^31s}"
                continue
            w = lambda key: sum(s.get(key, 0.0) * s['episodes'] for s in g) / n
            cr = sum(s.get('any_crash_rate', s.get('collision_rate', 0.0)) * s['episodes'] for s in g) / n
            line += f" | {n:5d} {100 * w('success_rate'):7.1f}% {100 * cr:6.1f}% {100 * w('sep_below_0.3_rate'):7.1f}%"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True)
    ap.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument('--groups', nargs='+', default=['standard', 'crowd'], choices=GROUPS)
    ap.add_argument('--tests', nargs='+', default=None, help='only these tests (e.g. headon swap)')
    ap.add_argument('--scenario-scale', type=float, default=1.0,
                    help='crowd groups: stretch the encounter by this factor (eval_suite --scenario-scale), so '
                         'drones meet later and at cruise speed; use its own --name')
    ap.add_argument('--max-steps', type=int, default=None, help='eval_suite --max-steps (longer for a stretched test)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23, 24], help='default: validation seeds')
    ap.add_argument('--episodes', type=int, default=20, help='episodes PER seed')
    ap.add_argument('--config', default=CONFIG)
    ap.add_argument('--checkpoint', default=CKPT)
    ap.add_argument('--root', default='eval_results/remote_id')
    ap.add_argument('--policy', default='mappo', choices=['mappo', 'orca', 'mvp'],
                    help="the pilot (eval_suite.py --policy); orca / mvp read their tuned block from --config "
                         "(e.g. configs/config_stage2_round7_eval_goalhold_orca.yaml); use its own --name")
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()

    if not args.summary_only:
        todo = []
        for c in args.conditions:
            ns = []
            if CONDITIONS[c] == 'blind':
                if args.policy != 'mappo':
                    ap.error("'blind' masks the learned policy's neighbour slots: --policy mappo only")
                ns = ['--blind-neighbors']
            else:
                for k, v in (CONDITIONS[c] or {}).items():
                    ns += ['--neighbour-set', f'{k}={v}']
            for group, test, extra in jobs(args.groups):
                if args.tests and test not in args.tests:
                    continue
                if group.startswith('crowd') and args.scenario_scale != 1.0:
                    extra = [*extra, '--scenario-scale', str(args.scenario_scale)]
                if args.max_steps is not None:
                    extra = [*extra, '--max-steps', str(args.max_steps)]
                out = os.path.join(args.root, args.name, c, group)
                if glob.glob(os.path.join(out, f'*_{test}_*', 'summary.json')):
                    continue
                cmd = [sys.executable, 'eval_suite.py', '--config', args.config, '--policy', args.policy,
                       *(['--checkpoint', args.checkpoint] if args.policy == 'mappo' else []), '--scenario', test,
                       '--seeds', *map(str, args.seeds), '--episodes', str(args.episodes),
                       '--collision-physics', 'off', '--out-dir', os.path.join(out, f'{args.policy}_{test}_{c}'),
                       *extra, *ns]
                todo.append((c, group, test, cmd, out))
        print(f"{time.strftime('%H:%M:%S')}  {args.name}: {len(todo)} runs, one at a time, low priority", flush=True)
        env = dict(os.environ, PYTHONIOENCODING='utf-8')
        for c, group, test, cmd, out in todo:
            os.makedirs(out, exist_ok=True)
            t0 = time.time()
            with open(os.path.join(out, f'{test}.log'), 'w', encoding='utf-8') as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, **low_priority_kwargs())
            status = 'done  ' if rc == 0 else f'FAILED ({rc})'
            print(f"{time.strftime('%H:%M:%S')}  {status} {c:13s} {group:8s} {test:11s} {time.time() - t0:6.0f} s", flush=True)
    summarise(args.root, args.name, args.conditions, GROUPS)


if __name__ == '__main__':
    main()
