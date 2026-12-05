"""
capacity_sweep.py
-----------------
Paper (B7-B10): safety against traffic. The same layered experiment as Fig. 4 (scripts/eval_layered.py:
25% of flights 5-15 s late, 25% at 60% speed, 2 intruders without a flight plan), flown at rising traffic
levels: N flights requested within a 60 s window, so N flights per minute in the district.

Layers (planning x pilot):
    no_e1 + blind     neither layer (the policy flies its route but sees no other drone)
    no_e1 + learned   onboard avoidance only
    e1    + blind     planning only
    e1    + learned   both
plus, with --pilots, the classical pilots (orca, mvp) in place of the learned one.

Neighbour information (--info, any of):
    exact       the simulator's exact states (all earlier results)
    rid         realistic Remote ID (1 Hz, 0.1 m GPS error, 10% loss, 0.2 s delay)
    rid_cam     realistic Remote ID + the drone's 360 deg cameras (8 m)
--silent: the intruders broadcast nothing (only with rid / rid_cam): the case only a camera can catch.
--no-e1-all: without the Planner every request flies (by default the runs fly only the flights E1 approved,
the same set in every mode). 'delivered' (arrived in % of all requests) is then the fair comparison: the
Planner turns some flights away, no Planner turns none away.
--demand hubs: depot traffic instead of random pads (scripts/eval_layered.py: --hubs, --pads-per-hub, --drops,
--hub-share, --pad-gap); --max-delay: how long the Planner may hold a flight before refusing it.

One eval_layered run per (map, traffic level, info), one at a time, low priority, resumable (a finished
run's json is kept). Validation seeds by default; the test seeds only with --final-test.

    python scripts/capacity_sweep.py --name cap1                                     # exact, default levels
    python scripts/capacity_sweep.py --name cap1 --info rid_cam --silent
    python scripts/capacity_sweep.py --name cap1 --summary-only
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CKPT = '../utm-swarm-marl/checkpoints/stage2_r1_crowd_rl_r7v3ft_s0_lab/checkpoint_final.pth'   # from the repo root
CONFIG = os.path.join('configs', 'config_stage2_round7_eval_goalhold.yaml')
REALISTIC = {'rate_hz': 1, 'pos_noise_m': 0.1, 'pos_noise_tau_s': 30, 'vel_noise_ms': 0.05, 'drop_prob': 0.1,
             'latency_s': 0.2}
INFO = {
    'exact': [],
    'rid': [f'{k}={v}' for k, v in REALISTIC.items()],
    'rid_cam': ['kind=fused', f'remote_id={json.dumps(REALISTIC)}', 'camera={}'],
}


def run_path(root, name, m, n, info, silent):
    return os.path.join(root, name, f"{m}_f{n}_{info}{'_silent' if silent else ''}.json")


def summarise(root, name):
    files = sorted(glob.glob(os.path.join(root, name, '*.json')))
    if not files:
        print('no results yet')
        return
    rows = []
    for f in files:
        d = json.load(open(f, encoding='utf-8'))
        tag = os.path.basename(f)[:-5]
        m, n, rest = tag.split('_f', 1)[0], int(tag.split('_f', 1)[1].split('_')[0]), tag.split('_', 2)[-1]
        keys = [k for k in d['trials'][0] if '/' in k]
        for k in keys:
            T = [t[k] for t in d['trials']]
            fl = sum(t['flights'] for t in T)
            # requests that could be routed (random_requests may return fewer than asked); runs made before
            # eval_layered recorded it have no count, so no 'delivered'
            req = (sum(t['requested'] for t in d['trials']) if all('requested' in t for t in d['trials'])
                   else None)
            # E1's mean hold on the ground (s) before take-off; runs from before it was recorded have none
            waits = [t['delay_mean'] for t in d['trials'] if t.get('delay_mean') is not None]
            wait = sum(waits) / len(waits) if waits and not k.startswith('no_e1') else None
            rows.append((m, n, rest, k, fl, 100 * sum(t['arrived'] for t in T) / fl,
                         100 * sum(t['crashed'] for t in T) / fl, sum(t['pairs_below_1.4'] for t in T) / fl,
                         100 * sum(t['arrived'] for t in T) / req if req else None, wait))
    print(f"\n{name}: pooled over seeds; arrived / crashed in % of the flights flown, close passes (< 1.4 m) per "
          f"flight flown, delivered = arrived in % of all requests, wait = the Planner's mean hold before take-off (s)")
    print(f"{'map':9s} {'info':16s} {'flights/min':>11s} {'layers':16s} {'flown':>7s} {'arrived':>8s} {'crashed':>8s} "
          f"{'close/fl':>8s} {'delivered':>9s} {'wait':>6s}")
    for r in sorted(rows, key=lambda r: (r[0], r[2], r[3], r[1])):
        print(f"{r[0]:9s} {r[2]:16s} {r[1]:11d} {r[3]:16s} {r[4]:7d} {r[5]:8.1f} {r[6]:8.1f} {r[7]:8.3f} {'-' if r[8] is None else f'{r[8]:.1f}':>9s} {'-' if r[9] is None else f'{r[9]:.1f}':>6s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', required=True)
    ap.add_argument('--maps', nargs='+', default=['city', 'osm-crop'])
    ap.add_argument('--flights', type=int, nargs='+', default=[10, 20, 40, 60], help='flights requested per 60 s')
    ap.add_argument('--info', nargs='+', default=['exact'], choices=list(INFO))
    ap.add_argument('--silent', action='store_true', help='the intruders broadcast nothing (rid / rid_cam only)')
    ap.add_argument('--modes', nargs='+', default=['no_e1', 'e1'])
    ap.add_argument('--pilots', nargs='+', default=['blind', 'learned'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23, 24])
    ap.add_argument('--no-e1-all', action='store_true', help='without the Planner, every request flies')
    ap.add_argument('--intruders', type=int, default=None, help='unplanned drones per run (eval_layered default: 2)')
    ap.add_argument('--demand', choices=['random', 'hubs'], default='random')
    ap.add_argument('--hubs', type=int, default=None)
    ap.add_argument('--pads-per-hub', type=int, default=None)
    ap.add_argument('--drops', type=int, default=None)
    ap.add_argument('--hub-share', type=float, default=None)
    ap.add_argument('--pad-gap', type=float, default=None)
    ap.add_argument('--max-delay', type=float, default=None)
    ap.add_argument('--final-test', action='store_true')
    ap.add_argument('--mvp-config', default=None)
    ap.add_argument('--checkpoint', default=CKPT)
    ap.add_argument('--root', default=os.path.join('eval_results', 'capacity'))
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.silent and 'exact' in args.info:
        ap.error('--silent needs broadcast information (--info rid / rid_cam)')
    if not args.summary_only:
        if not os.path.exists(args.checkpoint):
            ap.error(f'checkpoint not found: {args.checkpoint}')
        todo = [(m, n, i) for i in args.info for m in args.maps for n in args.flights
                if not os.path.exists(run_path(args.root, args.name, m, n, i, args.silent))]
        print(f"{time.strftime('%H:%M:%S')}  {args.name}: {len(todo)} runs, one at a time, low priority", flush=True)
        os.makedirs(os.path.join(args.root, args.name), exist_ok=True)
        kw = ({'creationflags': subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == 'nt'
              else {'preexec_fn': lambda: os.nice(10)})
        for m, n, info in todo:
            out = run_path(args.root, args.name, m, n, info, args.silent)
            cmd = [sys.executable, os.path.join('scripts', 'eval_layered.py'), '--config', CONFIG,
                   '--checkpoint', args.checkpoint, '--map', m, '--level', 'medium', '--flights', str(n),
                   '--window', '60', '--seeds', *map(str, args.seeds), '--modes', *args.modes,
                   '--pilots', *args.pilots, '--out', out]
            cmd += [x for kv in INFO[info] for x in ('--neighbour-set', kv)]
            cmd += ['--silent-intruders'] if args.silent else []
            cmd += ['--final-test'] if args.final_test else []
            cmd += ['--no-e1-all'] if args.no_e1_all else []
            cmd += ['--intruders', str(args.intruders)] if args.intruders is not None else []
            cmd += ['--mvp-config', args.mvp_config] if args.mvp_config else []
            cmd += ['--demand', args.demand] if args.demand != 'random' else []
            for opt in ('hubs', 'pads_per_hub', 'drops', 'hub_share', 'pad_gap', 'max_delay'):
                if getattr(args, opt) is not None:
                    cmd += ['--' + opt.replace('_', '-'), str(getattr(args, opt))]
            t0 = time.time()
            with open(out[:-5] + '.log', 'w', encoding='utf-8') as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONIOENCODING='utf-8'), **kw)
            print(f"{time.strftime('%H:%M:%S')}  {'done  ' if rc == 0 else f'FAILED ({rc})'} {m:9s} {n:3d}/min "
                  f"{info}{' silent' if args.silent else ''}  {time.time() - t0:6.0f} s", flush=True)
    summarise(args.root, args.name)


if __name__ == '__main__':
    main()
