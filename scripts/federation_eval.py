"""
federation_eval.py
------------------
Extension (utm/federation.py): the same flight requests planned by one central UTM and by several
providers that share an H3 directory. Planning only (no flying; flying: eval_layered.py --modes e4 fed).

For each map, seed, traffic type and federation setting it reports:
    identical     decisions the same as the central planner's (status, take-off, layer, route)
    dir_entries   size of the shared directory (coarse cells x layers with bookings)
    peers/req     other providers a request had to ask (mean)
    asks/req      coarse cells asked about, summed over the providers asked
    broadcast     the same without a directory: every coarse cell asked of every other provider
    rows/req      bookings fetched from other providers per request
    copy_all      bookings each provider would hold if every provider copied all the others
    empty         share of asks that found nothing at the exact cell (the directory is coarser)
    time x        planning time against the central planner
Two sweeps: providers (2, 3, 5) at the default directory resolution, and the directory resolution
(11-14: ~29, 11, 4, 1.5 m edges) at 3 providers.

    python scripts/federation_eval.py                       # seeds 20-24, city + osm-crop, random + hubs
    python scripts/federation_eval.py --summary-only
"""
import argparse
import json
import os
import sys
import time
import types

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_layered import hub_requests                               # noqa: E402
from preview_route import load_map                                  # noqa: E402
from preview_strategic import random_requests                       # noqa: E402
from utm.federation import DEFAULT_RES, REAL_WORLD_MAP, FederatedUTM, _local, parse_provider_map  # noqa: E402
from utm.demand import DemandSettings                               # noqa: E402
from utm.strategic_planner import StrategicPlanner                  # noqa: E402

SETTINGS = [(2, DEFAULT_RES), (3, DEFAULT_RES), (5, DEFAULT_RES), (3, 11), (3, 13), (3, 14)]


def same(a, b):
    return (a.status, a.t_dep, a.layer, a.waypoints) == (b.status, b.t_dep, b.layer, b.waypoints)


def requests(mp, seed, demand, n, window, max_delay, operators=False):
    layout, bounds = load_map(types.SimpleNamespace(map=mp, level='medium', seed=seed))
    sky = StrategicPlanner(layout, bounds)
    sky.s.max_delay = max_delay
    if demand == 'hubs':
        a = types.SimpleNamespace(hubs=3, drops=60, pads_per_hub=4, hub_share=0.8)
        reqs, _ = hub_requests(seed, layout, bounds, sky, n, window, a)
    else:
        reqs = random_requests(np.random.RandomState(seed), sky, n, window=window)
    if operators:                             # random traffic has no operators: deal them as the demand model does
        ops = list(DemandSettings().operators)
        w = np.array([DemandSettings().operators[k] for k in ops], float)
        rng = np.random.RandomState(seed + 7919)
        for fp in reqs:
            fp.operator = ops[rng.choice(len(ops), p=w / w.sum())]
    return layout, bounds, sky, reqs


def run_case(mp, seed, demand, n, window, max_delay, settings=None, assign='round_robin'):
    layout, bounds, sky, reqs = requests(mp, seed, demand, n, window, max_delay, operators=isinstance(assign, dict))
    t0 = time.perf_counter()
    central = [sky.submit(fp) for fp in reqs]
    tc = time.perf_counter() - t0
    out = {'map': mp, 'seed': seed, 'demand': demand, 'flights': n, 'requested': len(reqs),
           'approved': sum(d.status == 'approved' for d in central), 'central_s': round(tc, 2), 'fed': []}
    for n_p, res in (settings or SETTINGS):
        fed = FederatedUTM(layout, bounds, n_providers=n_p, res=res, settings=sky.s, assign=assign)
        t0 = time.perf_counter()
        dec = [fed.submit(fp) for fp in reqs]
        tf = time.perf_counter() - t0
        st = fed.stats()
        pl = st['phases'].get('plan', {})
        shared = sum(v['rows'] for v in st['per_provider'].values())
        k = max(1, len(reqs))
        out['fed'].append({
            'providers': n_p, 'res': res, 'identical': sum(same(a, b) for a, b in zip(central, dec)),
            'dir_entries': st['directory_entries'], 'dir_pairs': st['directory_pairs'],
            'peers_per_req': pl.get('peers_contacted', 0) / k, 'asks_per_req': pl.get('peer_requests', 0) / k,
            'broadcast_per_req': (n_p - 1) * pl.get('parents_queried', 0) / k,
            'rows_per_req': pl.get('rows', 0) / k, 'copy_all_rows': shared * (n_p - 1) / n_p,
            'own_rows': shared / n_p,
            'empty': pl.get('fetches_empty', 0) / max(1, pl.get('fetches', 0)),
            'time_ratio': tf / tc if tc else None, 'fed_s': round(tf, 2)})
    return out


def summary(rows):
    print(f"\n{'map':9s}{'traffic':8s}{'P':>3s}{'res':>4s}{'same':>9s}{'dir':>6s}{'peers/req':>10s}{'asks/req':>9s}"
          f"{'bcast/req':>10s}{'rows/req':>9s}{'own rows':>9s}{'copy all':>9s}{'empty':>7s}{'time x':>7s}")
    keys = sorted({(r['map'], r['demand']) for r in rows})
    for mp, dm in keys:
        R = [r for r in rows if r['map'] == mp and r['demand'] == dm]
        for n_p, res in sorted({(f['providers'], f['res']) for r in R for f in r['fed']}):
            F = [f for r in R for f in r['fed'] if (f['providers'], f['res']) == (n_p, res)]
            req = sum(r['requested'] for r in R)
            m = lambda k: float(np.mean([f[k] for f in F]))            # noqa: E731
            print(f"{mp:9s}{dm:8s}{n_p:3d}{res:4d}{sum(f['identical'] for f in F):5d}/{req:<3d}{m('dir_entries'):6.0f}"
                  f"{m('peers_per_req'):10.2f}{m('asks_per_req'):9.1f}{m('broadcast_per_req'):10.1f}{m('rows_per_req'):9.0f}"
                  f"{m('own_rows'):9.0f}{m('copy_all_rows'):9.0f}{100 * m('empty'):6.0f}%{m('time_ratio'):7.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--maps', nargs='+', default=['city', 'osm-crop'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23, 24])
    ap.add_argument('--demand', nargs='+', default=['random', 'hubs'], choices=['random', 'hubs'])
    ap.add_argument('--flights', type=int, default=40)
    ap.add_argument('--window', type=float, default=60.0)
    ap.add_argument('--max-delay', type=float, default=180.0)
    ap.add_argument('--final-test', action='store_true')
    ap.add_argument('--out', default=os.path.join('eval_results', 'federation', 'planning.json'))
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--provider-map', default=None, metavar='OP=P,...',
                    help="which provider serves each operator ('*': the rest; 'real' = REAL_WORLD_MAP); the settings "
                         "then vary only the directory resolution. Default: flights dealt to the providers in turn")
    args = ap.parse_args()
    if any(10 <= s <= 19 for s in args.seeds) and not args.final_test:
        ap.error('seeds 10-19 are reserved for test runs (the final run: --final-test)')
    if args.summary_only:
        summary(json.load(open(args.out))['cases'])
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    assign, settings = 'round_robin', SETTINGS
    if args.provider_map:
        assign = parse_provider_map(REAL_WORLD_MAP if args.provider_map == 'real' else args.provider_map)
        n_map = len(set(assign.values()))
        settings = [(n_map, r) for r in sorted({r for _, r in SETTINGS})]
    rows = []
    for mp in args.maps:
        for dm in args.demand:
            for seed in args.seeds:
                t0 = time.time()
                r = run_case(mp, seed, dm, args.flights, args.window, args.max_delay, settings, assign)
                rows.append(r)
                ok = all(f['identical'] == r['requested'] for f in r['fed'])
                print(f"{mp} {dm} seed {seed}: {r['requested']} requests, {r['approved']} approved, "
                      f"identical in every setting: {ok}  ({time.time() - t0:.0f} s)", flush=True)
                json.dump({'args': vars(args), 'settings': settings, 'cases': rows}, open(args.out, 'w'), indent=1)
    summary(rows)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
