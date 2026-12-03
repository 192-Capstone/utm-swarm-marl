"""
compare_cells.py
----------------
The H3 vs square baseline for E1, plan only (nothing is flown): the same requests go to the same
planner, once with H3 hexagons and once with square cells of the same area (envs/airspace.py
SquareAirspace), the square grid at several rotations (our city streets run along the axes, so an
unrotated grid lines up with them and a turned one does not; a real city is not lined up with
anyone's grid).

Per run: approved %, mean / p95 delay, layer changes, the airspace each approved flight holds (cell
area x seconds, summed over its reserved cells), and the planning time per request. Before the
runs, the geometry: the area reserved around one drone against the area it actually needs
(pi r^2, the separation disk): over-reservation is airspace nobody can use.

    python scripts/compare_cells.py                                        # city + osm-crop, defaults
    python scripts/compare_cells.py --maps city --flights 20 40 --seeds 20 21 --rotations 0 45

Seeds 10-19 are refused (reserved for test runs). Output: eval_results/compare_cells/<name>.json
and .md (eval_results/ is not tracked by git).
"""

import argparse
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preview_route import load_map                                 # noqa: E402
from preview_strategic import random_requests                      # noqa: E402
from utm.strategic_planner import Settings, StrategicPlanner       # noqa: E402


def shapes(rotations, covers):
    return [(sh, rot, cv) for cv in covers for sh, rot in [('h3', 0.0)] + [('square', float(r)) for r in rotations]]


def label(shape, rot, cover):
    return ('h3' if shape == 'h3' else f'square@{rot:g}') + f'/{cover}'


def cell_area(sky, key_cell):
    p = np.asarray(sky.sky.boundary(key_cell))
    return 0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def geometry(settings, n=2000, seed=0):
    """Mean reserved area around one drone / separation disk area, and mean cells reserved."""
    sky = StrategicPlanner([], ((-50, 50), (-50, 50)), settings)
    rng = np.random.default_rng(seed)
    areas, counts = [], []
    for x, y in rng.uniform(-30, 30, (n, 2)):
        cells = sky.cells_near(x, y)
        counts.append(len(cells))
        areas.append(sum(cell_area(sky, c) for c in cells))
    disk = math.pi * settings.radius ** 2
    return {'cells': float(np.mean(counts)), 'area_m2': float(np.mean(areas)),
            'over_reservation': float(np.mean(areas) / disk)}


def run(layout, bounds, reqs, settings):
    sky = StrategicPlanner(layout, bounds, settings)
    t0 = time.perf_counter()
    for fp in reqs:
        sky.submit(fp)
    ms = 1000 * (time.perf_counter() - t0) / max(len(reqs), 1)
    s = sky.summary()
    ok = [d for d in sky.decisions if d.status == 'approved']
    area_cache = {}

    def area(c):
        if c not in area_cache:
            area_cache[c] = cell_area(sky, c)
        return area_cache[c]
    held = [sum(area(cell) * sum(t1 - t0_ for t0_, t1 in ivs) for (cell, _layer), ivs in d.reservation.items())
            for d in ok]
    moved = [d for d in ok if d.layer != sky.plans[d.id].layer]
    return {**{k: v for k, v in s.items() if k != 'layer_use'},
            'layer_changed_pct': 100.0 * len(moved) / len(ok) if ok else 0.0,
            'held_m2s_per_flight': float(np.mean(held)) if held else 0.0,
            'plan_ms_per_request': ms}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--name', default='compare')
    ap.add_argument('--maps', nargs='+', default=['city', 'osm-crop'])
    ap.add_argument('--level', default='medium')
    ap.add_argument('--flights', type=int, nargs='+', default=[10, 20, 40, 60, 80])
    ap.add_argument('--window', type=float, default=60.0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[20, 21, 22, 23, 24])
    ap.add_argument('--rotations', type=float, nargs='+', default=[0.0, 17.0, 30.0, 45.0],
                    help='square grid rotations (deg) against the map axes')
    ap.add_argument('--covers', nargs='+', default=['corner', 'exact'], choices=['corner', 'exact'],
                    help="cells reserved around a drone: 'corner' (the planner's quick rule) and/or 'exact'")
    ap.add_argument('--resolution', type=int, default=None, help='cell resolution (default: the planner default)')
    args = ap.parse_args()
    if any(10 <= s <= 19 for s in args.seeds):
        ap.error('seeds 10-19 are reserved for test runs')

    base_settings = Settings() if args.resolution is None else Settings(resolution=args.resolution)
    SH = shapes(args.rotations, args.covers)
    geo = {}
    print(f'geometry (separation radius {base_settings.radius} m, resolution {base_settings.resolution}):')
    for shape, rot, cv in SH:
        st = dataclasses.replace(base_settings, cell_shape=shape, cell_rotation_deg=rot, cover=cv)
        geo[label(shape, rot, cv)] = g = geometry(st)
        print(f"  {label(shape, rot, cv):19s} cells per drone {g['cells']:5.1f}, area {g['area_m2']:5.1f} m2, "
              f"{g['over_reservation']:.2f}x the separation disk", flush=True)

    rows = []
    for m in args.maps:
        for seed in args.seeds:
            layout, bounds = load_map(argparse.Namespace(map=m, level=args.level, seed=seed))
            base = StrategicPlanner(layout, bounds, base_settings)
            for n in args.flights:
                reqs = random_requests(np.random.RandomState(seed), base, n, window=args.window)
                line = []
                for shape, rot, cv in SH:
                    st = dataclasses.replace(base_settings, cell_shape=shape, cell_rotation_deg=rot, cover=cv)
                    r = run(layout, bounds, reqs, st)
                    rows.append({'map': m, 'seed': seed, 'flights': n, 'cells': label(shape, rot, cv), **r})
                    line.append(f"{label(shape, rot, cv)} {r['approved_pct']:.0f}% {r['delay_mean_s']:.1f}s")
                print(f'{m} seed {seed} n {n}: ' + ', '.join(line), flush=True)

    keys = [('approved_pct', 'approved %', '{:6.1f}'), ('delay_mean_s', 'mean delay s', '{:6.1f}'),
            ('delay_p95_s', 'p95 delay s', '{:6.1f}'), ('layer_changed_pct', 'layer moved %', '{:6.1f}'),
            ('held_m2s_per_flight', 'held m2*s/flight', '{:8.0f}'), ('plan_ms_per_request', 'plan ms/req', '{:7.1f}')]
    md = [f'# H3 vs square cells ({args.name})', '',
          f'Separation radius {base_settings.radius} m, resolution {base_settings.resolution}, '
          f'seeds {args.seeds}, window {args.window} s. Mean over seeds.', '',
          '## Geometry: airspace reserved around one drone', '',
          '| cells | cells per drone | area m2 | x separation disk |', '|---|---|---|---|']
    md += [f"| {k} | {g['cells']:.1f} | {g['area_m2']:.1f} | {g['over_reservation']:.2f} |" for k, g in geo.items()]
    for m in args.maps:
        md += ['', f'## {m}', '', '| flights | cells | ' + ' | '.join(h for _, h, _ in keys) + ' |',
               '|---|---|' + '---|' * len(keys)]
        print(f'\n{m}: mean over seeds')
        for n in args.flights:
            for shape, rot, cv in SH:
                sel = [r for r in rows if (r['map'], r['flights'], r['cells']) == (m, n, label(shape, rot, cv))]
                vals = [fmt.format(np.mean([r[k] for r in sel])) for k, _, fmt in keys]
                md.append(f'| {n} | {label(shape, rot, cv)} | ' + ' | '.join(v.strip() for v in vals) + ' |')
                print(f'  n {n:3d} {label(shape, rot, cv):19s} ' + '  '.join(
                    f'{h} {v.strip()}' for (_, h, _), v in zip(keys, vals)))
    out = os.path.join('eval_results', 'compare_cells')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f'{args.name}.json'), 'w') as f:
        json.dump({'args': vars(args), 'geometry': geo, 'rows': rows}, f, indent=1, default=float)
    with open(os.path.join(out, f'{args.name}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')
    print(f'wrote {out}/{args.name}.json and .md')


if __name__ == '__main__':
    main()
