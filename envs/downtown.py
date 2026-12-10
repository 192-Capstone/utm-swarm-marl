"""
downtown.py
-----------
A planned, real-scale downtown for the paper runs ('--map city --level downtown'), in the same obstacle
layout format as city_generator.py (box dicts, rotated with 'yaw'), so everything that flies a city flies it.

The plan is a mix, as Indian planned centres are (Connaught Place's circles, Chandigarh's sectors,
crescent rows in older parts), without becoming a jumble:

    centre       a round park (the main open space) inside a ring road
    two rings    an inner and an outer ring of buildings, each a circle of arc segments broken by the radial
                 avenues, with a ring road between and around them
    avenues      n_radial straight avenues from the centre to the map edge (4 to 6), wider than side streets
    outer zone   beyond the rings, each quarter of the map gets one of four plans (shuffled per seed):
                   grid      blocks and lots on a straight grid
                   sector    the same, turned by 8-20 deg (a sector laid out on its own axis)
                   crescent  curved rows of buildings following the rings, with curved streets between
                   park      a grid with a large park in it
    heights      tallest near the centre (up to 45 m), lower towards the edge (10-20 m)

Every building is a box; arc rows are made of short straight pieces (as real crescents are). A building is
kept only if it stays inside the map (margin edge_m), keeps clear of every road (avenues, ring roads,
the park) and does not touch another building.

    city = generate_downtown(np.random.RandomState(31))      # size 200 m
    city['layout']   # obstacle list; city['size'] == (200.0, 200.0)
"""

import numpy as np

from envs.route_planner import build_grid
from envs.scenario_manager import DRONE_RADIUS

DOWNTOWN = dict(
    size=200.0,
    park_r=(14.0, 17.0),          # m, central park radius
    ring_road=(7.0, 9.0),         # m, ring road width
    ring_depth=(11.0, 14.0),      # m, depth of a ring of buildings (incl. a 0.8 m setback from each road)
    piece_m=(9.0, 14.0),          # m, arc length of one building piece in a ring or crescent
    piece_gap=(1.2, 2.0),         # m, gap between pieces (alleys)
    n_radial=(4, 6),              # radial avenues (one of these)
    avenue=(8.0, 10.0),           # m, avenue width
    street=(7.0, 10.0),           # m, side streets in the outer zone
    block=(24.0, 36.0),           # m, outer-zone blocks
    alley=(3.0, 5.0), lots=(0.2, 0.4, 0.4), setback=(0.0, 1.0),
    shrink=(1.0, 0.75, 0.55),     # a building that clips a road is tried again this much smaller (same centre)
    turn_deg=(8.0, 20.0),         # 'sector' plan: grid turned by this much
    park_share=0.35,              # 'park' plan: share of the quarter's width the park takes
    height_centre=(30.0, 45.0),   # m, near the centre
    height_edge=(10.0, 20.0),     # m, at the corners
    edge_m=3.0,                   # m, buildings keep this far inside the map
    grid_res=0.25, route_margin=0.35,
)
PLANS = ('grid', 'sector', 'crescent', 'park')
SPLITS = 3                        # a building that doesn't fit is split in two at most this deep
MIN_HALF_M = 2.5                  # m, no building narrower than 5 m
SETBACK_M = 0.8                   # m, ring and crescent buildings keep this far from their roads


def _box(cx, cy, hx, hy, h, yaw=0.0):
    ob = {'type': 'box', 'center': (float(cx), float(cy)), 'half': (float(hx), float(hy)), 'height': float(h)}
    if yaw:
        ob['yaw'] = float(yaw)
    return ob


def _corners(ob):
    (cx, cy), (hx, hy) = ob['center'], ob['half']
    c, s = np.cos(ob.get('yaw', 0.0)), np.sin(ob.get('yaw', 0.0))
    loc = np.array([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])
    return np.column_stack([cx + c * loc[:, 0] - s * loc[:, 1], cy + s * loc[:, 0] + c * loc[:, 1]])


def _overlap(a, b, gap=0.0):
    """Do two (rotated) boxes come closer than gap? Separating-axis test on the boxes grown by gap / 2."""
    pa, pb = _corners(_grow(a, gap / 2)), _corners(_grow(b, gap / 2))
    for poly in (pa, pb):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            n = np.array([-e[1], e[0]])
            ra, rb = pa @ n, pb @ n
            if ra.max() < rb.min() or rb.max() < ra.min():
                return False
    return True


def _grow(ob, d):
    return dict(ob, half=(ob['half'][0] + d, ob['half'][1] + d))


def _samples(ob, step=1.0):
    """Points over the box footprint (its corners, edges and inside), for the road checks."""
    (cx, cy), (hx, hy) = ob['center'], ob['half']
    c, s = np.cos(ob.get('yaw', 0.0)), np.sin(ob.get('yaw', 0.0))
    u = np.linspace(-hx, hx, max(2, int(np.ceil(2 * hx / step)) + 1))
    v = np.linspace(-hy, hy, max(2, int(np.ceil(2 * hy / step)) + 1))
    U, V = np.meshgrid(u, v)
    return np.column_stack([cx + c * U.ravel() - s * V.ravel(), cy + s * U.ravel() + c * V.ravel()])


class _Plan:
    """The roads of one downtown: what a building must keep clear of."""

    def __init__(self, rng, cfg):
        u = lambda k: rng.uniform(*cfg[k])
        self.S = cfg['size']
        self.park_r = u('park_r')
        r = self.park_r
        self.rings = []                                  # (r_in, r_out) of the ring roads
        self.bands = []                                  # (r_in, r_out) of the rings of buildings
        for _ in range(2):
            w = u('ring_road')
            self.rings.append((r, r + w))
            r += w
            d = u('ring_depth')
            self.bands.append((r, r + d))
            r += d
        w = u('ring_road')
        self.rings.append((r, r + w))
        self.outer_r = r + w                             # the outer zone starts here
        n = int(rng.choice(cfg['n_radial']))
        self.theta0 = rng.uniform(0.0, 2 * np.pi / n)
        self.radials = self.theta0 + 2 * np.pi * np.arange(n) / n
        self.avenue = u('avenue')
        self.parks = []                                  # extra parks: (x0, x1, y0, y1)

    def on_road(self, pts):
        """Per point: inside the central park, a ring road, an avenue or an extra park."""
        r = np.hypot(pts[:, 0], pts[:, 1])
        bad = r < self.park_r
        for a, b in self.rings:
            bad |= (r >= a) & (r <= b)
        for t in self.radials:
            d = np.array([np.cos(t), np.sin(t)])
            along = pts @ d
            across = np.abs(pts @ np.array([-d[1], d[0]]))
            bad |= (along > 0) & (across < self.avenue / 2)
        for x0, x1, y0, y1 in self.parks:
            bad |= (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        return bad

    def height(self, rng, ob, cfg):
        """Taller near the centre: the range slides from height_centre to height_edge with the distance."""
        f = min(1.0, np.hypot(*ob['center']) / (self.S / np.sqrt(2)))
        lo = (1 - f) * cfg['height_centre'][0] + f * cfg['height_edge'][0]
        hi = (1 - f) * cfg['height_centre'][1] + f * cfg['height_edge'][1]
        return float(rng.uniform(lo, hi))


def _arc_row(rng, cfg, r_in, r_out, t0, t1, out):
    """A curved row of building pieces between radii r_in and r_out, from angle t0 to t1."""
    r_in, r_out = r_in + SETBACK_M, r_out - SETBACK_M
    rm, depth = (r_in + r_out) / 2, r_out - r_in
    t = t0
    while True:
        piece = rng.uniform(*cfg['piece_m'])
        dt = piece / rm
        if t + dt > t1:
            break
        tm = t + dt / 2
        # a straight piece: its inner edge is the chord at r_in, so neighbours don't touch there, and it is
        # pulled in so its outer corners stay inside r_out
        half_len = r_in * np.sin(dt / 2)
        half_d = (np.sqrt(max(r_out ** 2 - half_len ** 2, 0.0)) - r_in) / 2
        rc = r_in + half_d
        out.append(_box(rc * np.cos(tm), rc * np.sin(tm), half_len, half_d, 0.0, tm + np.pi / 2))
        t += dt + rng.uniform(*cfg['piece_gap']) / rm


def _grid_blocks(rng, cfg, plan, angle, out):
    """Blocks and lots on a grid turned by `angle`, over the whole map (filtered later)."""
    from envs.city_generator import _fill_block
    lot_cfg = dict(park=0.0, courtyard=0.08, wall=(1.0, 2.0), entrance=(3.0, 5.0), lots=cfg['lots'],
                   alley=cfg['alley'], setback=cfg['setback'], height=(1.0, 1.0))
    reach = plan.S * 0.75
    ticks = []
    p = -reach
    while p < reach:
        b = rng.uniform(*cfg['block'])
        ticks.append((p, p + b))
        p += b + rng.uniform(*cfg['street'])
    ticks_y = []
    p = -reach
    while p < reach:
        b = rng.uniform(*cfg['block'])
        ticks_y.append((p, p + b))
        p += b + rng.uniform(*cfg['street'])
    c, s = np.cos(angle), np.sin(angle)
    for x0, x1 in ticks:
        for y0, y1 in ticks_y:
            local = []
            _fill_block(rng, x0, x1, y0, y1, lot_cfg, local)
            for ob in local:
                (lx, ly), (hx, hy) = ob['center'], ob['half']
                out.append(_box(c * lx - s * ly, s * lx + c * ly, hx, hy, 0.0, angle + ob.get('yaw', 0.0)))


def _crescents(rng, cfg, plan, t0, t1, out):
    """Curved rows following the rings in the outer zone, with curved streets between them."""
    r = plan.outer_r
    while r < plan.S * 0.75:
        d = rng.uniform(*cfg['ring_depth'])
        _arc_row(rng, cfg, r, r + d, t0, t1, out)
        r += d + rng.uniform(*cfg['street'])


def generate_downtown(rng, **overrides):
    """A planned downtown (see the top). Returns the same keys as city_generator.generate_city."""
    cfg = dict(DOWNTOWN, **overrides)
    S = float(cfg['size'])
    cfg['size'] = S
    plan = _Plan(rng, cfg)
    cand = []
    for r_in, r_out in plan.bands:                       # the two rings
        _arc_row(rng, cfg, r_in, r_out, 0.0, 2 * np.pi, cand)
    plans = list(rng.permutation(PLANS))                 # one plan per quarter (angle k*90 .. (k+1)*90 deg)
    zone = []                                            # per candidate: the quarter it belongs to (-1: rings)
    zone += [-1] * len(cand)
    for k, kind in enumerate(plans):
        t0, t1 = plan.theta0 + k * np.pi / 2, plan.theta0 + (k + 1) * np.pi / 2
        part = []
        if kind == 'crescent':
            _crescents(rng, cfg, plan, t0, t1, part)
        else:
            angle = np.radians(rng.uniform(*cfg['turn_deg'])) * rng.choice([-1, 1]) if kind == 'sector' else 0.0
            _grid_blocks(rng, cfg, plan, angle, part)
            if kind == 'park':                           # a park in the middle of the quarter, beyond the rings
                tm, rm = (t0 + t1) / 2, (plan.outer_r + S * 0.6) / 2
                w = cfg['park_share'] * S / 2
                cx, cy = rm * np.cos(tm), rm * np.sin(tm)
                plan.parks.append((cx - w / 2, cx + w / 2, cy - w / 2, cy + w / 2))
        cand += part
        zone += [k] * len(part)
    layout = []
    lim = S / 2 - cfg['edge_m']
    def fits(ob, z):
        pts = _samples(ob)
        if np.abs(pts).max() > lim:
            return False
        if z >= 0:                                       # outer-zone buildings stay in their quarter and
            r = np.hypot(pts[:, 0], pts[:, 1])           #   outside the rings
            ang = (np.arctan2(pts[:, 1], pts[:, 0]) - plan.theta0 - z * np.pi / 2) % (2 * np.pi)
            if r.min() < plan.outer_r + SETBACK_M or ang.max() > np.pi / 2:
                return False
        return not plan.on_road(pts).any()

    def place(ob, z, depth=0):
        """Keep the building if it fits; if not, try it a little smaller, then split it in two along its
        long side (an alley between) and try each half, up to SPLITS times."""
        for f in cfg['shrink']:
            small = dict(ob, half=(ob['half'][0] * f, ob['half'][1] * f))
            if min(small['half']) >= MIN_HALF_M and fits(small, z):
                if not any(_overlap(small, other, gap=1.0) for other in layout):
                    small['height'] = plan.height(rng, small, cfg)
                    layout.append(small)
                return
        if depth >= SPLITS:
            return
        (cx, cy), (hx, hy), yaw = ob['center'], ob['half'], ob.get('yaw', 0.0)
        a = rng.uniform(*cfg['alley']) / 2
        long_x = hx >= hy
        h_long = (hx if long_x else hy)
        hh = (h_long - a) / 2
        if hh < MIN_HALF_M:
            return
        axis = np.array([np.cos(yaw), np.sin(yaw)]) if long_x else np.array([-np.sin(yaw), np.cos(yaw)])
        for sgn in (-1, 1):
            c = np.array([cx, cy]) + sgn * (a + hh) * axis
            half = (hh, hy) if long_x else (hx, hh)
            place(_box(c[0], c[1], half[0], half[1], 0.0, yaw), z, depth + 1)

    for ob, z in zip(cand, zone):
        place(ob, z)
    bounds = ((-S / 2, S / 2), (-S / 2, S / 2))
    grid = build_grid(layout, bounds, cfg['grid_res'], DRONE_RADIUS + cfg['route_margin'])
    return {'layout': layout, 'streets_x': [], 'streets_y': [], 'blocks_x': [], 'blocks_y': [],
            'size': (S, S), 'level': 'downtown', 'occ': grid.occ, 'xs': grid.xs, 'ys': grid.ys,
            'res': cfg['grid_res'], 'grid': grid,
            'plan': {'park_r': plan.park_r, 'rings': plan.rings, 'bands': plan.bands, 'outer_r': plan.outer_r,
                     'radials_deg': [float(np.degrees(t) % 360) for t in plan.radials], 'avenue': plan.avenue,
                     'quarters': plans, 'parks': plan.parks}}
