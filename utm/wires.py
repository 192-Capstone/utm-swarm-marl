"""
wires.py
--------
Overhead street wires for the Planner (utm/strategic_planner.py, StrategicPlanner(..., wires=...)).

In Indian streets power, cable TV and internet lines hang along almost every road, between the poles at its
edges and across it to the houses. They are thin and hard to see from a drone, so a UTM keeps flights out of
them by booking: a Wire is a corridor (within `half` m of a road's centreline) between z_lo and z_hi m.
The Planner then (1) does not route a flight along or across a corridor on a layer that reaches into
[z_lo, z_hi], and (2) does not let a flight climb from or descend to a pad under a wire through that band
(it may still cruise below it).

Default band (CEA (Measures relating to Safety and Electric Supply) Regulations 2023, lowest conductor of
11 kV and service lines: 6.5 m across a street, 5.8 m along it, 4.6 m elsewhere): from 4.6 m (sagging
and low lines) to 11 m (the top of an 11 m pole).

    wires = wires_from_roads(json.load(open('dashboard/osm_roads.json'))['roads'], offset=(73, -230))
    wires += wires_across_open(open_at, bounds, 3, np.random.RandomState(0))   # lines over open plots too
    sky = StrategicPlanner(layout, bounds, wires=wires)
"""

from dataclasses import dataclass

import numpy as np

Z_LO_M = 4.6                      # m: lowest conductor allowed anywhere (CEA 2023, 11 kV and service lines)
Z_HI_M = 11.0                     # m: top of an 11 m pole
EDGE_M = 1.0                      # m beyond the road's edge: poles stand at the edge, service drops go to the houses
NO_WIRES = frozenset({'footway', 'path', 'steps', 'cycleway', 'pedestrian'})   # kinds of way with no poles


@dataclass(frozen=True)
class Wire:
    points: tuple                 # ((x, y), ...) the road's centreline, local metres
    half: float                   # m: half-width of the corridor
    z_lo: float = Z_LO_M
    z_hi: float = Z_HI_M

    def reaches(self, lo, hi):
        """The band overlaps heights [lo, hi)."""
        return lo < self.z_hi and hi > self.z_lo

    def distance(self, xy):
        """m from xy to the centreline."""
        p = np.asarray(xy, dtype=float)
        pts = np.asarray(self.points, dtype=float)
        a, b = pts[:-1], pts[1:]
        ab = b - a
        t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0.0, 1.0)
        return float(np.min(np.linalg.norm(p - (a + t[:, None] * ab), axis=1)))

    def covers(self, xy):
        return self.distance(xy) < self.half

    def boxes(self, height=1e3):
        """The corridor as oriented boxes, one per segment (envs/scenario_manager.py layout format), for the
        Planner's route grid of a layer the band reaches into."""
        out = []
        pts = np.asarray(self.points, dtype=float)
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            n = float(np.hypot(*d))
            if n < 1e-9:
                continue
            c = 0.5 * (a + b)
            out.append({'type': 'box', 'center': [float(c[0]), float(c[1])], 'half': [n / 2 + self.half, self.half],
                        'yaw': float(np.arctan2(d[1], d[0])), 'height': float(height)})
        return out


def wires_from_roads(roads, offset=(0.0, 0.0), edge_m=EDGE_M, z_lo=Z_LO_M, z_hi=Z_HI_M, skip=NO_WIRES):
    """A Wire along every road of the dashboard's road file (dashboard/osm_roads.json 'roads': {'k': kind,
    'w': width m, 'p': [[x, y], ...]} in the full E-City frame); offset moves them into the map's frame
    (the 50 m crop: (+73, -230))."""
    off = np.asarray(offset, dtype=float)
    return [Wire(tuple(map(tuple, np.asarray(r['p'], dtype=float) + off)), float(r['w']) / 2 + edge_m, z_lo, z_hi)
            for r in roads if r.get('k') not in skip and len(r['p']) >= 2]


FIELD_HALF_M = 1.5                # m: an 11 kV line across open ground: conductors on a ~1.3 m crossarm, plus a margin


def wires_across_open(open_at, bounds, n, rng, min_len=20.0, step=0.5, half=FIELD_HALF_M, z_lo=Z_LO_M,
                      z_hi=Z_HI_M, spacing=10.0, tries=200):
    """Up to n straight lines across open ground (not along a street): in Indian suburbs 11 kV and LT lines also
    run straight over empty plots and fields, on their own poles. open_at(x, y) -> True where a line may pass
    (no building; streets may be crossed). Each line: from a random open point, the direction (of 16, slightly
    jittered) with the longest open run both ways, kept if at least min_len m long and its start is more than
    `spacing` m from the lines already made. rng: numpy RandomState. Returns Wires."""
    (x0, x1), (y0, y1) = bounds
    inside = lambda x, y: x0 <= x <= x1 and y0 <= y <= y1
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if not open_at(x, y) or any(w.distance((x, y)) < spacing for w in out):
            continue
        best = None
        for k in range(16):
            a = np.pi * k / 16 + rng.uniform(0.0, 0.1)
            d = np.array([np.cos(a), np.sin(a)])
            ends = []
            for sg in (1.0, -1.0):
                L = 0.0
                while True:
                    q = (x + sg * d[0] * (L + step), y + sg * d[1] * (L + step))
                    if not inside(*q) or not open_at(*q):
                        break
                    L += step
                ends.append(L)
            if best is None or sum(ends) > best[0]:
                best = (sum(ends), d, ends)
        L, d, (fwd, back) = best
        if L >= min_len:
            a, b = np.array([x, y]) - d * back, np.array([x, y]) + d * fwd
            out.append(Wire((tuple(map(float, a)), tuple(map(float, b))), half, z_lo, z_hi))
    return out


WIRE_RADIUS_M = 0.01              # m: a cable or service wire (about 2 cm thick)


def wire_segments(lines, rng, z_range=(3.0, 6.0), sag_range=(0.3, 0.8), pieces=8):
    """Hidden wires as 3D line pieces, (M, 2, 3): each 2D line ((x, y), (x, y)) (e.g. Wire.points from
    wires_across_open) is strung between poles at its two ends at a height drawn from z_range and sags by a
    depth drawn from sag_range in the middle (a parabola, `pieces` straight pieces). rng: numpy RandomState."""
    out = []
    for (a, b) in lines:
        a, b = np.asarray(a, float), np.asarray(b, float)
        z, s = rng.uniform(*z_range), rng.uniform(*sag_range)
        t = np.linspace(0.0, 1.0, pieces + 1)
        pts = np.column_stack([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z - 4.0 * s * t * (1.0 - t)])
        out += [(pts[k], pts[k + 1]) for k in range(pieces)]
    return np.asarray(out, dtype=float).reshape(-1, 2, 3)


def distance_to_segments(segs, points):
    """m from each point (N, 3) to the nearest of the 3D line pieces segs (M, 2, 3); inf if there are none."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    segs = np.asarray(segs, dtype=float).reshape(-1, 2, 3)
    if len(segs) == 0:
        return np.full(len(points), np.inf)
    a, ab = segs[:, 0], segs[:, 1] - segs[:, 0]                                 # (M, 3)
    ap = points[:, None, :] - a[None]                                           # (N, M, 3)
    t = np.clip(np.einsum('nmj,mj->nm', ap, ab) / np.maximum(np.einsum('mj,mj->m', ab, ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(ap - t[..., None] * ab[None], axis=2).min(axis=1)


def wire_from_points(points, half=FIELD_HALF_M, z_pad=1.0, min_len=0.5):
    """A Wire for the Planner's map from wire points a drone reported (the wire guard's shared reports,
    modules/wire_guard.py): the straight stretch they cover (end to end along their main direction), `half` m
    either side, its band from the lowest point - z_pad to the highest + z_pad. None for too few points or a
    stretch shorter than min_len (m)."""
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return None
    c = p[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(p[:, :2] - c, full_matrices=False)
    u = vt[0]
    t = (p[:, :2] - c) @ u
    if t.max() - t.min() < min_len:
        return None
    a, b = c + t.min() * u, c + t.max() * u
    return Wire((tuple(map(float, a)), tuple(map(float, b))), half, float(p[:, 2].min() - z_pad),
                float(p[:, 2].max() + z_pad))


def under_wires(wires, xy):
    """The wires whose corridor covers xy."""
    return [w for w in wires if w.covers(xy)]
