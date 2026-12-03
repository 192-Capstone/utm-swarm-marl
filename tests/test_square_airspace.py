"""
test_square_airspace.py
-----------------------
The square-grid baseline for the H3 airspace (envs/airspace.py SquareAirspace) and the planner's
cell_shape switch (utm/strategic_planner.py).

  A. Geometry: same area as the H3 cell, cell / centre / boundary agree, rotation and origin, the
     disk, and k_for_radius covers every point within the radius.
  B. Areas: cells_in_polygon with and without cover, obstacles fully covered, small ones get a cell.
  C. Safety, for BOTH shapes: the planner's reservation around a drone covers every point within its
     separation radius (otherwise two bookings could look free and still be too close).
  D. The planner with square cells: crossing flights resolved, never double-booked, deterministic,
     and the H3 default unchanged.

Run: python -m pytest tests/test_square_airspace.py -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

h3 = pytest.importorskip('h3')

from envs.airspace import Airspace, SquareAirspace, make_airspace       # noqa: E402
from utm.strategic_planner import FlightPlan, Settings, StrategicPlanner  # noqa: E402

B = ((-25.0, 25.0), (-25.0, 25.0))
ROTATIONS = [0.0, 17.0, 30.0, 45.0]


def no_double_booking(sky):
    for key, ivs in sky.ledger.items():
        for i, (lo1, hi1, f1) in enumerate(ivs):
            for lo2, hi2, f2 in ivs[i + 1:]:
                if f1 != f2:
                    assert not (lo1 < hi2 and lo2 < hi1), (key, f1, f2)


def polygon_area(pts):
    p = np.asarray(pts)
    return 0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


# --------------------------------------------------------------------------------------------- A
@pytest.mark.parametrize('res', [12, 13, 15])
def test_same_area_as_the_h3_cell(res):
    hexs, sq = Airspace(resolution=res), SquareAirspace(resolution=res)
    hex_area = polygon_area(hexs.boundary(hexs.cell(0.0, 0.0)))
    sq_area = polygon_area(sq.boundary(sq.cell(0.0, 0.0)))
    assert abs(sq_area / hex_area - 1) < 0.01
    assert abs(sq.corner_distance() - sq.side() / math.sqrt(2)) < 1e-12
    assert hexs.edge_length() < hexs.corner_distance() < 1.1 * hexs.edge_length()


@pytest.mark.parametrize('rot', ROTATIONS)
def test_cell_centre_boundary_agree(rot):
    sq = SquareAirspace(resolution=15, rotation_deg=rot, origin=(0.3, -0.7))
    rng = np.random.default_rng(0)
    pts = rng.uniform(-30, 30, (500, 2))
    ids = sq.cells(pts)
    for (x, y), c in zip(pts, ids):
        assert sq.cell(x, y) == c
        cx, cy = sq.center(c)
        assert sq.cell(cx, cy) == c                                  # the centre is in its own cell
        assert math.hypot(x - cx, y - cy) <= sq.corner_distance() + 1e-9
        corners = np.array(sq.boundary(c))
        assert len(corners) == 4 and abs(polygon_area(corners) - sq.side() ** 2) < 1e-9
        sides = np.linalg.norm(np.diff(np.vstack([corners, corners[:1]]), axis=0), axis=1)
        assert np.allclose(sides, sq.side())


def test_rotation_turns_the_grid():
    plain, turned = SquareAirspace(resolution=15), SquareAirspace(resolution=15, rotation_deg=30)
    c0 = np.array(plain.boundary(plain.cell(0.1, 0.1)))
    c1 = np.array(turned.boundary(turned.cell(0.1, 0.1)))
    a0 = math.degrees(math.atan2(*(c0[1] - c0[0])[::-1]))
    a1 = math.degrees(math.atan2(*(c1[1] - c1[0])[::-1]))
    assert abs(a0) < 1e-9 and abs(a1 - 30) < 1e-9


def test_disk_is_the_block_around_the_cell():
    sq = SquareAirspace(resolution=15)
    c = sq.cell(0.2, 0.2)
    assert sq.disk(c, 0) == {c} and len(sq.disk(c, 1)) == 9 and len(sq.disk(c, 3)) == 49
    assert sq.disk(c, 1) <= sq.disk(c, 2)


@pytest.mark.parametrize('rot', ROTATIONS)
def test_k_for_radius_covers_the_radius(rot):
    sq = SquareAirspace(resolution=15, rotation_deg=rot)
    rng = np.random.default_rng(1)
    for radius in (0.3, 1.0, 2.1, 5.0):
        k = sq.k_for_radius(radius)
        for _ in range(300):
            x, y = rng.uniform(-20, 20, 2)
            a = rng.uniform(0, 2 * math.pi)
            d = radius * math.sqrt(rng.uniform())
            assert sq.cell(x + d * math.cos(a), y + d * math.sin(a)) in sq.disk(sq.cell(x, y), k)


# --------------------------------------------------------------------------------------------- B
@pytest.mark.parametrize('rot', ROTATIONS)
def test_polygon_cells(rot):
    sq = SquareAirspace(resolution=15, rotation_deg=rot)
    box = [(-3.0, -2.0), (4.0, -2.0), (4.0, 3.0), (-3.0, 3.0)]
    inner, cover = sq.cells_in_polygon(box), sq.cells_in_polygon(box, cover=True)
    assert inner < cover
    poly = np.array(box)
    for c in inner:                                                  # centre inside
        x, y = sq.center(c)
        assert -3 <= x <= 4 and -2 <= y <= 3
    rng = np.random.default_rng(2)
    pts = np.column_stack([rng.uniform(-3, 4, 3000), rng.uniform(-2, 3, 3000)])
    assert set(sq.cells(pts)) <= cover                               # every point of the box is covered
    assert abs(len(inner) * sq.side() ** 2 - polygon_area(poly)) < 0.25 * polygon_area(poly)


def test_obstacles_are_covered_and_tiny_ones_get_a_cell():
    sq = SquareAirspace(resolution=15, rotation_deg=17)
    rng = np.random.default_rng(3)
    pillar = {'type': 'pillar', 'center': (2.0, -1.0), 'radius': 1.3}
    box = {'type': 'box', 'center': (-4.0, 3.0), 'half': (2.0, 0.7), 'yaw': 0.6}
    for ob in (pillar, box):
        cells = sq.cells_for_obstacle(ob)
        for _ in range(2000):
            if ob['type'] == 'pillar':
                a, d = rng.uniform(0, 2 * math.pi), ob['radius'] * math.sqrt(rng.uniform())
                p = (ob['center'][0] + d * math.cos(a), ob['center'][1] + d * math.sin(a))
            else:
                u, v = rng.uniform(-1, 1, 2) * ob['half']
                c, s = math.cos(ob['yaw']), math.sin(ob['yaw'])
                p = (ob['center'][0] + c * u - s * v, ob['center'][1] + s * u + c * v)
            assert sq.cell(*p) in cells
    tiny = {'type': 'pillar', 'center': (0.37, 0.41), 'radius': 0.01}
    assert sq.cells_for_obstacle(tiny, cover=False) == {sq.cell(0.37, 0.41)}


def test_make_airspace():
    assert type(make_airspace('h3', resolution=14, rotation_deg=30)) is Airspace
    sq = make_airspace('square', resolution=14, rotation_deg=30)
    assert isinstance(sq, SquareAirspace) and sq.rotation_deg == 30
    with pytest.raises(ValueError):
        make_airspace('triangle')


# --------------------------------------------------------------------------------------------- C
CASES = [('h3', 0.0)] + [('square', r) for r in ROTATIONS]


@pytest.mark.parametrize('cover', ['corner', 'exact'])
@pytest.mark.parametrize('shape,rot', CASES)
def test_reservation_covers_the_separation_radius(shape, rot, cover):
    """Every point within the planner's radius of the drone lies in a cell it reserves."""
    sky = StrategicPlanner([], B, Settings(cell_shape=shape, cell_rotation_deg=rot, cover=cover))
    R = sky.s.radius
    rng = np.random.default_rng(4)
    for _ in range(300):
        x, y = rng.uniform(-20, 20, 2)
        reserved = set(sky.cells_near(x, y))
        a = rng.uniform(0, 2 * np.pi, 200)
        d = R * np.sqrt(rng.uniform(size=200))
        pts = np.column_stack([x + d * np.cos(a), y + d * np.sin(a)])
        assert set(sky.sky.cells(pts)) <= reserved, (shape, rot, x, y)


@pytest.mark.parametrize('shape,rot', CASES)
def test_exact_cover_keeps_only_cells_that_touch_the_disk(shape, rot):
    """'exact' reserves a subset of 'corner', and every cell it keeps really comes within the radius
    (checked against dense samples of the cell); every cell 'exact' drops is really further away."""
    quick = StrategicPlanner([], B, Settings(cell_shape=shape, cell_rotation_deg=rot))
    exact = StrategicPlanner([], B, Settings(cell_shape=shape, cell_rotation_deg=rot, cover='exact'))
    R = quick.s.radius
    rng = np.random.default_rng(7)
    fewer = 0
    for _ in range(40):
        x, y = rng.uniform(-20, 20, 2)
        q, e = set(quick.cells_near(x, y)), set(exact.cells_near(x, y))
        assert e <= q
        fewer += len(q) - len(e)
        for c in q:
            poly = np.asarray(exact.sky.boundary(c))
            w = rng.dirichlet(np.ones(len(poly)), 400) @ poly           # points inside the cell
            edge = np.concatenate([a + np.linspace(0, 1, 50)[:, None] * (b - a)
                                   for a, b in zip(poly, np.roll(poly, -1, axis=0))])
            d = np.min(np.hypot(*(np.vstack([w, edge]) - (x, y)).T))
            if c in e:
                assert d <= R + 0.02, (c, d)
            else:
                assert d > R - 1e-9, (c, d)
    assert fewer > 0                                                    # 'corner' does keep extra cells


def test_cover_setting_is_checked():
    with pytest.raises(ValueError):
        StrategicPlanner([], B, Settings(cover='loose'))


# --------------------------------------------------------------------------------------------- D
@pytest.mark.parametrize('rot', ROTATIONS)
def test_square_planner_resolves_crossings_and_never_double_books(rot):
    sky = StrategicPlanner([], B, Settings(cell_shape='square', cell_rotation_deg=rot))
    a = sky.submit(FlightPlan('A', (-15, 0), (15, 0)))
    b = sky.submit(FlightPlan('B', (0, -15), (0, 15)))
    assert a.status == b.status == 'approved'
    assert b.delay > 0 or b.layer != 0
    assert all(k[0].startswith('sq15:') for k in a.reservation)
    rng = np.random.default_rng(5)
    for i in range(25):
        s, g = rng.uniform(-20, 20, 2), rng.uniform(-20, 20, 2)
        sky.submit(FlightPlan(f'R{i}', tuple(s), tuple(g), t_earliest=float(rng.uniform(0, 30))))
    no_double_booking(sky)


def test_square_planner_is_deterministic_and_h3_default_unchanged():
    def run(**kw):
        sky = StrategicPlanner([], B, Settings(**kw))
        rng = np.random.default_rng(6)
        out = []
        for i in range(15):
            s, g = rng.uniform(-20, 20, 2), rng.uniform(-20, 20, 2)
            d = sky.submit(FlightPlan(f'R{i}', tuple(s), tuple(g), t_earliest=float(rng.uniform(0, 20))))
            out.append((d.status, d.layer, d.delay))
        return out, sky
    assert run(cell_shape='square')[0] == run(cell_shape='square')[0]
    default, sky = run()
    assert default == run(cell_shape='h3')[0]
    assert type(sky.sky) is Airspace and all(not k[0].startswith('sq') for k in sky.ledger)
