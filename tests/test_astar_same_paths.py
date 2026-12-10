"""envs/route_planner.astar was rewritten for speed (flat indices, plain lists) on 9 Dec 2026, after the paper code
was frozen. It must return exactly the paths of the version every paper result was made with, kept here as
_astar_ref (copied unchanged), on many random maps: open, cluttered, mazes with corners, unreachable goals."""
import heapq
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import envs.route_planner as rp  # noqa: E402
from envs.route_planner import SQRT2, STEPS, Grid, astar  # noqa: E402

MODES = [False] + ([True] if rp._astar_jit is not None else [])   # plain Python, and compiled when numba is there


@pytest.fixture(params=MODES, ids=lambda j: 'jit' if j else 'python')
def jit(request, monkeypatch):
    monkeypatch.setattr(rp, 'USE_JIT', request.param)
    return request.param


def _astar_ref(grid, start, goal):
    occ, (ny, nx) = grid.occ, grid.shape
    if occ[start] or occ[goal]:
        return None

    def h(c):
        dy, dx = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return (dx + dy) + (SQRT2 - 2) * min(dx, dy)

    g = {start: 0.0}
    parent = {start: None}
    heap = [(h(start), 0, start)]
    tie = 0
    closed = set()
    while heap:
        _, _, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        closed.add(cur)
        cy, cx = cur
        for dy, dx, w in STEPS:
            ny_, nx_ = cy + dy, cx + dx
            if not (0 <= ny_ < ny and 0 <= nx_ < nx) or occ[ny_, nx_]:
                continue
            if dy and dx and (occ[cy + dy, cx] or occ[cy, cx + dx]):
                continue
            nxt = (ny_, nx_)
            cand = g[cur] + w
            if cand < g.get(nxt, np.inf):
                g[nxt] = cand
                parent[nxt] = cur
                tie += 1
                heapq.heappush(heap, (cand + h(nxt), tie, nxt))
    return None


def _grid(occ):
    ny, nx = occ.shape
    return Grid(occ, np.arange(nx) * 0.5, np.arange(ny) * 0.5, 0.5)


def _cells(rng, occ, n):
    free = np.argwhere(~occ)
    return [tuple(int(v) for v in free[i]) for i in rng.integers(0, len(free), n)]


def test_same_paths_as_the_frozen_version_on_random_maps(jit):
    rng = np.random.default_rng(0)
    checked = found = 0
    for trial in range(600):
        ny, nx = int(rng.integers(5, 60)), int(rng.integers(5, 60))
        occ = rng.random((ny, nx)) < rng.choice([0.0, 0.1, 0.25, 0.4])
        if trial % 3 == 0:                       # walls with gaps: long detours, many equal-cost ties
            for r in range(2, ny - 1, 4):
                occ[r, :] = True
                occ[r, rng.integers(0, nx)] = False
        if (~occ).sum() < 2:
            continue
        grid = _grid(occ)
        for s, g in zip(_cells(rng, occ, 4), _cells(rng, occ, 4)):
            ref, new = _astar_ref(grid, s, g), astar(grid, s, g)
            assert ref == new, (trial, s, g)
            checked += 1
            found += ref is not None
    assert checked > 1600 and 0 < found < checked     # reachable and unreachable goals both seen


def test_blocked_ends_and_start_equal_goal(jit):
    occ = np.zeros((6, 6), dtype=bool)
    occ[2, 2] = True
    grid = _grid(occ)
    assert astar(grid, (2, 2), (0, 0)) is None and astar(grid, (0, 0), (2, 2)) is None
    assert astar(grid, (1, 1), (1, 1)) == _astar_ref(grid, (1, 1), (1, 1)) == [(1, 1)]
    s, g = (np.int64(0), np.int64(5)), (np.int64(5), np.int64(0))      # numpy cell indices, as snap() gives
    assert astar(grid, s, g) == _astar_ref(grid, s, g)
