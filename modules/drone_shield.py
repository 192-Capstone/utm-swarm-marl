"""
drone_shield.py
---------------
A last-moment give-way rule for the learned pilot (a "shield"). In dense depot traffic the learned pilot
sometimes fails a plain two-drone meeting at the same height, although the other drone was in its
neighbour slots seconds before (the depot crash check). The rule is not another pilot: it is the rules of
the air's head-on rule (ICAO Annex 2, 3.2.2.2: both alter course to the right), applied for a moment. The
learned pilot keeps flying; only while another drone is about to come too close, its command is changed:
    stop closing   the part of the command towards the other drone is removed
    give way       evade_ms to the right of the line to the other drone is added, unless the drone's own LiDAR
                   ring sees an obstacle within wall_m on that side (within 30 deg of it): then it only stops
                   closing (the other drone still gives way), so the rule never pushes it into a building
Both drones apply the same rule, so they move apart without talking to each other (head-on: each goes to
its own right; a drone that is passed slides right too). The command is then capped at v_max. When the
meeting is over (hold_s after the last threat), the pilot has full control again. Order: policy ->
goal-hold -> shield. Height is left to the pilot.

Honest inputs: the drone's own observation only, the same neighbour slots the learned pilot sees (with the
same Remote ID delay, noise and drops when those are on) and its LiDAR ring (ray 0 towards the goal,
counter-clockwise, envs/lidar.py). Nothing is read from the true states.

Per drone, every step, for each neighbour slot (relative position p, relative velocity v, both
neighbour minus own):
    closest approach   t* = clamp(-(p . v) / |v|^2, 0, horizon_s), keeping both velocities
    threat             the horizontal miss |p_h + v_h t*| is under miss_m and the height difference at t*,
                       |p_z + v_z t*|, is under vertical_m; or the drone is already within near_m
                       horizontally and vertical_m in height
    active             a threat now, or one within the last hold_s (so control does not flicker); the rule
                       gives way to the most urgent threat seen (the soonest closest approach)

Config (block 'shield', all optional):
    shield:
      horizon_s: 2.0      # s, how far ahead a meeting is looked for
      miss_m: 1.0         # m, a predicted horizontal miss under this is a threat
      near_m: 0.8         # m, already this close horizontally: a threat whatever the motion
      vertical_m: 0.6     # m, drones further apart in height are no threat
      hold_s: 0.5         # s, keep giving way this long after the last threat
      evade_ms: 1.0       # m/s to the right while giving way
      wall_m: 1.2         # m, no sideways step towards an obstacle closer than this
      wall_guard_m: 0.0   # m, wall guard (0: off): every step, for every LiDAR ring ray that sees an obstacle
                          #   closer than this, the part of the command towards it is removed, so the drone
                          #   never closes on a wall (a route hugging a wall, drift while climbing, a dodge)

The wall guard is separate from giving way: it acts on every drone at every step, whether or not another
drone is near, and only ever removes motion towards a wall (it never adds any).
"""

import numpy as np

DEFAULTS = {'horizon_s': 2.0, 'miss_m': 1.0, 'near_m': 0.8, 'vertical_m': 0.6, 'hold_s': 0.5, 'evade_ms': 1.0,
            'wall_m': 1.2, 'wall_guard_m': 0.0}
SIDE_DEG = 30.0                   # rays within this of the sideways direction are checked for walls


def _as_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def threats(nb_pos, nb_vel, empty, horizon_s, miss_m, near_m, vertical_m):
    """Per drone: the slot of its most urgent threat (soonest closest approach), -1 for none.
    nb_pos, nb_vel (n, k, 3): neighbour minus own, m and m/s; empty (n, k): empty slots."""
    n = nb_pos.shape[0]
    if nb_pos.ndim != 3 or nb_pos.shape[1] == 0:
        return np.full(n, -1)
    vv = np.einsum('nkj,nkj->nk', nb_vel, nb_vel)
    t = np.where(vv > 1e-9, -np.einsum('nkj,nkj->nk', nb_pos, nb_vel) / np.maximum(vv, 1e-9), 0.0)
    t = np.clip(t, 0.0, horizon_s)
    at = nb_pos + nb_vel * t[..., None]
    miss = np.linalg.norm(at[..., :2], axis=2)
    soon = (miss < miss_m) & (np.abs(at[..., 2]) < vertical_m)
    now = (np.linalg.norm(nb_pos[..., :2], axis=2) < near_m) & (np.abs(nb_pos[..., 2]) < vertical_m)
    hit = (soon | now) & ~empty
    t = np.where(hit, t, np.inf)
    return np.where(hit.any(axis=1), t.argmin(axis=1), -1)


def right_of(rel_xy):
    """Unit vector to the right of the line to rel_xy."""
    u = np.asarray(rel_xy, float) / max(float(np.hypot(*rel_xy)), 1e-9)
    return np.array([u[1], -u[0]])


def clearance(ring, yaw, direction, lidar_range, side_deg=SIDE_DEG):
    """m to the nearest LiDAR hit within side_deg of the horizontal `direction` (inf: none). ring: proximity
    per ray (1 - d / range, 0 = no hit), ray 0 at heading yaw, counter-clockwise."""
    n = len(ring)
    a = yaw + 2.0 * np.pi * np.arange(n) / n
    off = np.abs((a - np.arctan2(direction[1], direction[0]) + np.pi) % (2.0 * np.pi) - np.pi)
    hit = (np.asarray(ring) > 0.0) & (off <= np.radians(side_deg))
    return float(((1.0 - np.asarray(ring)[hit]) * lidar_range).min()) if hit.any() else np.inf


def wall_guard(cmd_xy, ring, yaw, lidar_range, guard_m):
    """The horizontal command with the part towards every obstacle the ring sees within guard_m removed
    (closest first). ring: proximity per ray (1 - d / range, 0 = no hit), ray 0 at heading yaw, counter-clockwise.
    Returns (command, guarded?)."""
    ring = np.asarray(ring, float)
    d = np.where(ring > 0.0, (1.0 - ring) * lidar_range, np.inf)
    v = np.asarray(cmd_xy, float).copy()
    hit = False
    for k in np.argsort(d):
        if d[k] >= guard_m:
            break
        a = yaw + 2.0 * np.pi * k / len(ring)
        u = np.array([np.cos(a), np.sin(a)])
        closing = float(v @ u)
        if closing > 0.0:
            v = v - closing * u
            hit = True
    return v, hit


def give_way(cmd_xy, rel_xy, evade_ms, v_max):
    """The pilot's horizontal command with the part towards the other drone (at rel_xy) removed and
    evade_ms to the right of the line to it added (evade_ms 0: only stop closing), capped at v_max."""
    d = float(np.hypot(*rel_xy))
    if d < 1e-6:
        return np.asarray(cmd_xy, float)
    u = np.asarray(rel_xy, float) / d
    v = np.asarray(cmd_xy, float)
    v = v - max(0.0, float(v @ u)) * u                 # stop closing
    v = v + evade_ms * right_of(u)                      # to the right of the line of sight
    s = float(np.hypot(*v))
    return v * (v_max / s) if s > v_max else v


class DroneShieldPolicy:
    """Wraps a policy (the learned pilot, after goal-hold). act(obs, env, n) -> actions, like the policies
    it wraps."""

    def __init__(self, inner, config):
        block = dict(config.get('shield') or {})
        block.pop('enabled', None)
        unknown = set(block) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"shield has unknown settings: {sorted(unknown)}")
        cfg = {**DEFAULTS, **block}
        for k in DEFAULTS:
            setattr(self, k, float(cfg[k]))
        if min(self.horizon_s, self.miss_m, self.vertical_m, self.evade_ms) <= 0 or self.near_m < 0 \
                or self.hold_s < 0 or self.wall_guard_m < 0:
            raise ValueError("shield: horizon_s, miss_m, vertical_m and evade_ms must be positive, "
                             "near_m, hold_s and wall_guard_m >= 0")
        self.inner = inner
        self.dt = float(config['environment'].get('control_timestep', 0.032))
        self.v_max = float(config['environment'].get('v_max', 2.0))
        self.last = self.rel = self.active = None    # per drone: s since its last threat; the line to it
        self._episode = None
        self.stats = {'drone_steps': 0, 'shield_steps': 0, 'takeovers': 0, 'wall_steps': 0, 'wall_guard_steps': 0}
        self._yaw = {}                # last ring heading per drone

    def __getattr__(self, name):
        if name == 'inner':
            raise AttributeError(name)
        return getattr(self.inner, name)

    def act(self, obs, env, n_agents):
        actions = self.inner.act(obs, env, n_agents)
        episode = getattr(env, 'episode_index', None)
        if self.last is None or len(self.last) != n_agents or episode != self._episode:
            self.last = np.full(n_agents, np.inf)
            self.rel = np.zeros((n_agents, 2))
            self.active = np.zeros(n_agents, dtype=bool)
            self._episode = episode
        proc = env.obs_processor
        ns = _as_numpy(obs['neighbor_states']).astype(np.float64)
        empty = _as_numpy(obs['neighbor_mask']).astype(bool)
        if ns.ndim == 3 and ns.shape[1] > 0:
            pos = ns[..., :3] * proc.neighbor_pos_scale
            slot = threats(pos, ns[..., 3:6] * proc.neighbor_vel_scale, empty,
                           self.horizon_s, self.miss_m, self.near_m, self.vertical_m)
        else:
            pos, slot = None, np.full(n_agents, -1)
        hit = slot >= 0
        for i in np.flatnonzero(hit):
            self.rel[i] = pos[i, slot[i], :2]
        self.last = np.where(hit, 0.0, self.last + self.dt)
        was = self.active
        self.active = self.last <= self.hold_s
        if self.active.any():
            lf = _as_numpy(obs['local_fixed']).astype(np.float64)
            goal = lf[:, 9:11]
            ring = lf[:, 42:42 + proc.ring_rays] if getattr(proc, 'ring_rays', 0) else None
        for i in np.flatnonzero(self.active):
            k = f'drone_{i}'
            a = [float(x) for x in actions[k]]
            evade = self.evade_ms
            if ring is not None:
                if goal[i] @ goal[i] >= 1e-8:
                    self._yaw[i] = float(np.arctan2(goal[i, 1], goal[i, 0]))
                if clearance(ring[i], self._yaw.get(i, 0.0), right_of(self.rel[i]), env.lidar_range) < self.wall_m:
                    evade = 0.0
                    self.stats['wall_steps'] += 1
            a[:2] = give_way(a[:2], self.rel[i], evade, self.v_max).tolist()
            actions[k] = a
        if self.wall_guard_m > 0 and getattr(proc, 'ring_rays', 0):
            lf = _as_numpy(obs['local_fixed']).astype(np.float64)
            goal, ring = lf[:, 9:11], lf[:, 42:42 + proc.ring_rays]
            for i in range(n_agents):
                k = f'drone_{i}'
                if k not in actions:
                    continue
                if goal[i] @ goal[i] >= 1e-8:
                    self._yaw[i] = float(np.arctan2(goal[i, 1], goal[i, 0]))
                a = [float(x) for x in actions[k]]
                v, hit = wall_guard(a[:2], ring[i], self._yaw.get(i, 0.0), env.lidar_range, self.wall_guard_m)
                if hit:
                    a[:2] = v.tolist()
                    actions[k] = a
                    self.stats['wall_guard_steps'] += 1
        self.stats['drone_steps'] += n_agents
        self.stats['shield_steps'] += int(self.active.sum())
        self.stats['takeovers'] += int((self.active & ~was).sum())
        return actions
