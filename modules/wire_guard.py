"""
wire_guard.py
-------------
A wire guard for wires nobody planned for (step 2 of wire sensing). The Planner keeps flights out of the
wire band of the wires it knows (utm/wires.py); a wire it does not know (a new line, a cable at an unexpected
height: --hidden-wires in scripts/eval_layered.py) is only avoided if the drone itself sees it. Thin wires
are close to invisible to the LiDAR ring and to cameras; the sensor this guard models is a small forward
mmWave radar, the kind recent work fits to drones for exactly this (arXiv 2602.03229 detects a 1.2 mm wire
about 10 m ahead and 7 m to the sides; Malle et al., IEEE Access 2022, power lines from onboard mmWave).

The sensor (not the truth): every scan_s, per flying drone, the wire points within range_m and inside its
forward cone (fov_deg either side of its heading, vfov_deg up and down) are visible; each wire piece that
is visible is detected with probability p_detect (a miss is a whole piece missed in that scan), its visible
points are shifted by one noise offset (noise_m per axis) and become known latency_s later. A drone
remembers what it has seen for the rest of the flight. Heading: its horizontal velocity, or (hovering)
towards its carrot. The guard never reads a wire point the sensor has not reported. Own position and
velocity: the drone's own (noisy) state, as the bird guard uses (env.last_obs_raw).

The rule, per drone with known wire points:
    on its path     a known point within lateral_m horizontally of the stretch the drone covers in horizon_s
                    (its horizontal velocity; from where it is now)
    in the way      such a point within clear_m of its height
    pass height     over the highest point on its path + clear_m + margin_m, or under the lowest - (clear_m +
                    margin_m), whichever is nearer its height now; under only if that stays above z_floor_m, over
                    only below z_ceiling_m (none: it only stops). The side (over / under) is kept once chosen; the
                    height is worked out every step from the wire points on its path then
    command         the pass height is a limit, not a set height: passing over, the drone may not go below it
                    (vz at least gain * (pass height - z), capped at vz_max: it climbs there), passing under, not
                    above it (it drops there, and may still go lower, e.g. to land on a pad under the wire); the
                    pilot keeps its own vz otherwise. While still in the way, the
                    part of its horizontal command towards the nearest such point is removed (it does not
                    fly on into the wire while it climbs or drops)
    release         hold_s after nothing known is on its path any more: the pilot has full control again
Order: policy -> goal-hold -> (bird guard) -> (give-way rule) -> wire guard: a wire strike is never
survivable, so the guard has the last word on height while active.

Config (block 'wire_guard', all optional):
    wire_guard:
      range_m: 10.0     # m the radar sees
      fov_deg: 35.0     # either side of the heading (about 7 m to the side at 10 m)
      vfov_deg: 25.0    # up and down
      scan_s: 0.1       # s between scans
      p_detect: 0.9     # a visible wire piece is detected in a scan with this probability
      latency_s: 0.1    # s from scan to known
      noise_m: 0.1      # m, the detected points' offset per axis (one per piece and scan)
      spacing_m: 0.25   # m between the points the wires are sampled at
      clear_m: 1.0      # m of height kept from a wire
      lateral_m: 1.2    # m, a wire point this close to the drone's path is on it
      margin_m: 0.2     # m beyond clear_m the pass height is set (so a drone there is clearly out of the way)
      horizon_s: 3.0    # s of path looked at
      z_floor_m: 1.0    # never pass under a wire lower than this
      z_ceiling_m: 20.0 # never climb over above this
      vz_max: 1.0       # m/s
      gain: 1.5         # 1/s
      hold_s: 0.5       # s
      share: false      # step 3: report what is seen to the UTM, which passes it on to every drone
      share_s: 1.0      # s from known on the drone that saw it to known on all the others (telemetry + UTM)

Sharing (share: true): a drone that detects wire points reports them (as it knows them: with its noise); share_s
after they became known to it, every other drone that does not know those points yet knows them too, whether or
not its own radar has seen them (a wire it would miss, or one above its pad while it climbs). The reports are kept
in self.reports [(t known to all, points (k, 3))]: what the UTM learns (utm/wires.py wire_from_points turns them
into a Wire for the Planner's map).
"""

import numpy as np

DEFAULTS = {'range_m': 10.0, 'fov_deg': 35.0, 'vfov_deg': 25.0, 'scan_s': 0.1, 'p_detect': 0.9,
            'latency_s': 0.1, 'noise_m': 0.1, 'spacing_m': 0.25, 'clear_m': 1.0, 'lateral_m': 1.2,
            'horizon_s': 3.0, 'margin_m': 0.2, 'z_floor_m': 1.0, 'z_ceiling_m': 20.0, 'vz_max': 1.0, 'gain': 1.5, 'hold_s': 0.5,
            'share': 0.0, 'share_s': 1.0}
PARKED_Z = 1.0e3                  # parked drones sit far away (adapter.park)
MOVING_MS = 0.3                   # m/s, slower than this the heading is towards the carrot
NONE, OVER, UNDER, STOP = 0, 1, -1, 2


def sample_wires(segs, spacing):
    """Points along the wire pieces (M, 2, 3), about spacing apart, ends included, and the piece of each."""
    pts, piece = [], []
    for m, (a, b) in enumerate(np.asarray(segs, float)):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        t = np.linspace(0.0, 1.0, k + 1)[:, None]
        pts.append(a + t * (b - a))
        piece.append(np.full(k + 1, m))
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(piece)


def visible(pos, heading, pts, range_m, fov_deg, vfov_deg):
    """Which points the forward radar at pos (heading: horizontal unit vector) can see."""
    rel = pts - pos
    dh = np.hypot(rel[:, 0], rel[:, 1])
    if dh.size == 0:
        return np.zeros(0, bool)
    ahead = rel[:, 0] * heading[0] + rel[:, 1] * heading[1]
    side = np.abs(rel[:, 0] * heading[1] - rel[:, 1] * heading[0])
    az = np.arctan2(side, ahead)
    el = np.arctan2(np.abs(rel[:, 2]), dh)
    return ((np.linalg.norm(rel, axis=1) <= range_m) & (ahead > 0.0) & (az <= np.radians(fov_deg))
            & (el <= np.radians(vfov_deg)))


def on_path(pos_xy, vel_xy, horizon_s, pts_xy):
    """Horizontal distance of each point to the stretch pos_xy -> pos_xy + vel_xy * horizon_s."""
    d = np.asarray(vel_xy, float) * horizon_s
    rel = np.asarray(pts_xy, float) - np.asarray(pos_xy, float)
    dd = float(d @ d)
    t = np.clip(rel @ d / dd, 0.0, 1.0) if dd > 1e-12 else np.zeros(len(rel))
    return np.linalg.norm(rel - t[:, None] * d, axis=1)


def pass_height(z, wire_z, clear_m, z_floor_m, z_ceiling_m):
    """The height to pass the wire points wire_z at (over or under, the nearer one that is allowed), or None."""
    over, under = float(np.max(wire_z)) + clear_m, float(np.min(wire_z)) - clear_m
    ok = [h for h in (over, under) if (h == over and h <= z_ceiling_m) or (h == under and h >= z_floor_m)]
    return min(ok, key=lambda h: abs(h - z)) if ok else None


class WireGuardPolicy:
    """Wraps a policy. act(obs, env, n) -> actions, like the policies it wraps. Needs env.hidden_wires."""

    def __init__(self, inner, config, seed=0):
        block = dict(config.get('wire_guard') or {})
        block.pop('enabled', None)
        unknown = set(block) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"wire_guard has unknown settings: {sorted(unknown)}")
        cfg = {**DEFAULTS, **block}
        for k in DEFAULTS:
            setattr(self, k, float(cfg[k]))
        if min(self.range_m, self.scan_s, self.spacing_m, self.clear_m, self.lateral_m, self.horizon_s,
               self.vz_max, self.gain) <= 0 or not 0.0 <= self.p_detect <= 1.0 or self.latency_s < 0 \
                or self.noise_m < 0 or self.hold_s < 0:
            raise ValueError("wire_guard: sizes and speeds must be positive, p_detect in [0, 1]")
        self.inner = inner
        self.dt = float(config['environment'].get('control_timestep', 0.032))
        self.rng = np.random.RandomState(seed)
        self.wire_stats = {'drone_steps': 0, 'guard_steps': 0, 'takeovers': 0, 'stopped_steps': 0,
                           'pieces_detected': 0, 'shared_points': 0}
        self._wires = None

    def __getattr__(self, name):
        if name == 'inner':
            raise AttributeError(name)
        return getattr(self.inner, name)

    def _reset(self, env, n):
        self._wires = env.hidden_wires
        self.pts, self.piece = sample_wires(env.hidden_wires, self.spacing_m)
        p = len(self.pts)
        self.known = np.full((n, p, 3), np.nan)       # each drone's own map of what it has seen
        self.ready = np.full((n, p), np.inf)          # when each point becomes known (latency)
        self.t = 0.0
        self.next_scan = 0.0
        self.heading = np.tile([1.0, 0.0], (n, 1))
        self.target = np.full(n, np.nan)              # the height limit now (inf: none allowed, it only stops)
        self.side = np.full(n, NONE)                  # passing OVER, UNDER, or STOP (no allowed height), NONE
        self.last = np.full(n, np.inf)                # s since a known wire was last on the path
        self.active = np.zeros(n, bool)
        self._episode = getattr(env, 'episode_index', None)
        self._outbox, self.reports = [], []

    def _scan(self, pos, flying):
        for i in np.flatnonzero(flying):
            vis = visible(pos[i], self.heading[i], self.pts, self.range_m, self.fov_deg, self.vfov_deg)
            for m in np.unique(self.piece[vis]):
                if self.rng.rand() >= self.p_detect:
                    continue
                idx = np.flatnonzero(vis & (self.piece == m))
                if not np.isfinite(self.ready[i, self.piece == m]).any():
                    self.wire_stats['pieces_detected'] += 1
                fresh = idx[~np.isfinite(self.ready[i, idx])]
                self.known[i, fresh] = self.pts[fresh] + self.rng.normal(0.0, self.noise_m, 3)
                self.ready[i, fresh] = self.t + self.latency_s
                if self.share and len(fresh):
                    self._outbox.append((self.t + self.latency_s + self.share_s, i, fresh, self.known[i, fresh].copy()))

    def _deliver(self):
        """Reports due now: every drone that does not know those points yet knows them from now on."""
        due = [r for r in self._outbox if r[0] <= self.t + 1e-9]
        self._outbox = [r for r in self._outbox if r[0] > self.t + 1e-9]
        for t, i, idx, pts in due:
            self.reports.append((t, pts))
            new = ~np.isfinite(self.ready[:, idx])
            new[i] = False
            for j in np.flatnonzero(new.any(axis=1)):
                self.known[j, idx[new[j]]] = pts[new[j]]
                self.ready[j, idx[new[j]]] = self.t
                self.wire_stats['shared_points'] += int(new[j].sum())

    def act(self, obs, env, n_agents):
        actions = self.inner.act(obs, env, n_agents)
        wires = getattr(env, 'hidden_wires', None)
        raw = getattr(env, 'last_obs_raw', None)
        if wires is None or len(wires) == 0 or raw is None:
            return actions
        if self._wires is not wires or getattr(env, 'episode_index', None) != self._episode \
                or len(self.ready) != n_agents:
            self._reset(env, n_agents)
        keys = [f'drone_{i}' for i in range(n_agents)]
        pos = np.array([raw[k]['position'] for k in keys], float)
        vel = np.array([raw[k]['velocity'] for k in keys], float)
        flying = pos[:, 2] < PARKED_Z
        for i in np.flatnonzero(flying):              # heading: where it flies, else towards its carrot
            v = vel[i, :2]
            if np.hypot(*v) < MOVING_MS:
                goal = getattr(env.adapter, 'goals', {}).get(keys[i])
                v = np.zeros(2) if goal is None else np.asarray(goal[:2], float) - pos[i, :2]
            s = float(np.hypot(*v))
            if s > 1e-6:
                self.heading[i] = v / s
        if self.t + 1e-9 >= self.next_scan:
            self._scan(pos, flying)
            self.next_scan += self.scan_s
        if self._outbox:
            self._deliver()
        usable = self.ready <= self.t + 1e-9
        was = self.active.copy()
        for i in np.flatnonzero(flying):
            self.wire_stats['drone_steps'] += 1
            k = np.flatnonzero(usable[i])
            near = None
            if len(k):
                a = [float(x) for x in actions[keys[i]]]
                cmd_xy = np.array(a[:2])
                pts = self.known[i, k]
                d = on_path(pos[i, :2], cmd_xy if np.hypot(*cmd_xy) > np.hypot(*vel[i, :2]) else vel[i, :2],
                            self.horizon_s, pts[:, :2])
                near = pts[d < self.lateral_m]
            lim = None
            if near is not None and len(near):
                self.last[i] = 0.0
                if self.side[i] == NONE:
                    if not (np.abs(near[:, 2] - pos[i, 2]) < self.clear_m).any():
                        self.last[i] = np.inf             # on its path but clear in height: nothing to do
                        self.active[i] = False
                        continue
                    h = pass_height(pos[i, 2], near[:, 2], self.clear_m + self.margin_m, self.z_floor_m,
                                    self.z_ceiling_m)
                    self.side[i] = STOP if h is None else OVER if h > float(np.max(near[:, 2])) else UNDER
                if self.side[i] == OVER:                   # the limit from the wire near it now
                    lim = float(np.max(near[:, 2])) + self.clear_m + self.margin_m
                elif self.side[i] == UNDER:
                    lim = float(np.min(near[:, 2])) - self.clear_m - self.margin_m
                if lim is not None and not self.z_floor_m <= lim <= self.z_ceiling_m:
                    self.side[i], lim = STOP, None
            else:
                self.last[i] += self.dt
            self.active[i] = self.last[i] <= self.hold_s
            if not self.active[i]:
                self.side[i], self.target[i] = NONE, np.nan
                continue
            self.target[i] = np.inf if self.side[i] == STOP else np.nan if lim is None else lim
            self.wire_stats['guard_steps'] += 1
            a = [float(x) for x in actions[keys[i]]]
            if lim is not None:
                vz = float(np.clip(self.gain * (lim - pos[i, 2]), -self.vz_max, self.vz_max))
                a[2] = max(a[2], vz) if self.side[i] == OVER else min(a[2], vz)
            if near is not None and len(near):
                blocking = near[np.abs(near[:, 2] - pos[i, 2]) < self.clear_m]
                if len(blocking) or self.side[i] == STOP:
                    b = blocking if len(blocking) else near
                    j = int(np.argmin(np.hypot(*(b[:, :2] - pos[i, :2]).T)))
                    u = b[j, :2] - pos[i, :2]
                    du = float(np.hypot(*u))
                    if du > 1e-6:
                        u /= du
                        v = np.array(a[:2])
                        a[:2] = (v - max(0.0, float(v @ u)) * u).tolist()
                        self.wire_stats['stopped_steps'] += 1
            actions[keys[i]] = a
        self.active &= flying
        self.wire_stats['takeovers'] += int((self.active & ~was).sum())
        self.t += self.dt
        return actions
