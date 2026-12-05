"""
mvp.py
------
B2 baseline: MVP (Modified Voltage Potential; Eby, "A self-organizational approach for resolving
air traffic conflicts", Lincoln Laboratory Journal 7(2), 1994; Hoekstra, van Gent and Ruigrok,
"Designing for safety: the 'free flight' air traffic management concept", 2002), the standard
conflict-resolution method of air traffic research and the default of TU Delft's open-source
simulator BlueSky. No learning.

The core follows BlueSky's implementation (bluesky/traffic/asas/mvp.py, with its state-based
conflict detection), scaled from aircraft to drones:
  detect   for every neighbour, assume both keep their current velocity; a conflict is a predicted
           closest point of approach (CPA) inside the protection radius rpz whose entry time falls
           within the look-ahead time (and that has not already been left behind)
  resolve  push the drone's velocity along the CPA vector so that the miss distance becomes rpz
           (times `margin`); when the neighbour is still outside rpz, BlueSky's "erratum" factor
           makes the new path clear the zone instead of grazing it; a (near) head-on CPA uses a push
           perpendicular to the line of sight; every drone applies the FULL horizontal correction
           itself (BlueSky: every aircraft runs MVP, "because ADSB is ON, this is done for each
           aircraft separately"; responsibility 1.0)
  combine  corrections of all conflicts are added to the drone's CURRENT velocity, the speed is
           capped; without a conflict the drone flies its preferred velocity (towards the goal)
Horizontal resolution only (BlueSky's default RMETHH): heights follow a P-controller towards the
goal height, and neighbours more than vertical_clearance above or below are ignored.

Resolution 'speed_alt' (urban variant): in constrained (street) airspace, TU Delft's Metropolis II work
limits tactical resolution to speed and altitude changes (Badea et al., Aerospace 10(5) 423, 2023;
Veytia et al., JOAS 2024): a drone keeps to its route and never steps sideways into a building. Here:
the MVP correction of a DRONE conflict keeps only its part along the drone's route direction (the
direction of its preferred velocity: the route's carrot, or the goal); the sideways part is dropped,
and the drone does not reverse along its route. When the sideways part dominates (a head-on or near
head-on, which a speed change cannot solve), the drone whose heading lies in the half-plane
[0, 180) deg climbs climb_m above its route for climb_hold_s after the last such conflict; of two
drones meeting head-on exactly one climbs, the other keeps its height (no descent: roofs below)
and slows to half speed while the conflict lasts, so the climb has time to clear.
Obstacle points are resolved as in 'horizontal' (obstacles are static, there is no traffic rule).

Obstacles are not part of MVP (aircraft have none). As an extension, like orca.py, each obstacle
point (LiDAR ring hit, or the true outline with mvp_map) is a static intruder resolved with the same
formula, full responsibility, its own radius and look-ahead.

What the drone knows is exactly what ORCA and the learned policy get: its own observation with the
same sensor noise (goal vector, own velocity, the neighbour slots, the LiDAR ring; position and
env.layout for mvp_map only). The sensing code is ORCA's (inherited).

Config (all optional; block 'mvp'):
    mvp:
      rpz: 0.5                  # m, protection radius between two drones (ORCA: 2 x 0.25)
      margin: 1.05              # resolve to rpz x margin (BlueSky's resofach)
      lookahead: 2.0            # s, conflict detection look-ahead for other drones
      obstacle_rpz: 0.3         # m, drone centre to an obstacle point
      obstacle_lookahead: 1.0   # s
      obstacle_dist: 3.0        # m, obstacle points further away are ignored
      vertical_clearance: 0.5   # m, neighbours further above/below are ignored
      responsibility: 1.0       # share of the correction each drone applies (BlueSky: 1.0)
      head_on_min: 0.01         # m, a CPA closer than this counts as head-on (BlueSky: 10 m for aircraft)
      pref_speed: 2.0           # m/s, cruise speed towards the goal (<= v_max), also the speed cap
      k_goal: 1.2               # 1/s, slow down near the goal: min(pref_speed, k_goal * d)
      k_z: 1.0                  # 1/s, height P-controller
      vz_max: 1.0               # m/s
      resolution: horizontal    # 'horizontal' (BlueSky's default) | 'speed_alt' (urban: route speed + climb)
      climb_m: 1.0              # speed_alt: m above the route a drone climbs to pass a head-on
      climb_hold_s: 2.0         # speed_alt: s it stays up after its last head-on conflict
"""

import math

import numpy as np

from baselines.orca import OrcaPolicy

DEFAULTS = {
    'rpz': 0.5,
    'margin': 1.05,
    'lookahead': 2.0,
    'obstacle_rpz': 0.3,
    'obstacle_lookahead': 1.0,
    'obstacle_dist': 3.0,
    'vertical_clearance': 0.5,
    'responsibility': 1.0,
    'head_on_min': 0.01,
    'pref_speed': 2.0,
    'k_goal': 1.2,
    'k_z': 1.0,
    'vz_max': 1.0,
    'climb_m': 1.0,
    'climb_hold_s': 2.0,
}
RESOLUTIONS = ('horizontal', 'speed_alt')
YIELD = 0.5               # speed_alt: the drone that keeps its height in a head-on slows to this share
MIN_TCPA = 1e-3           # s: |tcpa| floor (BlueSky divides by |tcpa|; aircraft never reach 0)


# ------------------------------------------------------------- MVP core (2D)
def detect(drel, vrel, rpz, lookahead):
    """State-based conflict detection (BlueSky statebased.py). drel: intruder - own position,
    vrel: intruder - own velocity. Returns (conflict, tcpa)."""
    drel, vrel = np.asarray(drel, dtype=float), np.asarray(vrel, dtype=float)
    vv = float(vrel @ vrel)
    if vv < 1e-12:                                    # no relative motion: a conflict only if inside
        return float(drel @ drel) < rpz * rpz, 0.0
    tcpa = -float(drel @ vrel) / vv
    dcpa = drel + vrel * tcpa
    d2 = float(dcpa @ dcpa)
    if d2 >= rpz * rpz:
        return False, tcpa
    half = math.sqrt(rpz * rpz - d2) / math.sqrt(vv)  # time spent inside rpz either side of the CPA
    t_in, t_out = tcpa - half, tcpa + half
    return (t_in < lookahead and t_out > 0.0), tcpa


def resolve(drel, vrel, tcpa, rpz, head_on_min=DEFAULTS['head_on_min']):
    """MVP's horizontal resolution vector (BlueSky MVP.MVP). The drone's new velocity is its
    velocity MINUS this vector (BlueSky: dv[own] -= dv_mvp)."""
    drel, vrel = np.asarray(drel, dtype=float), np.asarray(vrel, dtype=float)
    dist = max(float(np.linalg.norm(drel)), 1e-9)
    dcpa = drel + vrel * tcpa
    dabs = float(np.linalg.norm(dcpa))
    i_h = rpz - dabs
    if dabs <= head_on_min:                           # head-on: push perpendicular to the line of sight
        dabs = head_on_min
        dcpa = np.array([drel[1] / dist * dabs, -drel[0] / dist * dabs])
    t = max(abs(tcpa), MIN_TCPA)                      # abs: tcpa turns negative once inside
    if rpz < dist and dabs < dist:                    # still outside: don't just graze the zone
        erratum = math.cos(math.asin(rpz / dist) - math.asin(dabs / dist))
        return (rpz / erratum - dabs) * dcpa / (t * dabs)
    return i_h * dcpa / (t * dabs)


def correction(intruders, head_on_min=DEFAULTS['head_on_min']):
    """The summed MVP correction of the conflicts among intruders (iterable of (drel, vrel, rpz,
    rpz_resolve, lookahead, share)) and how many there are. The new velocity is own velocity minus it."""
    dv = np.zeros(2)
    n = 0
    for drel, vrel, rpz, rpz_res, look, share in intruders:
        conflict, tcpa = detect(drel, vrel, rpz, look)
        if conflict:
            dv += share * resolve(drel, vrel, tcpa, rpz_res, head_on_min)
            n += 1
    return dv, n


def along_route(dv, u):
    """speed_alt: (the part of correction dv along the unit route direction u, the sideways part)."""
    along = float(dv @ u) * u
    return along, dv - along


def climbs(u):
    """speed_alt: True if a drone heading along u is the one that climbs in a head-on: its heading
    lies in [0, 180) deg, so of two opposite headings exactly one does."""
    return bool(u[1] > 0.0 or (u[1] == 0.0 and u[0] > 0.0))


def mvp_velocity(own_v, pref, intruders, max_speed, head_on_min=DEFAULTS['head_on_min']):
    """One drone's MVP velocity. intruders: iterable of (drel, vrel, rpz, rpz_resolve, lookahead, share):
    conflicts are detected with rpz and resolved to rpz_resolve (rpz x margin, as BlueSky does with
    resofach); share = the drone's part of that conflict's correction. Returns (velocity, conflicts)."""
    own_v = np.asarray(own_v, dtype=float)
    dv, n = correction(intruders, head_on_min)
    v = own_v - dv if n else np.asarray(pref, dtype=float)
    speed = float(np.linalg.norm(v))
    if speed > max_speed:
        v = v * (max_speed / speed)
    return v, n


# ---------------------------------------------------------------- the policy
class MvpPolicy(OrcaPolicy):
    """MVP as a policy for eval_suite.py: act(obs, env, n_agents) -> actions. Sensing (observation
    decoding, LiDAR ring points, true outline points) is ORCA's, so both see the same thing."""

    def __init__(self, config, use_map=False):
        block = dict(config.get('mvp') or {})
        self.resolution = str(block.pop('resolution', 'horizontal'))
        if self.resolution not in RESOLUTIONS:
            raise ValueError(f"mvp.resolution must be one of {RESOLUTIONS}")
        unknown = set(block) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"mvp has unknown settings: {sorted(unknown)}")
        cfg = {**DEFAULTS, **block}
        for k in DEFAULTS:
            setattr(self, k, float(cfg[k]))
        self.v_max = float(config['environment'].get('v_max', 2.0))
        if self.pref_speed > self.v_max:
            raise ValueError("mvp.pref_speed must not exceed environment.v_max")
        if self.rpz <= 0 or self.obstacle_rpz <= 0 or self.margin < 1.0:
            raise ValueError("mvp.rpz and mvp.obstacle_rpz must be positive, mvp.margin >= 1")
        if self.lookahead <= 0 or self.obstacle_lookahead <= 0:
            raise ValueError("mvp look-ahead times must be positive")
        if self.climb_m < 0 or self.climb_hold_s < 0:
            raise ValueError("mvp.climb_m and mvp.climb_hold_s must not be negative")
        if not 0.0 < self.responsibility <= 1.0:
            raise ValueError("mvp.responsibility must be in (0, 1]")
        schema = config['observation'].get('schema', 'v1')
        if schema not in ('v3', 'v4'):
            raise ValueError("mvp needs observation schema v3 or v4 (the LiDAR ring)")
        self.dt = float(config['environment'].get('control_timestep', 0.032))
        self.use_map = bool(use_map)
        self.obstacle_radius = self.obstacle_rpz           # name ORCA's map sensing uses (height filter)
        self._yaw = {}
        self.conflicts = 0                                 # conflicts resolved, summed over drones and steps
        self.climbs = 0                                    # speed_alt: head-on conflicts passed by climbing
        self._t = 0.0                                      # s since the first act()
        self._up_until = {}                                # speed_alt: drone -> time its climb ends

    def act(self, obs, env, n_agents):
        goal_vec, goal_dist, vel, pos, ring, nb_pos, nb_vel, empty = self._sense(obs, env)
        layout = getattr(env, 'layout', None) or []
        out = {}
        for i in range(n_agents):
            gh = goal_vec[i, :2]
            gh_len = float(np.linalg.norm(gh))
            g_len = float(np.linalg.norm(goal_vec[i]))
            if gh_len > 1e-6 and g_len > 1e-6:
                h_dist = goal_dist[i] * gh_len / g_len
                pref = gh / gh_len * min(self.pref_speed, self.k_goal * h_dist)
            else:
                pref = np.zeros(2)
            own_v = vel[i, :2]

            drones, obstacles = [], []
            for k in range(nb_pos.shape[1] if nb_pos.ndim == 3 else 0):
                if empty[i, k] or abs(nb_pos[i, k, 2]) > self.vertical_clearance:
                    continue
                # neighbour slots hold neighbour - own, so the relative velocity is the slot itself
                drones.append((nb_pos[i, k, :2], nb_vel[i, k, :2], self.rpz, self.rpz * self.margin,
                               self.lookahead, self.responsibility))
            pts = (self._map_points(pos[i], layout) if self.use_map
                   else self._ring_points(i, ring[i], goal_vec[i], env.lidar_range))
            for p in pts:
                if p @ p <= self.obstacle_dist ** 2:       # static: relative velocity = -own velocity
                    obstacles.append((p, -own_v, self.obstacle_rpz, self.obstacle_rpz * self.margin,
                                      self.obstacle_lookahead, 1.0))

            climb = 0.0
            if self.resolution == 'speed_alt':
                v, n = self._speed_alt(i, own_v, pref, gh, gh_len, drones, obstacles)
                if self._t < self._up_until.get(i, -np.inf):
                    climb = self.climb_m
            else:
                v, n = mvp_velocity(own_v, pref, drones + obstacles, self.pref_speed, head_on_min=self.head_on_min)
            self.conflicts += n
            vz = float(np.clip(self.k_z * (goal_vec[i, 2] + climb), -self.vz_max, self.vz_max))
            out[f'drone_{i}'] = [float(v[0]), float(v[1]), vz, 0.0]
        self._t += self.dt
        return out

    def _speed_alt(self, i, own_v, pref, gh, gh_len, drones, obstacles):
        """speed_alt: drone conflicts change only the speed along the route (and may start a climb);
        obstacle conflicts are resolved as usual. Returns (velocity, conflicts)."""
        dv_d, n_d = correction(drones, self.head_on_min)
        dv_o, n_o = correction(obstacles, self.head_on_min)
        if not n_d + n_o:
            v = np.asarray(pref, dtype=float)
        else:
            if gh_len > 1e-6:
                u = gh / gh_len
            else:
                sp = float(np.linalg.norm(own_v))
                u = own_v / sp if sp > 1e-6 else np.array([1.0, 0.0])
            own_v = np.asarray(own_v, dtype=float)
            # with an obstacle in the way it steers around it as usual; otherwise it keeps to its route
            v = own_v - dv_o if n_o else float(own_v @ u) * u
            if n_d:
                along, side = along_route(dv_d, u)
                v = v - along
                if float(np.linalg.norm(side)) > float(np.linalg.norm(along)):     # head-on: speed can't solve it
                    if climbs(u):
                        if self._t >= self._up_until.get(i, -np.inf):
                            self.climbs += 1
                        self._up_until[i] = self._t + self.climb_hold_s
                    else:                                  # the other one climbs: give it time
                        v = v - YIELD * float(v @ u) * u
                back = float(v @ u)
                if back < 0.0:                             # never reverse along the route
                    v = v - back * u
        speed = float(np.linalg.norm(v))
        if speed > self.pref_speed:
            v = v * (self.pref_speed / speed)
        return v, n_d + n_o
