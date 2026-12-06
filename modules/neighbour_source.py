"""
neighbour_source.py
-------------------
Answers one question for the observation processor: "what does each drone
currently know about the other drones?" The policy never sees where that
information comes from, so the source can be swapped without touching the
filtering, top-K selection or the networks.

    TruthNeighbourSource    : the simulator's exact positions and velocities.
    RemoteIDNeighbourSource : what each drone has actually heard from the others'
                              broadcasts, Remote ID style (ASTM F3411: each drone
                              broadcasts its position and velocity about once a
                              second): a broadcast rate, GPS error, lost messages,
                              a delay, a radio range, and the last message kept
                              (optionally moved forward with its velocity) until
                              it is too old.

    FusedNeighbourSource    : Remote ID plus the drone's own cameras: a drone that the
                              cameras track (range, field of view, detection odds,
                              noise, delay, buildings in the way; the bird camera model
                              of envs/bird_detector.py pointed at drones) is placed
                              where the camera says, every other drone where Remote ID
                              says. Optionally pads Remote ID neighbours closer by
                              their expected error, so an uncertain drone gets more room.

Planned (see docs/neighbour_information_design.md):
    a Webots source      : the latest message each drone actually received
                           over the Webots Emitter/Receiver radio

Every source returns, for each observing drone i and other drone j:
    known_pos[i, j]  (3,)  where i believes j is
    known_vel[i, j]  (3,)  how fast i believes j is moving
    known[i, j]      bool  whether i has any information about j at all
and has
    shared           True if every drone believes the same thing (then one
                     spatial index over known_pos[0] serves every observer)
    reset()          forget everything (start of an episode)

make_source(config) builds the one named in config['observation']['neighbour_source'].
"""

import numpy as np


class TruthNeighbourSource:
    shared = True

    def reset(self):
        pass

    def observe(self, positions: np.ndarray, velocities: np.ndarray):
        n = positions.shape[0]
        known_pos = np.broadcast_to(positions[None, :, :], (n, n, 3))
        known_vel = np.broadcast_to(velocities[None, :, :], (n, n, 3))
        known = ~np.eye(n, dtype=bool)
        return known_pos, known_vel, known


class RemoteIDNeighbourSource:
    """Broadcast neighbour information.

    One call to observe() is one control step of dt seconds. Each drone j broadcasts every
    1 / rate_hz seconds, at its own random phase (drones are not synchronised). A message
    carries j's state from latency_s earlier, with GPS error added once at the sender (every
    receiver hears the same error, as with a real broadcast):
        position error : Gauss-Markov per drone, standard deviation pos_noise_m, correlation
                         time pos_noise_tau_s (GPS error drifts slowly; 0 = independent per message)
        velocity error : independent per message, standard deviation vel_noise_ms
    Drones listed in `silent` (indices) never broadcast: nobody hears them over Remote ID (an
    intruder without Remote ID; cameras can still see it). Each receiver i misses a message with
    probability drop_prob, and hears nothing from a drone further away than range_m (None = any
    distance). i keeps the latest message from each j; with dead_reckoning it moves that message
    forward by its velocity times its age. A message older than max_age_s is forgotten (known =
    False).

    A message is labelled with the moment its state was true. A delay that is not a whole number
    of control steps is served by the state one step older (labelled with that state's own time),
    and at the start of an episode nothing delayed has arrived yet.

    warm_start: the drones were already where the episode starts them (on their pads or hovering)
    and broadcasting before it began, so every receiver already holds each drone's last pre-start
    message (its start state, sent at its last broadcast before t = 0, delay applied), and a
    delayed message due in the first latency_s seconds carries the start state. Without it each
    drone starts knowing nothing about the others for its first period + latency_s seconds, which
    an encounter a few seconds after take-off turns into a blind start.

    rate_hz >= 1 / dt with no noise, loss, delay or range reproduces the truth source exactly.
    """
    shared = False

    def __init__(self, dt, rate_hz=1.0, pos_noise_m=0.0, pos_noise_tau_s=0.0, vel_noise_ms=0.0,
                 drop_prob=0.0, latency_s=0.0, range_m=None, max_age_s=3.0, dead_reckoning=True,
                 seed=None, silent=(), warm_start=False):
        if dt <= 0 or rate_hz <= 0:
            raise ValueError('dt and rate_hz must be positive')
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError('drop_prob must be in [0, 1)')
        self.dt, self.period = float(dt), 1.0 / float(rate_hz)
        self.pos_noise_m, self.pos_noise_tau_s = float(pos_noise_m), float(pos_noise_tau_s)
        self.vel_noise_ms, self.drop_prob = float(vel_noise_ms), float(drop_prob)
        self.latency_s = float(latency_s)
        self.range_m = None if range_m is None else float(range_m)
        self.max_age_s, self.dead_reckoning = float(max_age_s), bool(dead_reckoning)
        self.rng = np.random.default_rng(seed)
        self.warm_start = bool(warm_start)
        self.silent = sorted({int(j) for j in (silent or ())})
        if any(j < 0 for j in self.silent):
            raise ValueError('silent drone indices must be >= 0')
        self.n = None

    def reset(self):
        self.n = None

    def _start(self, n, positions=None, velocities=None):
        self.n, self.t = n, 0.0
        self.silent_set = {j for j in self.silent if j < n}
        self.msg_pos = np.zeros((n, n, 3))
        self.msg_vel = np.zeros((n, n, 3))
        self.msg_t = np.full((n, n), -np.inf)           # when the state in i's message from j was true
        # the first broadcast of each drone falls somewhere in its first period
        self.next_tx = self.rng.uniform(0.0, self.period, n)
        self.bias = self.rng.normal(0.0, self.pos_noise_m, (n, 3)) if self.pos_noise_m > 0 else np.zeros((n, 3))
        self.history = []                                # (t, positions, velocities), for the delay
        if self.warm_start and positions is not None:
            # the start state held for all time before t = 0 (label -inf: answered as "true at the asked time")
            self.history.append((-np.inf, positions.copy(), velocities.copy()))
            last_tx = self.next_tx - self.period             # each drone's last broadcast before the start
            for j in range(n):
                if j in self.silent_set:
                    continue
                self.msg_pos[:, j] = positions[j] + self.bias[j]
                self.msg_vel[:, j] = velocities[j]
                self.msg_t[:, j] = last_tx[j] - self.latency_s
            np.fill_diagonal(self.msg_t, -np.inf)

    def _state_at(self, t, positions, velocities):
        """The newest true state at or before time t, with the moment it was true: (ts, pos, vel), or
        None if there is none yet (at the start of an episode a delayed message is still on its way)."""
        if self.latency_s <= 0:
            return t, positions, velocities
        ts, p, v = self.history[0]
        if ts == -np.inf:                                    # warm start: the start state, true at time t
            return t, p, v
        return (ts, p, v) if ts <= t + 1e-9 else None

    def observe(self, positions: np.ndarray, velocities: np.ndarray):
        # answers come back in the caller's precision (the simulator's float32), so with no degradation
        # they equal the truth source bit for bit; the bookkeeping inside is float64
        out_dtype = np.result_type(np.asarray(positions).dtype, np.float32)
        positions = np.asarray(positions, dtype=float)
        velocities = np.asarray(velocities, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or velocities.shape != positions.shape:
            raise ValueError(f'positions and velocities must both be (n, 3), got {positions.shape} '
                             f'and {velocities.shape}')
        n = positions.shape[0]
        if self.n != n:
            self._start(n, positions, velocities)
        t = self.t
        if self.latency_s > 0:
            self.history.append((t, positions.copy(), velocities.copy()))
            # keep the newest state at or before t - latency, and everything after it
            while len(self.history) > 1 and self.history[1][0] <= t - self.latency_s + 1e-9:
                self.history.pop(0)

        due = np.flatnonzero(self.next_tx < t + self.dt - 1e-9)   # broadcasts that fall within this step
        state = self._state_at(t - self.latency_s, positions, velocities) if len(due) else None
        if state is not None:
            ts, p_src, v_src = state
            if self.pos_noise_m > 0:
                if self.pos_noise_tau_s > 0:                 # Gauss-Markov drift between this drone's messages
                    a = np.exp(-self.period / self.pos_noise_tau_s)
                    self.bias[due] = a * self.bias[due] + np.sqrt(1 - a * a) * self.rng.normal(0, self.pos_noise_m, (len(due), 3))
                else:
                    self.bias[due] = self.rng.normal(0, self.pos_noise_m, (len(due), 3))
            for j in due:
                mp = p_src[j] + self.bias[j]
                mv = v_src[j] + (self.rng.normal(0, self.vel_noise_ms, 3) if self.vel_noise_ms > 0 else 0.0)
                heard = np.ones(n, dtype=bool)
                heard[j] = False
                if self.drop_prob > 0:
                    heard &= self.rng.random(n) >= self.drop_prob
                if self.range_m is not None:
                    heard &= np.linalg.norm(positions - positions[j], axis=1) <= self.range_m
                if j in self.silent_set:                      # broadcasts nothing (same draws, so runs stay paired)
                    heard[:] = False
                self.msg_pos[heard, j] = mp
                self.msg_vel[heard, j] = mv
                self.msg_t[heard, j] = ts
        for j in due:                                        # sent (or still on its way): schedule the next
            while self.next_tx[j] < t + self.dt - 1e-9:
                self.next_tx[j] += self.period

        age = t - self.msg_t                                  # inf where nothing was ever heard
        known = np.isfinite(age) & (age <= self.max_age_s + 1e-9)
        np.fill_diagonal(known, False)
        known_pos = self.msg_pos.copy()
        if self.dead_reckoning:
            a = np.where(known, age, 0.0)
            known_pos += self.msg_vel * a[:, :, None]
        self.t = t + self.dt
        return known_pos.astype(out_dtype), self.msg_vel.astype(out_dtype), known


class FusedNeighbourSource:
    """Remote ID + onboard cameras (+ optional padding of Remote ID neighbours).

    remote_id : RemoteIDNeighbourSource settings (rate_hz, pos_noise_m, ...); seed defaults to `seed`;
                False = no Remote ID at all (the cameras only)
    camera    : envs/bird_detector.py settings for a camera that tracks DRONES (range_m, fov_deg, p_near,
                p_far, sigma_m, latency_steps, coast_s, tracker, occlusion, ...); fov_deg defaults to 360
                (a ring of cameras); None = no camera. 'oracle' mode is refused (an upper bound, not a sensor).
    pad_m, pad_per_s : a Remote ID neighbour is shown closer by pad_m + pad_per_s * (age of its message, s),
                at most down to min_gap_m from the observer (direction kept). Camera tracks are not padded.

    For drone i and drone j: if i's camera tracks j, the camera track (position and velocity) is used;
    otherwise what i heard from j over Remote ID. NOTE on generosity: the camera's tracks are indexed by the
    true drone (perfect association), as in the bird detector without sharing; a real system would have to
    match a camera track to a Remote ID identity.
    The blocked(starts, ends) test for buildings comes from attach() (SwarmEnv calls it every episode).
    """
    shared = False

    def __init__(self, dt, remote_id=None, camera=None, pad_m=0.0, pad_per_s=0.0, min_gap_m=0.05, seed=0):
        from envs import bird_detector as bd                     # envs imports modules, so import late
        self._bd = bd
        self.dt, self.seed = float(dt), int(seed)
        self.rid = (None if remote_id is False
                    else RemoteIDNeighbourSource(dt, **{'seed': self.seed, **dict(remote_id or {})}))
        if camera is None:
            self.cam_cfg = None
        else:
            cam = {'fov_deg': 360.0, 'seed': self.seed, **dict(camera), 'enabled': True}
            self.cam_cfg = bd.validate(cam)
            if self.cam_cfg['mode'] != 'realistic':
                raise ValueError("neighbour_source.camera: only mode 'realistic' (oracle is an upper bound)")
            if self.cam_cfg['share']:
                raise ValueError("neighbour_source.camera: share is not supported for drones")
        self.pad_m, self.pad_per_s, self.min_gap_m = float(pad_m), float(pad_per_s), float(min_gap_m)
        if self.pad_m < 0 or self.pad_per_s < 0 or self.min_gap_m < 0:
            raise ValueError("neighbour_source: pad_m, pad_per_s and min_gap_m must be >= 0")
        self.rng = np.random.default_rng([self.seed, 0xCA3])
        self.blocked = None
        self.n = None
        self.from_camera = 0                                     # (i, j) answers taken from the camera
        self.answers = 0                                         # (i, j) answers given (known)

    def attach(self, blocked=None):
        self.blocked = blocked

    def reset(self):
        if self.rid is not None:
            self.rid.reset()
        self.n = None

    def _start(self, n, velocities):
        self.n, self.k = n, 0
        self.cam = None
        if self.cam_cfg is not None:
            v = np.asarray(velocities, dtype=float)[:, :2]
            sp = np.linalg.norm(v, axis=1, keepdims=True)
            h = np.where(sp > 1e-9, v / np.maximum(sp, 1e-9), np.array([[1.0, 0.0]]))
            blocked = self.blocked if self.cam_cfg['occlusion'] else None
            self.cam = self._bd.BirdDetector(self.cam_cfg, n, n, self.dt, self.rng, headings=h, blocked=blocked)

    def observe(self, positions: np.ndarray, velocities: np.ndarray):
        positions = np.asarray(positions)
        n = positions.shape[0]
        if self.n != n:
            self._start(n, velocities)
        if self.rid is not None:
            pos, vel, known = self.rid.observe(positions, velocities)
            out_dtype = pos.dtype
            pos, vel, known = pos.astype(float), vel.astype(float), known.copy()
        else:
            out_dtype = np.result_type(positions.dtype, np.float32)
            pos, vel, known = np.zeros((n, n, 3)), np.zeros((n, n, 3)), np.zeros((n, n), dtype=bool)
        rid_known = known.copy()
        if self.rid is not None and (self.pad_m > 0 or self.pad_per_s > 0):
            age = np.where(rid_known, (self.rid.t - self.rid.dt) - self.rid.msg_t, 0.0)
            pad = self.pad_m + self.pad_per_s * np.maximum(age, 0.0)
            rel = pos - np.asarray(positions, dtype=float)[:, None, :]
            d = np.linalg.norm(rel, axis=2)
            new_d = np.maximum(d - pad, np.minimum(d, self.min_gap_m))
            scale = np.where(d > 1e-9, new_d / np.maximum(d, 1e-9), 1.0)
            pos = np.where(rid_known[..., None], positions[:, None, :] + rel * scale[..., None], pos)
        if self.cam is not None:
            c_known, c_pos, c_vel = self.cam.step(self.k, positions, velocities, positions, velocities)
            c_known = c_known & ~np.eye(n, dtype=bool)
            pos = np.where(c_known[..., None], c_pos, pos)
            vel = np.where(c_known[..., None], c_vel, vel)
            known = known | c_known
            self.from_camera += int(c_known.sum())
        self.answers += int(known.sum())
        self.k += 1
        return pos.astype(out_dtype), vel.astype(out_dtype), known


def make_source(config):
    """observation.neighbour_source from the config: missing or kind 'truth' = the exact truth source;
    kind 'remote_id' = RemoteIDNeighbourSource with the other keys as its settings (the control step
    comes from environment.control_timestep). Without a seed the source uses seed 0, so two runs of the
    same config hear exactly the same messages (the generator is not reseeded between episodes)."""
    cfg = dict((config.get('observation') or {}).get('neighbour_source') or {})
    kind = cfg.pop('kind', 'truth')
    if kind == 'truth':
        return TruthNeighbourSource()
    dt = float(config['environment'].get('control_timestep', 0.032))
    if kind == 'remote_id':
        cfg.setdefault('seed', 0)
        return RemoteIDNeighbourSource(dt, **cfg)
    if kind == 'fused':
        return FusedNeighbourSource(dt, **cfg)
    raise ValueError(f"observation.neighbour_source.kind must be 'truth', 'remote_id' or 'fused', got {kind!r}")
