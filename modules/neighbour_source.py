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
    Each receiver i misses a message with probability drop_prob, and hears nothing from a drone
    further away than range_m (None = any distance). i keeps the latest message from each j; with
    dead_reckoning it moves that message forward by its velocity times its age. A message older
    than max_age_s is forgotten (known = False).

    A message is labelled with the moment its state was true. A delay that is not a whole number
    of control steps is served by the state one step older (labelled with that state's own time),
    and at the start of an episode nothing delayed has arrived yet.

    rate_hz >= 1 / dt with no noise, loss, delay or range reproduces the truth source exactly.
    """
    shared = False

    def __init__(self, dt, rate_hz=1.0, pos_noise_m=0.0, pos_noise_tau_s=0.0, vel_noise_ms=0.0,
                 drop_prob=0.0, latency_s=0.0, range_m=None, max_age_s=3.0, dead_reckoning=True,
                 seed=None):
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
        self.n = None

    def reset(self):
        self.n = None

    def _start(self, n):
        self.n, self.t = n, 0.0
        self.msg_pos = np.zeros((n, n, 3))
        self.msg_vel = np.zeros((n, n, 3))
        self.msg_t = np.full((n, n), -np.inf)           # when the state in i's message from j was true
        # the first broadcast of each drone falls somewhere in its first period
        self.next_tx = self.rng.uniform(0.0, self.period, n)
        self.bias = self.rng.normal(0.0, self.pos_noise_m, (n, 3)) if self.pos_noise_m > 0 else np.zeros((n, 3))
        self.history = []                                # (t, positions, velocities), for the delay

    def _state_at(self, t, positions, velocities):
        """The newest true state at or before time t, with the moment it was true: (ts, pos, vel), or
        None if there is none yet (at the start of an episode a delayed message is still on its way)."""
        if self.latency_s <= 0:
            return t, positions, velocities
        ts, p, v = self.history[0]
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
            self._start(n)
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


def make_source(config):
    """observation.neighbour_source from the config: missing or kind 'truth' = the exact truth source;
    kind 'remote_id' = RemoteIDNeighbourSource with the other keys as its settings (the control step
    comes from environment.control_timestep). Without a seed the source uses seed 0, so two runs of the
    same config hear exactly the same messages (the generator is not reseeded between episodes)."""
    cfg = dict((config.get('observation') or {}).get('neighbour_source') or {})
    kind = cfg.pop('kind', 'truth')
    if kind == 'truth':
        return TruthNeighbourSource()
    if kind == 'remote_id':
        cfg.setdefault('seed', 0)
        dt = float(config['environment'].get('control_timestep', 0.032))
        return RemoteIDNeighbourSource(dt, **cfg)
    raise ValueError(f"observation.neighbour_source.kind must be 'truth' or 'remote_id', got {kind!r}")
