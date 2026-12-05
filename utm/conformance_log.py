"""
conformance_log.py
------------------
How far each drone strays from its booking, in time and in space: the measurement behind sizing
booking margins for a given pilot (paper: does the learned pilot keep to the air and the times it
booked, and how much margin would it need?).

The Monitor (utm/conformance.py) says *whether* a drone is outside its booking (late, off_route,
...), debounced, as events. This log says *by how much*, at every UTM tick, from the simulator's
true positions (the pilot's own behaviour, not the telemetry noise). It only reads; it changes
nothing the UTM or the drones do.

For a planned drone at true position p at time t, with its current booking (the newest approved
decision: a re-plan replaces it):
    k       the sample of the booked profile (planner.profile: tau, x, y, z every s.dt) nearest
            to p in 3D; ties go to the earliest
    late_s  t - (t_dep + tau_k): + behind its booked times, - ahead of them
    xy_m    horizontal distance from p to sample k: how far it is from its booked path
    dz_m    p.z - z_k
A drone that dodges inside its tube has a small xy_m; one that flies slower than booked has a
growing late_s. Known limit: on a route that passes the same place twice the nearest sample can be
the other pass; the routes here (A* on a grid, smoothed) do not.

    log = ConformanceLog(lookup=lambda fid: decision or None, profile=sky.profile, radius=sky.s.radius)
    log.record(t, {fid: (x, y, z), ...})                 # every UTM tick, airborne planned drones only
    log.report({fid: 'clean' | 'disrupted' | ...})       # per flight + pooled by tag
"""

import numpy as np

QUANTILES = (50, 90, 95, 99)


class ConformanceLog:
    def __init__(self, lookup, profile, radius):
        self.lookup = lookup              # fid -> its current approved decision, or None (an intruder)
        self.profile = profile            # planner.profile(route_xy, layer, z_start) -> ([(tau, x, y, z)], ...)
        self.radius = float(radius)       # m: the booking's half-width (StrategicSettings.radius)
        self._prof = {}                   # fid -> (decision, array of (tau, x, y, z)): keyed on the decision object
        self.samples = {}                 # fid -> list of (t, late_s, xy_m, dz_m)
        self.replans = {}                 # fid -> how many bookings it was measured against

    def _profile(self, d):
        cached = self._prof.get(d.id)
        if cached is None or cached[0] is not d:
            route = [(x, y) for x, y, _ in d.waypoints[1:-1]]
            prof, _ = self.profile(route, d.layer, d.waypoints[0][2])
            cached = self._prof[d.id] = (d, np.asarray(prof, dtype=float))
            self.replans[d.id] = self.replans.get(d.id, 0) + 1
        return cached[1]

    def record(self, t, positions):
        """positions: {flight id: (x, y, z)} true positions of the airborne drones. Drones without an
        approved booking are skipped."""
        for fid, pos in positions.items():
            d = self.lookup(fid)
            if d is None or getattr(d, 'status', 'approved') != 'approved':
                continue
            prof = self._profile(d)
            p = np.asarray(pos, dtype=float)
            k = int(np.argmin(np.linalg.norm(prof[:, 1:] - p, axis=1)))
            late = float(t) - (d.t_dep + prof[k, 0])
            xy = float(np.hypot(*(p[:2] - prof[k, 1:3])))
            self.samples.setdefault(fid, []).append((float(t), late, xy, float(p[2] - prof[k, 3])))

    def flight(self, fid):
        """One flight's numbers, or None if it was never measured."""
        s = self.samples.get(fid)
        if not s:
            return None
        a = np.asarray(s)
        late, xy, dz = a[:, 1], a[:, 2], a[:, 3]
        return {'samples': len(a), 'bookings': self.replans.get(fid, 1),
                'final_late_s': round(float(late[-1]), 2), 'max_late_s': round(float(late.max()), 2),
                'min_late_s': round(float(late.min()), 2), 'p95_late_s': round(float(np.percentile(late, 95)), 2),
                'max_xy_m': round(float(xy.max()), 3), 'p95_xy_m': round(float(np.percentile(xy, 95)), 3),
                'max_abs_dz_m': round(float(np.abs(dz).max()), 3),
                'outside_share': round(float(np.mean(xy > self.radius)), 4)}

    def report(self, tags=None):
        """{'flights': {fid: {..., 'tag'}}, 'by_tag': {tag: pooled numbers}}. tags: {fid: tag}; untagged
        flights are 'clean'. Pooled: quantiles over every sample (late_s, xy_m) and over flights
        (final_late_s, max_late_s, max_xy_m), and the share of samples outside the booking's radius."""
        tags = tags or {}
        flights = {}
        for fid in self.samples:
            f = self.flight(fid)
            if f is not None:
                flights[fid] = {**f, 'tag': tags.get(fid, 'clean')}
        by_tag = {}
        for tag in sorted({f['tag'] for f in flights.values()}):
            ids = [fid for fid, f in flights.items() if f['tag'] == tag]
            a = np.concatenate([np.asarray(self.samples[fid]) for fid in ids])
            q = lambda v: {f'p{p}': round(float(np.percentile(v, p)), 3) for p in QUANTILES}   # noqa: E731
            by_tag[tag] = {'flights': len(ids), 'samples': len(a),
                           'late_s': q(a[:, 1]), 'xy_m': q(a[:, 2]),
                           'final_late_s': q([flights[f]['final_late_s'] for f in ids]),
                           'max_late_s': q([flights[f]['max_late_s'] for f in ids]),
                           'max_xy_m': q([flights[f]['max_xy_m'] for f in ids]),
                           'outside_share': round(float(np.mean(a[:, 2] > self.radius)), 4)}
        return {'radius_m': self.radius, 'flights': flights, 'by_tag': by_tag}
