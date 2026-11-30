"""An excitable cortical sheet around a centre: who sets the direction of a travelling wave?

Ye, Steinmetz and colleagues (bioRxiv 2023.12.07.570517) found spiral waves sweeping
around the middle of mouse somatosensory cortex, with local axons arranged in circles
around that centre (measured as *axes*, so they favour going around, not a direction),
and mirrored rotation between hemispheres. Astra (GatingAsConsciousness, WAVE.md) showed
on a ring that the fatigue a wave leaves behind can carry its direction: reflect only
the fatigue and the wave reverses.

Here the two meet. The sheet is an annulus (rings x angles) around a centre.

  u   activity in [0, 1]
  v   fatigue (slow; accumulates where activity has been)
  u'  = sigmoid(gain * (W u - theta - c * v)) + noise
  v'  = v + (u - v) / tau

Wiring W, distance-based within radius `reach`, multiplied by an orientation factor of the
displacement d relative to the local counterclockwise tangent t:
  isotropic : 1
  axial     : 1 + alpha * (d.t)^2          (circular axons as axes: around, either way)
  chiral    : (1 + alpha*(d.t)^2) * (1 + eps * (d.t))   (a built-in twist; eps>0 favours
              the wave arriving from the clockwise side, i.e. counterclockwise travel)

Direction is measured as the unwrapped angular motion of the activity centroid.
"""
import numpy as np


class Sheet:
    def __init__(self, n_ang=96, n_rad=5, r0=8.0, reach=2.2, wiring="isotropic", alpha=0.0,
                 eps=0.0, gain=12.0, theta=0.55, c=1.2, tau=12.0, w_scale=None, noise=0.0, seed=0):
        self.n_ang, self.n_rad = n_ang, n_rad
        ang = np.repeat(np.arange(n_ang) * 2 * np.pi / n_ang, n_rad)
        rad = np.tile(r0 + np.arange(n_rad), n_ang)
        self.phi = ang
        self.xy = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
        N = len(ang)
        d = self.xy[None, :, :] - self.xy[:, None, :]          # from i to j: x_j - x_i
        dist = np.linalg.norm(d, axis=2)
        W = np.exp(-dist ** 2 / (2 * (reach / 2) ** 2)) * (dist <= reach) * (dist > 0)
        # tangent (counterclockwise) at the receiving site i
        t = np.stack([-np.sin(ang), np.cos(ang)], 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            # unit vector from the sender j to the receiver i
            u_ji = -d / np.where(dist[..., None] > 0, dist[..., None], 1)
        dt = np.einsum("ijk,ik->ij", u_ji, t)                     # >0: signal travels counterclockwise
        if wiring in ("axial", "chiral"):
            W = W * (1 + alpha * dt ** 2)
        if wiring == "chiral":
            W = W * np.clip(1 + eps * dt, 0, None)
        W = W / W.sum(1, keepdims=True)                           # same total input everywhere
        self.W = W * (w_scale if w_scale else 1.0)
        self.gain, self.theta, self.c, self.tau, self.noise = gain, theta, c, tau, noise
        self.rng = np.random.default_rng(seed)
        self.N = N

    def step(self, u, v):
        drive = self.W @ u - self.theta - self.c * v
        un = 1 / (1 + np.exp(-self.gain * drive))
        if self.noise:
            un = np.clip(un + self.noise * self.rng.normal(size=self.N), 0, 1)
        vn = v + (u - v) / self.tau
        return un, vn

    def columns(self, u):
        return u.reshape(self.n_ang, self.n_rad).mean(1)

    def segments(self, u):
        col = self.columns(u) > 0.3
        return int(np.sum(col & ~np.roll(col, 1))) if col.any() and not col.all() else int(col.all())

    def centroid_angle(self, u):
        z = (u * np.exp(1j * self.phi)).sum()
        return np.angle(z), abs(z) / max(u.sum(), 1e-9)

    def patch(self, centre_ang, width=4, fatigue_side=None, fatigue=1.0, fatigue_len=10):
        """Initial activity patch; optional fatigue trail on one side ('cw' or 'ccw')."""
        u = np.zeros(self.N)
        v = np.zeros(self.N)
        k = np.round((self.phi / (2 * np.pi)) * self.n_ang).astype(int) % self.n_ang
        c = int(round(centre_ang / (2 * np.pi) * self.n_ang)) % self.n_ang
        off = (k - c + self.n_ang // 2) % self.n_ang - self.n_ang // 2
        u[np.abs(off) <= width // 2] = 1.0
        if fatigue_side == "cw":       # tired behind it on the clockwise side -> moves counterclockwise
            v[(off < -width // 2) & (off >= -width // 2 - fatigue_len)] = fatigue
        elif fatigue_side == "ccw":
            v[(off > width // 2) & (off <= width // 2 + fatigue_len)] = fatigue
        return u, v

    def reflect_fatigue(self, u, v):
        """Reflect only the fatigue pattern across the angle of the activity centroid.
        Activity is left exactly as it is."""
        a0, _ = self.centroid_angle(u)
        c = (a0 % (2 * np.pi)) / (2 * np.pi) * self.n_ang
        V = v.reshape(self.n_ang, self.n_rad)
        src = np.round(2 * c - np.arange(self.n_ang)).astype(int) % self.n_ang
        return V[src].reshape(-1)

    def run(self, u, v, steps):
        """Returns (u, v, unwrapped angle trace, alive)."""
        angs = []
        prev = None
        total = 0.0
        for _ in range(steps):
            u, v = self.step(u, v)
            if self.columns(u).max() < 0.3:   # no pulse left (a faint background is not a wave)
                return u, v, angs, False
            a, _ = self.centroid_angle(u)
            if prev is not None:
                total += (a - prev + np.pi) % (2 * np.pi) - np.pi
            prev = a
            angs.append(total)
        return u, v, angs, True
