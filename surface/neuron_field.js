// E9 neuron field, line-for-line port of surface/neuron_field.py (see there for the rules).
// Arrays are flat, row-major: unit (b, u) is index b * I + u, head (b, h) is b * H + h.

export const NDEFAULTS = {
  G: 1.0, tau: 8.0, lam: 0.7, theta: 5.0, beta: 0.3, tau_q: 20.0, quiet: 0.5, m_tc: 200.0, g_max: 1.5,
  lam_h: 0.7, theta_h: 6.0, clamp_k: 3, refr: 6, kappa: 2.0, kappa_h: 2.0, ngram: 4, rep_tc: 10.0,
  rep0: 0.1, eps: 1e-6, a_clip: 2.0, rep_window: 64, boost_max: 2.0,
};

export class NeuronField {
  constructor(B, I, H, mode = 'full', opts = {}, perms = null) {
    this.p = { ...NDEFAULTS, ...opts };
    this.mode = mode; this.B = B; this.I = I; this.H = H;
    this.m = null; this.mh = null;
    this.s = new Float64Array(B * I); this.f = new Float64Array(B * I); this.q = new Float64Array(B * I);
    this.S = new Float64Array(B * H); this.clamp = new Int32Array(B * H); this.refr = new Int32Array(B * H);
    this.rep = 0; this.gen = []; this.nClamps = 0; this.nLoops = 0;
    // fixed permutations for the shuffled control (given, or made here)
    this.permU = perms ? perms.u : Array.from({ length: B }, () => shuffle(I));
    this.permH = perms ? perms.h : Array.from({ length: B }, () => shuffle(H));
    this.lastF = new Float32Array(B * I).fill(1); this.lastH = new Float32Array(B * H).fill(1);
  }

  Geff() {
    const p = this.p;
    return (this.mode === 'full' || this.mode === 'full_loop' || this.mode === 'shuffled')
      ? p.G * Math.min(p.boost_max, Math.exp(p.kappa * (this.rep - p.rep0))) : p.G;
  }

  gains() {
    const { B, I, H, p } = this;
    const fg = new Float32Array(B * I), hg = new Float32Array(B * H);
    if (this.mode === 'off') { fg.fill(1); hg.fill(1); }
    else {
      const G = this.Geff();
      for (let i = 0; i < B * I; i++) {
        const boost = 1 + p.beta * (1 - Math.exp(-this.q[i] / p.tau_q));
        fg[i] = Math.min(p.g_max, Math.exp(-G * this.f[i]) * boost);
      }
      for (let i = 0; i < B * H; i++) hg[i] = (this.mode !== 'neuron' && this.clamp[i] > 0) ? 0 : 1;
      if (this.mode === 'shuffled') {
        const f2 = new Float32Array(B * I), h2 = new Float32Array(B * H);
        for (let b = 0; b < B; b++) {
          for (let u = 0; u < I; u++) f2[b * I + u] = fg[b * I + this.permU[b][u]];
          for (let h = 0; h < H; h++) h2[b * H + h] = hg[b * H + this.permH[b][h]];
        }
        fg.set(f2); hg.set(h2);
      }
    }
    let anyNo = false; for (let i = 0; i < hg.length; i++) if (hg[i] === 0) { anyNo = true; break; }
    const loop = this.mode === 'full_loop' && anyNo;
    if (loop) this.nLoops++;
    this.lastF = fg; this.lastH = hg;
    return { fg, hg, loop };
  }

  // n steps pass without driving the units (the user's message read in one pass): recovery
  rest(n) {
    if (n <= 0) return;
    const p = this.p, d = Math.exp(-n / p.tau), ls = Math.pow(p.lam, n), lh = Math.pow(p.lam_h, n);
    for (let i = 0; i < this.f.length; i++) { this.f[i] *= d; this.s[i] *= ls; }
    for (let i = 0; i < this.S.length; i++) {
      this.S[i] *= lh;
      const left = Math.max(0, this.clamp[i] - n);
      this.refr[i] = (this.clamp[i] > 0 && left === 0) ? Math.max(0, p.refr - (n - this.clamp[i])) : Math.max(0, this.refr[i] - n);
      this.clamp[i] = left;
    }
  }

  observe(ffnAct, headAct, token) {
    const { B, I, H, p } = this;
    if (this.m === null) {
      this.m = Float64Array.from(ffnAct, v => v + p.eps);
      this.mh = Float64Array.from(headAct, v => v + p.eps);
    }
    const a = new Float64Array(B * I), b = new Float64Array(B * H);
    for (let i = 0; i < B * I; i++) { a[i] = ffnAct[i] / (this.m[i] + p.eps); this.m[i] += (ffnAct[i] - this.m[i]) / p.m_tc; }
    for (let i = 0; i < B * H; i++) { b[i] = headAct[i] / (this.mh[i] + p.eps); this.mh[i] += (headAct[i] - this.mh[i]) / p.m_tc; }
    this.gen.push(token);
    const N = p.ngram;
    let stale = false;
    if (this.gen.length >= N) {
      const tail = this.gen.slice(-N).join(','), hist = this.gen.slice(Math.max(0, this.gen.length - 1 - p.rep_window), -1);
      for (let i = 0; i + N <= hist.length && !stale; i++) if (hist.slice(i, i + N).join(',') === tail) stale = true;
    }
    this.lastStale = stale;
    this.rep += ((stale ? 1 : 0) - this.rep) / p.rep_tc;
    if (this.mode === 'off' || this.mode === 'yoked') return;
    const decay = Math.exp(-1 / p.tau);
    for (let i = 0; i < B * I; i++) {
      this.s[i] = p.lam * this.s[i] + Math.min(a[i], p.a_clip);
      this.f[i] = this.f[i] * decay + Math.max(0, this.s[i] - p.theta);
      this.q[i] = a[i] < p.quiet ? this.q[i] + 1 : 0;
    }
    if (this.mode === 'neuron') return;
    const th = p.theta_h * Math.exp(p.kappa_h * (this.rep - p.rep0));
    for (let i = 0; i < B * H; i++) {
      this.S[i] = p.lam_h * this.S[i] + Math.min(b[i], p.a_clip);
      const clamped = this.clamp[i] > 0, ending = clamped && this.clamp[i] === 1;
      if (clamped) this.clamp[i] -= 1;
      if (ending) this.refr[i] = p.refr; else if (!clamped && this.refr[i] > 0) this.refr[i] -= 1;
      if (!clamped && this.refr[i] === 0 && this.S[i] > th) { this.clamp[i] = p.clamp_k; this.S[i] = 0; this.nClamps++; }
    }
  }
}

function shuffle(n) {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
