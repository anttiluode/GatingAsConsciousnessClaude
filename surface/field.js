// The surface field, JavaScript port of surface/field.py (same rules, same defaults).
// A sheet of seesaws over a language model's context: one unit per line of the context,
// fatigue from the attention each unit receives, a recovery time each unit learns from
// whether the model is repeating itself, Hebbian lateral links, one global gain G.

export const DEFAULTS = {
  G: 2.0, tau: 6.0, tau_lo: 1.0, tau_hi: 200.0, eta: 0.3, rho: 0.25, ngram: 4,
  lat_rate: 0.05, lat_decay: 0.98, lat_gain: 1.0, kappa: 2.0, rep_tc: 10.0,
  bias_lo: -12.0, bias_hi: 3.0, gen_unit_max: 16, layers: 'all',
};

export class SurfaceField {
  constructor(mode = 'self', opts = {}) {
    this.p = { ...DEFAULTS, ...opts };
    this.mode = mode;
    this.unitOf = [];          // unit id per position
    this.units = [];           // {content, f, tau, lat, ids:[], role, m}
    this.hebb = new Map();     // "a,c" -> weight
    this.G = this.p.G;
    this.rep = 0;
    this.gen = [];
    this.cur = null;
    this.breakIds = new Set();
    this.lastBias = [];
  }

  newUnit(role, content) {
    this.units.push({ content, f: 0, tau: this.p.tau, lat: 0, ids: [], role, m: 0 });
    return this.units.length - 1;
  }

  // a segment of prompt tokens forms one unit; content=false protects it (template, sink)
  addSegment(ids, role, content) {
    if (!ids.length) return;
    const u = this.newUnit(role, content);
    for (const t of ids) { this.unitOf.push(u); this.units[u].ids.push(t); }
  }

  // start (or restart) the unit the model is writing now
  openWriting() {
    if (this.cur !== null && this.units[this.cur].ids.length === 0) return;
    this.cur = this.newUnit('model', false);
  }

  closeWriting() {
    if (this.cur === null) return;
    if (this.units[this.cur].ids.length) this.units[this.cur].content = true;
    this.cur = null;
  }

  biasPerUnit() {
    const n = this.units.length, b = new Array(n).fill(0);
    if (this.mode === 'off') return b;
    for (let u = 0; u < n; u++) {
      const U = this.units[u];
      if (!U.content) continue;
      const v = -this.G * U.f + (this.mode === 'self' ? U.lat : 0);
      b[u] = Math.max(this.p.bias_lo, Math.min(this.p.bias_hi, v));
    }
    return b;
  }

  // surface tensor data [L, K] for the next forward pass
  surface(K, L) {
    const b = this.biasPerUnit();
    this.lastBias = b;
    const per = new Float32Array(K);
    const n = Math.min(K, this.unitOf.length);
    for (let i = 1; i < n; i++) per[i] = b[this.unitOf[i]];    // position 0, the attention sink, is never touched
    const out = new Float32Array(L * K);
    const from = this.p.layers === 'upper' ? Math.floor(L / 2) : 0;
    for (let l = from; l < L; l++) out.set(per, l * K);
    return out;
  }

  // received: Float32Array [K] (attention of the newest token); token: what that pass produced
  observe(received, token) {
    const n = this.units.length, mass = new Float64Array(n);
    const lim = Math.min(received.length, this.unitOf.length);
    for (let i = 1; i < lim; i++) mass[this.unitOf[i]] += received[i];
    const cont = [];
    for (let u = 0; u < n; u++) if (this.units[u].content) cont.push(u);
    let mean = 0; for (const u of cont) mean += mass[u]; mean /= Math.max(cont.length, 1);
    const m = new Float64Array(n);
    for (const u of cont) m[u] = mean > 0 ? Math.min(3, mass[u] / mean) : 0;
    for (let u = 0; u < n; u++) this.units[u].m = m[u];
    // was the token new, or a repeat of a recent n-gram?
    this.gen.push(token);
    const N = this.p.ngram;
    let stale = false;
    if (this.gen.length >= N) {
      const tail = this.gen.slice(-N).join(',');
      const hist = this.gen.slice(0, -1);
      for (let i = 0; i + N <= hist.length && !stale; i++) if (hist.slice(i, i + N).join(',') === tail) stale = true;
    }
    this.lastStale = stale;
    this.rep += ((stale ? 1 : 0) - this.rep) / this.p.rep_tc;
    if (this.mode === 'fixed' || this.mode === 'self') {
      for (const u of cont) { const U = this.units[u]; U.f = U.f * Math.exp(-1 / U.tau) + m[u]; }
    }
    if (this.mode === 'self') {
      const { eta, rho } = this.p;
      for (const u of cont) {
        if (m[u] > 0) {
          const k = stale ? 1 : -rho / (1 - rho);
          const U = this.units[u];
          U.tau = Math.min(this.p.tau_hi, Math.max(this.p.tau_lo, U.tau * Math.exp(eta * k * m[u])));
        }
      }
      const top = cont.slice().sort((a, b) => m[b] - m[a]).slice(0, 4);
      for (let i = 0; i < top.length; i++) for (let j = i + 1; j < top.length; j++) {
        const a = Math.min(top[i], top[j]), c = Math.max(top[i], top[j]), key = a + ',' + c;
        this.hebb.set(key, (this.hebb.get(key) || 0) * this.p.lat_decay + this.p.lat_rate * m[a] * m[c]);
      }
      for (const U of this.units) U.lat *= this.p.lat_decay;
      if (!stale) {
        for (const [key, w] of this.hebb) {
          const [a, c] = key.split(',').map(Number);
          this.units[a].lat += this.p.lat_gain * w * m[c];
          this.units[c].lat += this.p.lat_gain * w * m[a];
        }
      }
      this.G = this.p.G * Math.exp(this.p.kappa * (this.rep - 0.1));
    } else {
      this.G = this.p.G;
    }
    // the produced token will enter the context in the unit being written
    if (this.cur === null) this.openWriting();
    this.unitOf.push(this.cur);
    this.units[this.cur].ids.push(token);
    if (this.breakIds.has(token) || this.units[this.cur].ids.length >= this.p.gen_unit_max) {
      this.closeWriting();
      this.openWriting();
    }
  }
}
