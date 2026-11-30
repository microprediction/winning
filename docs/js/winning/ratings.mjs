// ratings.mjs -- the browser port of winning.ratings' per-entity tracker.
//
// Python (winning/ratings/tracker.py, nway.py, market.py, orders.py,
// _contrast.py) is the reference; this file follows it line for line where
// it can and says where it does not. Parity vectors: js/ratings/
// gen_test_vectors.py -> js/ratings/test_vectors.json, checked by
// js/ratings/test_parity.mjs.
//
// Ported (slice A, issue #1098): the tracker on races -- a finishing order
// (exact ordered-statistics update), scores (performances on the ability
// unit, min-wins: margins in lengths times a calibrated scale), and market
// prices -- with predict, rating, evidence, entities joining at the prior
// and walkForward; the order converters; orderLoglik; updateRankingExact;
// updateMarket for a uniform noise variance.
//
// Not ported yet, and refused by name rather than ignored: bases other than
// normal, block correlation (groups / rho), prefix / top / memberOfTop,
// winner-only outcomes, order_method "moment" and "augmented", and a
// per-runner tau2 that is not uniform.
//
// Conventions as in Python: this module speaks max-wins abilities (higher is
// better); the race engine speaks min-wins, so predict prices -m. A dead heat
// is a zero margin and goes through the scores path unchanged.

import { ndtr, logndtr, checkOpts, asLoadings } from "./core.mjs";
import { raceProbabilities, abilitiesFromRace } from "./races.mjs";
import { topKProbabilities } from "./topk.mjs";

const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);
const ORDER_TINY = 1e-250;          // nway._ORDER_TINY (#655)
const ORDER_SHIFT_TOL = 1e-6;       // nway._ORDER_SHIFT_TOL (#1079)
const EPS = 2.220446049250313e-16;

/* ---- input contracts (ratings/_checks.py, outcomes.as_order) ---------- */

const isInt = x => typeof x === "number" && Number.isInteger(x);

function asArray(x, name) {
  if (x == null || typeof x === "string" || typeof x[Symbol.iterator] !== "function")
    throw new Error(`${name} must be an array; got ${x === null ? "null" : typeof x}`);
  return Array.from(x);
}

const AS_ORDER_OPTS = new Set(["full", "minLen"]);

export function asOrder(order, n, name = "order", opts = {}) {
  checkOpts(opts, AS_ORDER_OPTS, "asOrder");
  const { full = false, minLen = 1 } = opts;
  const a = asArray(order, name);
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    if (typeof x !== "number" || !Number.isFinite(x) || !Number.isInteger(x))
      throw new Error(`${name}[${i}] = ${String(x)} is not an integer label; it would be truncated, not rejected`);
  }
  if (a.length < minLen)
    throw new Error(`${name} needs at least ${minLen} label(s); got ${a.length}`);
  for (let i = 0; i < a.length; i++)
    if (a[i] < 0 || a[i] >= n)
      throw new Error(`${name}[${i}] = ${a[i]} is outside 0..${n - 1} (a negative label would silently index from the end)`);
  const seen = new Set();
  for (const x of a) {
    if (seen.has(x))
      throw new Error(`${name} repeats label ${x}: a runner cannot finish twice, and a repeat scored as ordinary evidence (probabilities above one)`);
    seen.add(x);
  }
  if (full && a.length !== n)
    throw new Error(`${name} must be a complete order of all ${n} labels; got ${a.length}`);
  return a;
}

export function requireDistinct(ids, name = "runners") {
  const seen = new Map();
  ids.forEach((r, pos) => {
    if (seen.has(r))
      throw new Error(`${name} repeats ${JSON.stringify(r)} at positions ${seen.get(r)} and ${pos}; the entities in one contest must be distinct`);
    seen.set(r, pos);
  });
}

function asObservation(x, k, name) {
  const a = asArray(x, name).map(Number);
  if (a.length !== k)
    throw new Error(`${name} must have one entry per runner; got length ${a.length} for ${k}`);
  const bad = a.findIndex(y => !Number.isFinite(y));
  if (bad >= 0) throw new Error(`${name}[${bad}] = ${a[bad]} is not finite`);
  return a;
}

function asNoiseVariances(x, k, name) {
  const A = typeof x === "number" ? new Array(k).fill(x) : asArray(x, name).map(Number);
  if (A.length !== k)
    throw new Error(`${name} must be a scalar or one variance per observed row (${k}); got length ${A.length}`);
  for (const y of A) {
    if (!Number.isFinite(y)) throw new Error(`${name} must be a finite noise variance; got ${y}`);
    if (y < 0) throw new Error(`${name} must be a non-negative noise variance; got ${y}`);
  }
  return A;
}

function asVariance(v, n, name = "v") {
  const A = typeof v === "number" ? new Array(n).fill(v) : asArray(v, name).map(Number);
  if (A.length !== n) throw new Error(`${name} must be a scalar or have length ${n}; got ${A.length}`);
  const top = Math.max(0, ...A.map(Math.abs));
  for (const y of A) {
    if (!Number.isFinite(y)) throw new Error(`${name} must be finite; got ${y}`);
    if (y < -1e-12 * top) throw new Error(`${name} must be non-negative; got ${y}`);
  }
  return A.map(y => Math.max(y, 0));
}

function asMeans(m) {
  const a = asArray(m, "m").map(Number);
  const bad = a.findIndex(y => !Number.isFinite(y));
  if (bad >= 0) throw new Error(`m[${bad}] = ${a[bad]} is not finite`);
  return a;
}

function requireNormal(base, where) {
  if (base !== "normal")
    throw new Error(`${where}: base ${JSON.stringify(base)} is not ported to the browser yet (normal only); use the python package`);
}

/* ---- finishing-order converters (ratings/orders.py) ------------------- */

function distinctFinite(x, name) {
  const a = asArray(x, name).map(Number);
  if (a.length === 0 || !a.every(Number.isFinite))
    throw new Error(`${name} must be a non-empty array of finite values`);
  if (new Set(a).size !== a.length)
    throw new Error(`${name} contain a tie; a finishing order needs distinct values (omit non-finishers rather than tying them)`);
  return a;
}

// stable argsort, as np.argsort(kind="stable")
const argsortBy = (a, key) => a.map((_, i) => i).sort((i, j) => key(a[i]) - key(a[j]) || i - j);

export function orderFromPositions(positions) {
  return argsortBy(distinctFinite(positions, "positions"), x => x);
}
export function orderFromPerformance(perf) {
  return argsortBy(distinctFinite(perf, "performances"), x => -x);
}
export function orderFromTimes(times) {
  return argsortBy(distinctFinite(times, "times"), x => x);
}
export function positionsFromOrder(order) {
  const o = asArray(order, "order");
  if (o.length === 0 || !o.every(isInt))
    throw new Error("order must be a non-empty array of integer entrant indices");
  const sorted = [...o].sort((a, b) => a - b);
  if (!sorted.every((x, i) => x === i))
    throw new Error("order must be a permutation of 0..K-1 (a partial order has no positions for the omitted entrants)");
  const pos = new Array(o.length);
  o.forEach((e, k) => { pos[e] = k; });
  return pos;
}

/* ---- Gaussian evidence on the contrast space (ratings/_contrast.py) --- */

const basisCache = new Map();
function contrastBasis(k) {          // orthonormal (k, k-1) Helmert basis
  let B = basisCache.get(k);
  if (!B) {
    B = Array.from({ length: k }, () => new Array(Math.max(k - 1, 0)).fill(0));
    for (let j = 1; j < k; j++) {
      const s = Math.sqrt(j * (j + 1));
      for (let i = 0; i < j; i++) B[i][j - 1] = 1 / s;
      B[j][j - 1] = -j / s;
    }
    basisCache.set(k, B);
  }
  return B;
}

// symmetric eigendecomposition by cyclic Jacobi: the fields are small (k <~ 30)
function symEig(A) {
  const n = A.length;
  const a = A.map(r => r.slice());
  const U = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0, tot = 0;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      tot += a[i][j] * a[i][j];
      if (i !== j) off += a[i][j] * a[i][j];
    }
    if (off <= 1e-30 * tot || off === 0) break;
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      const apq = a[p][q];
      if (apq === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const ukp = U[k][p], ukq = U[k][q];
        U[k][p] = c * ukp - s * ukq; U[k][q] = s * ukp + c * ukq;
      }
    }
  }
  return { lam: a.map((r, i) => r[i]), U };
}

export function contrastGaussianLogZ(r, M, scale = null) {
  return contrastGaussian(r, M, scale).logZ;
}

// ratings/_contrast.py::contrast_gaussian: the evidence of the centred residual
// r under N(0, M) on the contrast space, and the pseudo-inverse of M there.
export function contrastGaussian(r, M, scale = null) {
  const k = r.length;
  if (k < 2) return { logZ: 0, Minv: Array.from({ length: k }, () => new Array(k).fill(0)) };
  const B = contrastBasis(k);
  const MB = M.map(row => B[0].map((_, j) => row.reduce((s, x, i) => s + x * B[i][j], 0)));
  const Mc = B[0].map((_, a) => B[0].map((_, b) => {
    let s = 0;
    for (let i = 0; i < k; i++) s += B[i][a] * MB[i][b];
    return s;
  }));
  for (let a = 0; a < k - 1; a++) for (let b = a + 1; b < k - 1; b++) {
    const s = 0.5 * (Mc[a][b] + Mc[b][a]); Mc[a][b] = s; Mc[b][a] = s;
  }
  const { lam, U } = symEig(Mc);
  const top = Math.max(Math.max(...lam.map(Math.abs)), 1e-300);
  const keep = lam.map(l => l > 16 * k * EPS * top);
  const Br = B[0].map((_, j) => r.reduce((s, x, i) => s + x * B[i][j], 0));
  const z = lam.map((_, c) => Br.reduce((s, x, i) => s + U[i][c] * x, 0));
  if (!keep.every(Boolean)) {
    const ref = scale == null ? Math.hypot(...r) : scale;
    const off = Math.hypot(...z.filter((_, c) => !keep[c]));
    if (off > 1e-8 * Math.max(ref, 1e-300) && off > 0)
      throw new Error(`observation lies outside the support of its model: a contrast with zero modelled variance moved by ${off.toPrecision(3)}. Its likelihood is zero; add measurement noise if such contrasts can vary.`);
  }
  let q = 0, ld = 0, nk = 0;
  for (let c = 0; c < lam.length; c++) if (keep[c]) {
    q += z[c] * z[c] / lam[c]; ld += Math.log(lam[c]); nk++;
  }
  // W = B U[:, keep]; Minv = (W / lam) W'
  const cols = lam.map((_, c) => c).filter(c => keep[c]);
  const W = B.map(row => cols.map(c => row.reduce((s, x, i) => s + x * U[i][c], 0)));
  const Minv = W.map(wi => W.map(wj => cols.reduce((s, c, t) => s + wi[t] * wj[t] / lam[c], 0)));
  return { logZ: -0.5 * (q + ld + nk * Math.log(2 * Math.PI)), Minv };
}

/* ---- conjugate contrast update (ratings/market.py::update_market) ----- */

const MARKET_OPTS = new Set(["tau2", "invert", "D", "base", "points"]);

export function updateMarket(m, v, pMarket, opts = {}) {
  checkOpts(opts, MARKET_OPTS, "updateMarket");
  // D, base and points are the market's pricing model, read only on the
  // default inversion; a caller's invert= replaces that model wholesale
  const { tau2 = 0.25, invert = null, D = null, base = "normal", points = 257 } = opts;
  m = asMeans(m);
  const n = m.length;
  v = asVariance(v, n);
  let y;
  if (invert == null) {
    const p = asObservation(pMarket, n, "p_market");
    requireNormal(base, "updateMarket");
    const a = abilitiesFromRace(p, D == null ? { base, points } : { D, base, points });
    y = asObservation(a.map(x => -x), n, "invert(p_market)");
  } else {
    y = asObservation(invert(pMarket), n, "invert(p_market)");
  }
  const ybar = y.reduce((s, x) => s + x, 0) / n;
  y = y.map(x => x - ybar);
  const t2v = asNoiseVariances(tau2, n, "tau2");
  if (!t2v.every(x => x === t2v[0]))
    throw new Error("updateMarket: a per-runner tau2 that is not uniform is not ported to the browser yet; use the python package");
  const t2 = t2v[0];
  const known = v.map(x => x <= 0);
  const u = v.map(x => x * t2 / (x + t2));
  const ub = m.map((mi, i) => (t2 * mi + v[i] * y[i]) / (v[i] + t2));
  const usum = u.reduce((s, x) => s + x, 0);
  const kk = (1 / (n * t2)) / (1 - (1 / (n * t2)) * usum);
  const ubsum = ub.reduce((s, x) => s + x, 0);
  const mu = ub.map((x, i) => x + kk * u[i] * ubsum);
  const vv = u.map(x => x + kk * x * x);
  // evidence: y ~ N(P m, P diag(v + tau2) P) on the contrast space
  const mbar = m.reduce((s, x) => s + x, 0) / n;
  const Pm = m.map(x => x - mbar);
  const d = v.map((x, i) => x + t2v[i]);
  const dbar = d.reduce((s, x) => s + x, 0) / n;
  const M = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) =>
    (i === j ? d[i] : 0) - d[i] / n - d[j] / n + dbar / n));
  const r = y.map((x, i) => x - Pm[i]);
  const logZ = contrastGaussianLogZ(r, M, Math.hypot(...y) + Math.hypot(...Pm));
  return { m: mu, v: vv.map((x, i) => known[i] ? 0 : Math.max(x, 1e-6 * v[i])), logZ };
}

/* ---- the ordered-statistics pass (ratings/nway.py) -------------------- */

function pairContrastLogpGrad(c, s) {
  const z = c / s;
  const lp = logndtr(z);
  return [lp, Math.exp(-0.5 * z * z - LOG_SQRT_2PI - lp) / s];
}

function linspace(lo, hi, L) {        // as numpy: start + i*step, last = stop
  const step = (hi - lo) / (L - 1);
  const x = new Array(L);
  for (let i = 0; i < L; i++) x[i] = lo + i * step;
  x[L - 1] = hi;
  return x;
}

const logaddexp = (a, b) => {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const mx = Math.max(a, b);
  return mx + Math.log1p(Math.exp(-Math.abs(a - b)));
};

function logCum(a, logdx) {          // log trapezoidal cumulative integral of exp(a)
  const L = a.length;
  const out = new Array(L).fill(-Infinity);
  if (L < 2) return out;
  const half = Math.log(0.5);
  let acc = -Infinity;               // logaddexp.accumulate over a[1..i-1]
  for (let i = 1; i < L; i++) {
    const ends = logaddexp(half + a[0], half + a[i]);
    out[i] = logdx + logaddexp(ends, acc);
    if (i < L - 1) acc = logaddexp(acc, a[i]);
  }
  return out;
}

function orderPassLog(m, sd, order, x) {
  const nm = m.length, n = order.length, L = x.length;
  const logdx = Math.log(x[1] - x[0]);
  const lg = [], rr = [];
  for (const j of order) {
    const g = new Array(L), r = new Array(L);
    for (let t = 0; t < L; t++) {
      const z = (x[t] - m[j]) / sd[j];
      g[t] = -0.5 * z * z - Math.log(sd[j] * Math.sqrt(2 * Math.PI));
      r[t] = z / sd[j];
    }
    lg.push(g); rr.push(r);
  }
  const jl = order[n - 1];
  const lT = new Array(n + 1);
  lT[n] = x.map(xt => logndtr((xt - m[jl]) / sd[jl]));
  for (let t = n - 1; t > 1; t--) lT[t] = logCum(lg[t - 1].map((g, i) => g + lT[t + 1][i]), logdx);
  const lse = a => {
    const mx = Math.max(...a);
    const safe = Number.isFinite(mx) ? mx : 0;
    return safe + Math.log(a.reduce((s, y) => s + Math.exp(y - safe), 0));
  };
  const a0 = lg[0].map((g, i) => g + lT[2][i]);
  const logP = logdx + lse(a0);
  const grad = new Array(nm).fill(0);
  if (!Number.isFinite(logP)) return [-Infinity, grad];
  grad[order[0]] = a0.reduce((s, y, i) => s + Math.exp(y + logdx - logP) * rr[0][i], 0);
  let lu = lg[0].map(g => g + logdx);
  for (let t = 2; t < n; t++) {
    const lw = logCum([...lu].reverse(), logdx).reverse();
    let s = 0;
    for (let i = 0; i < L; i++) s += Math.exp(lw[i] + lg[t - 1][i] + lT[t + 1][i] - logP) * rr[t - 1][i];
    grad[order[t - 1]] = s;
    lu = lw.map((w, i) => w + lg[t - 1][i]);
  }
  grad[order[n - 1]] = -lu.reduce((s, y, i) => s + Math.exp(y + lg[n - 1][i] - logP), 0);
  return [logP, grad];
}

function shiftBroken(grad) {
  const sum = grad.reduce((s, x) => s + x, 0);
  const mx = Math.max(...grad.map(Math.abs));
  return Math.abs(sum) > ORDER_SHIFT_TOL * (mx + 1);
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

// log P(order) and d log P / d m for independent normal performances N(m, sd^2),
// max-wins, order best first; a partial order marginalises the omitted runners.
function orderPass(m, sd, order, L = 2001, cache = null) {
  const n = order.length;
  if (n <= 1) return [0, new Array(m.length).fill(0)];
  if (n === 2) {
    const hi = order[0], lo = order[1];
    const [lp, dlp] = pairContrastLogpGrad(m[hi] - m[lo], Math.hypot(sd[hi], sd[lo]));
    const grad = new Array(m.length).fill(0);
    grad[hi] = dlp; grad[lo] = -dlp;
    return [lp, grad];
  }
  const pad = 8;
  const sdmax = Math.max(...order.map(j => sd[j]));
  const lo = Math.min(...order.map(j => m[j] - pad * sdmax));
  const hi = Math.max(...order.map(j => m[j] + pad * sdmax));
  const x = linspace(lo, hi, L);
  if (!ORDER_FAST) return _orderPassOnGrid(m, sd, order, x);
  const r = fastOrderPass(m, sd, order, x, cache?.grid(lo, hi, L, x));
  if (r !== null) { _ORDER_STATS.fast++; return r; }
  _ORDER_STATS.fallback++;
  return _orderPassOnGrid(m, sd, order, x);
}

// The pass in the same arithmetic as _orderPassOnGrid, on typed arrays and
// without the intermediate copies: the same operations in the same order, so
// it returns the same bits (_orderUpdateCheck holds it to that). Null where
// _orderPassOnGrid would leave the linear domain (an underflowed stage, #655,
// or a broken shift invariance, #1079), or where a NaN appears; the caller then
// runs that pass, which reruns in logs where it must.
//
// rows (optional): a Map for this grid x, from a runner's (mean, sd) to its
// density rows and their maxima, and to its CDF row. An update's central
// differences move one mean at a time, so most rows recur; rows are read and
// never written once stored.
let ORDER_FAST = true;
// Counts of typed passes, fallbacks and row-cache hits, so the parity test can
// see each branch taken. Not a public verb.
export const _ORDER_STATS = { fast: 0, fallback: 0, hits: 0 };
const SQRT_2PI = Math.sqrt(2 * Math.PI);
const numKey = v => (Object.is(v, -0) ? "-0" : String(v));
function rowMax(a) {                  // Math.max(...a), NaN included
  let v = -Infinity;
  for (let i = 0; i < a.length; i++) { const y = a[i]; if (y > v) v = y; else if (y !== y) return NaN; }
  return v;
}
function densityRows(x, mj, sj) {
  const L = x.length, gr = new Float64Array(L), dgr = new Float64Array(L);
  const c = sj * SQRT_2PI;
  for (let i = 0; i < L; i++) {
    const z = (x[i] - mj) / sj;
    const gi = Math.exp(-0.5 * z * z) / c;
    gr[i] = gi; dgr[i] = gi * z / sj;
  }
  return [gr, dgr, rowMax(gr)];
}
function fastOrderPass(m, sd, order, xa, rows = null) {
  const n = order.length, L = xa.length;
  const x = rows?.xs ?? Float64Array.from(xa);
  const dx = x[1] - x[0];
  const g = [], dg = [], gmx = [];
  for (const j of order) {
    const key = `${numKey(m[j])},${numKey(sd[j])}`;
    let r = rows?.get(key);
    if (r === undefined) { r = densityRows(x, m[j], sd[j]); rows?.set(key, r); } else _ORDER_STATS.hits++;
    g.push(r[0]); dg.push(r[1]); gmx.push(r[2]);
  }
  const jl = order[n - 1], fkey = `F${numKey(m[jl])},${numKey(sd[jl])}`;
  let Fl = rows?.get(fkey);
  if (Fl === undefined) {
    Fl = new Float64Array(L);
    for (let i = 0; i < L; i++) Fl[i] = ndtr((x[i] - m[jl]) / sd[jl]);
    rows?.set(fkey, Fl);
  }
  const dot = (a, b) => { let v = 0; for (let i = 0; i < L; i++) v += a[i] * b[i]; return v; };
  const T = new Array(n + 1), sT = new Array(n + 1).fill(0);
  T[n] = Fl;
  for (let t = n - 1; t > 1; t--) {
    const gt = g[t - 1], Tn = T[t + 1], c = new Float64Array(L);
    const y0 = gt[0] * Tn[0];
    let s = 0, mx = -Infinity, nan = false;
    for (let i = 0; i < L; i++) {
      const y = gt[i] * Tn[i]; s += y;
      const ci = s * dx - 0.5 * dx * (y + y0); c[i] = ci;
      if (ci > mx) mx = ci; else if (ci !== ci) nan = true;
    }
    if (nan) return null;
    if (!(mx > ORDER_TINY * gmx[t - 1] * dx)) return null;
    for (let i = 0; i < L; i++) c[i] = c[i] / mx;
    T[t] = c; sT[t] = sT[t + 1] + Math.log(mx);
  }
  const rawP = dot(g[0], T[2]) * dx;
  if (!(rawP > ORDER_TINY * gmx[0] * dx)) return null;
  const logP = Math.log(rawP) + sT[2];
  const grad = new Array(m.length).fill(0);
  grad[order[0]] = dot(dg[0], T[2]) * dx / rawP;
  let u = new Float64Array(L), umx = -Infinity;
  for (let i = 0; i < L; i++) { const y = g[0][i] * dx; u[i] = y; if (y > umx) umx = y; else if (y !== y) return null; }
  const w = new Float64Array(L);
  for (let t = 2; t < n; t++) {
    const uL = u[L - 1];
    let s = 0, wmx = -Infinity;
    for (let i = L - 1; i >= 0; i--) {
      s += u[i];
      const wi = s * dx - 0.5 * dx * (u[i] + uL); w[i] = wi;
      if (wi > wmx) wmx = wi; else if (wi !== wi) return null;
    }
    const denom = dot(u, T[t]);
    if (!(denom > ORDER_TINY * umx)) return null;
    const dgt = dg[t - 1], Tn = T[t + 1], gt = g[t - 1];
    let num = 0;
    for (let i = 0; i < L; i++) num += w[i] * dgt[i] * Tn[i];
    grad[order[t - 1]] = (num / denom) * Math.exp(sT[t + 1] - sT[t]);
    const un = new Float64Array(L);
    let mx = -Infinity;
    for (let i = 0; i < L; i++) { const y = w[i] * gt[i]; un[i] = y; if (y > mx) mx = y; else if (y !== y) return null; }
    if (!(mx > ORDER_TINY * wmx * gmx[t - 1])) return null;
    umx = -Infinity;
    for (let i = 0; i < L; i++) { const y = un[i] / mx; un[i] = y; if (y > umx) umx = y; }
    u = un;
  }
  const denom = dot(u, T[n]);
  if (!(denom > ORDER_TINY * umx)) return null;
  grad[order[n - 1]] = -dot(u, g[n - 1]) / denom;
  if (shiftBroken(grad)) return null;
  return [logP, grad];
}

// A row cache for one update: a Map per grid, keyed by the grid's ends.
function orderRowCache() {
  const grids = new Map();
  return {
    grid(lo, hi, L, x) {
      const k = `${numKey(lo)},${numKey(hi)},${L}`;
      let r = grids.get(k);
      if (r === undefined) { r = new Map(); r.xs = Float64Array.from(x); grids.set(k, r); }
      return r;
    },
  };
}

// The pass on a given lattice x, for three or more ranked runners: what
// nway._order_pass_batch does per row on the grid its batch shares. For
// factor_ratings.mjs; not a public verb.
export function _orderPassOnGrid(m, sd, order, x) {
  const n = order.length, L = x.length;
  const dx = x[1] - x[0];
  const cum = y => {                  // c = cumsum(y)*dx - 0.5*dx*(y + y[0])
    const c = new Array(L); let s = 0;
    for (let i = 0; i < L; i++) { s += y[i]; c[i] = s * dx - 0.5 * dx * (y[i] + y[0]); }
    return c;
  };
  const cumT = u => {
    const c = new Array(L); let s = 0;
    for (let i = L - 1; i >= 0; i--) { s += u[i]; c[i] = s * dx - 0.5 * dx * (u[i] + u[L - 1]); }
    return c;
  };
  const g = [], dg = [];
  let Flast = null;
  order.forEach((j, t) => {
    const gr = new Array(L), dgr = new Array(L);
    for (let i = 0; i < L; i++) {
      const z = (x[i] - m[j]) / sd[j];
      const gi = Math.exp(-0.5 * z * z) / (sd[j] * Math.sqrt(2 * Math.PI));
      gr[i] = gi; dgr[i] = gi * z / sd[j];
    }
    g.push(gr); dg.push(dgr);
    if (t === n - 1) Flast = x.map(xi => ndtr((xi - m[j]) / sd[j]));
  });
  const inLogs = () => orderPassLog(m, sd, order, x);
  const gmax = r => Math.max(...r);
  const T = new Array(n + 1), sT = new Array(n + 1).fill(0);
  T[n] = Flast;
  for (let t = n - 1; t > 1; t--) {
    const raw = cum(g[t - 1].map((gi, i) => gi * T[t + 1][i]));
    const mx = Math.max(...raw);
    if (mx <= ORDER_TINY * gmax(g[t - 1]) * dx) return inLogs();
    T[t] = raw.map(r => r / mx);
    sT[t] = sT[t + 1] + Math.log(mx);
  }
  const rawP = dot(g[0], T[2]) * dx;
  if (rawP <= ORDER_TINY * gmax(g[0]) * dx) return inLogs();
  const logP = Math.log(rawP) + sT[2];
  const grad = new Array(m.length).fill(0);
  grad[order[0]] = dot(dg[0], T[2]) * dx / rawP;
  let u = g[0].map(gi => gi * dx);
  for (let t = 2; t < n; t++) {
    const w = cumT(u);
    const denom = dot(u, T[t]);
    if (denom <= ORDER_TINY * gmax(u)) return inLogs();
    let num = 0;
    for (let i = 0; i < L; i++) num += w[i] * dg[t - 1][i] * T[t + 1][i];
    grad[order[t - 1]] = (num / denom) * Math.exp(sT[t + 1] - sT[t]);
    const un = w.map((wi, i) => wi * g[t - 1][i]);
    const mx = Math.max(...un);
    if (mx <= ORDER_TINY * gmax(w) * gmax(g[t - 1])) return inLogs();
    u = un.map(y => y / mx);
  }
  const denom = dot(u, T[n]);
  if (denom <= ORDER_TINY * gmax(u)) return inLogs();
  grad[order[n - 1]] = -dot(u, g[n - 1]) / denom;
  if (shiftBroken(grad)) return inLogs();
  return [logP, grad];
}

const LOGLIK_OPTS = new Set(["points", "base"]);

export function orderLoglik(m, sd, order, opts = {}) {
  checkOpts(opts, LOGLIK_OPTS, "orderLoglik");
  const { points = 2001, base = "normal" } = opts;
  requireNormal(base, "orderLoglik");
  m = asMeans(m);
  sd = asArray(sd, "sd").map(Number);
  if (sd.length !== m.length) throw new Error(`sd must have length ${m.length}; got ${sd.length}`);
  const [logp, grad] = orderPass(m, sd, asOrder(order, m.length), points);
  return { logp, grad };
}

const RANKING_OPTS = new Set(["beta2", "eps", "base"]);

// nway.update_ranking_exact: means from the exact gradient, variances from a
// central difference of it, floored relative to the prior (#660).
export function updateRankingExact(m, v, order, opts = {}) {
  checkOpts(opts, RANKING_OPTS, "updateRankingExact");
  const { beta2 = 1.0, eps = 1e-3, base = "normal" } = opts;
  requireNormal(base, "updateRankingExact");
  m = asMeans(m);
  const n = m.length;
  v = asVariance(v, n);
  order = asOrder(order, n);
  const b2 = asNoiseVariances(beta2, n, "beta2");
  return rankingExact(m, v, order, b2, eps, orderRowCache());
}

function rankingExact(m, v, order, b2, eps, cache) {
  const n = m.length;
  const sd = v.map((x, i) => Math.sqrt(x + b2[i]));
  const [, grad] = orderPass(m, sd, order, 2001, cache);
  const mNew = m.map((x, i) => x + v[i] * grad[i]);
  const d2 = new Array(n);
  for (let j = 0; j < n; j++) {
    const step = eps * sd[j];
    const mp = m.slice(); mp[j] += step;
    const mm = m.slice(); mm[j] -= step;
    const [, gp] = orderPass(mp, sd, order, 2001, cache);
    const [, gm] = orderPass(mm, sd, order, 2001, cache);
    d2[j] = Math.min((gp[j] - gm[j]) / (2 * step), 0);     // log-concave: clamp
  }
  const vNew = v.map((x, i) => x <= 0 ? 0 : Math.max(x + x * x * d2[i], 1e-4 * x));
  return { m: mNew, v: vNew };
}

function orderEvidence(m, v, order, beta2, cache = null) {
  const sd = m.map((_, i) => Math.sqrt(v[i] + beta2));
  return orderPass(m, sd, order, 2001, cache)[0];
}

// The tracker's order step: the evidence, then the update, sharing one row
// cache.
function orderStep(m, v, order, beta2) {
  const cache = orderRowCache();
  const lz = orderEvidence(m, v, order, beta2, cache);
  const vc = v.map(y => Math.max(y, 0));                  // as asVariance
  return { ...rankingExact(m, vc, order, new Array(m.length).fill(beta2), 1e-3, cache), lz };
}

// For the parity test: the tracker's order step through the typed pass with
// its row cache, and through _orderPassOnGrid alone. Every number must agree
// bit for bit. Not a public verb.
export function _orderUpdateCheck(m, v, order, beta2) {
  const fast = orderStep(m, v, order, beta2);
  ORDER_FAST = false;
  try { return { fast, ref: orderStep(m, v, order, beta2) }; } finally { ORDER_FAST = true; }
}

/* ---- the dense filter, conjugate paths (ratings/history.py, teams.py,
 * full.py) --------------------------------------------------------------
 * A full-covariance belief over every entity, for small closed fields where
 * cross-covariances matter. Ported here: margins / scores and market prices,
 * which are conjugate and exact. Orders and winners (the factor-node mixture)
 * and predict_race (a covariance race) are not ported, and are refused. */

const matMul = (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, x, t) => s + x * B[t][j], 0)));
const transpose = A => A[0].map((_, j) => A.map(row => row[j]));

// full._psd_repair: symmetrise; clip negative eigenvalues only, a PSD matrix is left alone
export function psdRepair(S) {
  for (const row of S) for (const x of row)
    if (!Number.isFinite(x)) throw new Error("non-finite entries in a belief covariance; the update that produced it overflowed (typically a near-impossible observation under a very diffuse prior)");
  const n = S.length;
  const H = S.map((row, i) => row.map((x, j) => 0.5 * x + 0.5 * S[j][i]));
  if (n === 0) return H;
  const { lam, U } = symEig(H);
  if (Math.min(...lam) >= 0) return H;
  const l = lam.map(x => Math.max(x, 0));
  return H.map((_, i) => H.map((__, j) => l.reduce((s, x, c) => s + U[i][c] * x * U[j][c], 0)));
}

// history.diffuse_full: OU drift toward the population prior
const DIFFUSE_FULL_OPTS = new Set(["dt", "timescale", "priorMean", "priorVar"]);

export function diffuseFull(m, S, opts = {}) {
  checkOpts(opts, DIFFUSE_FULL_OPTS, "diffuseFull");
  const { dt = 1, timescale = 200, priorMean = 0, priorVar = 1 } = opts;
  const lam = Math.exp(-dt / timescale);
  return {
    m: m.map(x => priorMean + lam * (x - priorMean)),
    S: S.map((row, i) => row.map((x, j) => lam * lam * x + (i === j ? (1 - lam * lam) * priorVar : 0))),
  };
}

// teams._cardinal_observation: the centred contrast observation and the log
// Jacobian of the scaling and of an optional sub-linear margin transform
function cardinalObservation({ margins = null, scores = null, lengthsScale = 1, transform = null }, k) {
  if ((margins == null) === (scores == null)) throw new Error("pass exactly one of margins= or scores=");
  if (scores != null) scores = asObservation(scores, k, "scores");
  else margins = asObservation(margins, k, "margins");
  const ls = Number(lengthsScale);
  if (!(Number.isFinite(ls) && ls > 0))
    throw new Error(`lengths_scale must be positive and finite; got ${lengthsScale}. It converts margins into performance units, and the evidence carries (n-1) * log(lengths_scale).`);
  let y, deriv = null;
  if (scores != null) y = scores.map(x => x * ls);
  else {
    let Lm = margins;
    if (transform != null) {
      if (typeof transform === "function") {
        const Lt = transform(Lm).map(Number);
        const dL = Lm.map(x => 1e-6 * (1 + Math.abs(x)));
        const Lp = transform(Lm.map((x, i) => x + dL[i])).map(Number);
        deriv = Lp.map((x, i) => (x - Lt[i]) / dL[i]);
        Lm = Lt;
      } else {
        const c = Number(transform);
        deriv = Lm.map(x => 1 / Math.sqrt(1 + (x / c) ** 2));
        Lm = Lm.map(x => c * Math.asinh(x / c));
      }
    }
    y = Lm.map(x => -x * ls);
  }
  const n = y.length;
  let logJac = (n - 1) * Math.log(ls);
  if (deriv != null) {
    let ref = 0;
    margins.forEach((x, i) => { if (x < margins[ref]) ref = i; });   // first of the smallest, as argmin
    deriv.forEach((d, i) => { if (i !== ref) logJac += Math.log(Math.max(d, 1e-300)); });
  }
  const ybar = y.reduce((a, b) => a + b, 0) / n;
  return { y: y.map(x => x - ybar), logJac };
}

// teams._noise_cov
function noiseCov(k, beta2, measVar = 0, V = null) {
  const B = asNoiseVariances(beta2, k, "beta2");
  const mv = asNoiseVariances(measVar, k, "meas_var");
  const C = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? B[i] + mv[i] : 0)));
  if (V != null) {
    const Vm = asLoadings(V, k);
    for (let i = 0; i < k; i++) for (let j = 0; j < k; j++)
      C[i][j] += Vm[i].reduce((s, x, c) => s + x * Vm[j][c], 0);
  }
  return C;
}

// teams._lift_contrast_update, for A the selection of rows idx of the full
// belief: y = P A s + w, w ~ N(0, P Cn P); the Kalman lift S A' moves every
// entity's mean and every cross-covariance
function liftContrastUpdate(m, S, idx, y, Cn, logJac = 0) {
  S = psdRepair(S);
  const n = m.length, k = idx.length;
  const P = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => (i === j ? 1 : 0) - 1 / k));
  const A = idx.map(r => Array.from({ length: n }, (_, c) => +(c === r)));
  const PA = matMul(P, A);
  const SPAt = matMul(S, transpose(PA));                         // n x k
  const PCP = matMul(matMul(P, Cn), P);
  const M = matMul(PA, SPAt).map((row, i) => row.map((x, j) => x + PCP[i][j]));
  const PAm = PA.map(row => row.reduce((s, x, c) => s + x * m[c], 0));
  const r = y.map((x, i) => x - PAm[i]);
  const { logZ, Minv } = contrastGaussian(r, M, Math.hypot(...y) + Math.hypot(...PAm));
  const K = matMul(SPAt, Minv);                                  // n x k
  const Kr = K.map(row => row.reduce((s, x, i) => s + x * r[i], 0));
  const mNew = m.map((x, i) => x + Kr[i]);
  const PAS = transpose(SPAt);                                   // k x n (S symmetric)
  const KPAS = matMul(K, PAS);
  const SNew = psdRepair(S.map((row, i) => row.map((x, j) => x - KPAS[i][j])));
  return { m: mNew, S: SNew, logZ: logZ + logJac };
}

function asCovariance(S, n) {
  const a = asArray(S, "S").map(r => asArray(r, "S").map(Number));
  if (a.length !== n || a.some(r => r.length !== n))
    throw new Error(`S must be the (${n}, ${n}) belief covariance of the ${n} means`);
  return a;
}

const MARGINS_FULL_OPTS = new Set(["margins", "scores", "V", "beta2", "lengthsScale", "measVar", "transform"]);

// history.update_margins_full: the conjugate cardinal update, full covariance
export function updateMarginsFull(m, S, opts = {}) {
  checkOpts(opts, MARGINS_FULL_OPTS, "updateMarginsFull");
  const { margins = null, scores = null, V = null, beta2 = 1, lengthsScale = 1, measVar = 0, transform = null } = opts;
  m = asMeans(m);
  const n = m.length;
  S = asCovariance(S, n);
  const { y, logJac } = cardinalObservation({ margins, scores, lengthsScale, transform }, n);
  return liftContrastUpdate(m, S, m.map((_, i) => i), y, noiseCov(n, beta2, measVar, V), logJac);
}

// teams.update_team_market_full for the selection idx: prices inverted under
// the race engine (min-wins, negated), conjugate through the full belief
function marketFull(m, S, idx, pMarket, { tau2, D, base, points = 257 }) {
  requireNormal(base, "rateHistory");
  const k = idx.length;
  const p = asObservation(pMarket, k, "p_market");
  const a = abilitiesFromRace(p, { D, base, points });
  let y = asObservation(a.map(x => -x), k, "invert(p_market)");
  const ybar = y.reduce((s, x) => s + x, 0) / k;
  y = y.map(x => x - ybar);
  const tau = asNoiseVariances(tau2, k, "tau2");
  const Cn = tau.map((t, i) => tau.map((_, j) => (i === j ? t : 0)));
  return liftContrastUpdate(m, S, idx, y, Cn);
}

const RATE_HISTORY_OPTS = new Set(["ids", "priorMean", "priorVar", "timescale", "tau2", "beta2",
                                   "lengthsScale", "measVar", "transform", "state", "returnState", "base"]);

// history.rate_history on the conjugate kinds: each race a dict with
// runners, t, and margins (lengths behind the winner) or scores (higher
// better), and optionally p_market. Orders and winners are refused.
export function rateHistory(races, opts = {}) {
  checkOpts(opts, RATE_HISTORY_OPTS, "rateHistory");
  let { ids = null, priorMean = null, priorVar = null, timescale = null, tau2 = 0.25, beta2 = 1,
        lengthsScale = 0.2, measVar = 0, transform = null, state = null, returnState = false,
        base = "normal" } = opts;
  requireNormal(base, "rateHistory");
  const saved = state ?? {};
  if (priorMean == null) priorMean = saved.priorMean ?? 0;
  if (priorVar == null) priorVar = saved.priorVar ?? 1;
  if (timescale == null) timescale = saved.timescale ?? 200;
  races = asArray(races, "races");
  let index, m, S, tLast;
  if (state != null) {
    index = new Map(Object.entries(state.index));
    m = state.m.slice(); S = state.S.map(r => r.slice()); tLast = state.t;
  } else {
    let all = ids;
    if (all == null) {
      all = [];
      for (const race of races) for (const r of race.runners) if (!all.includes(r)) all.push(r);
    } else { all = asArray(all, "ids"); requireDistinct(all, "ids"); }
    index = new Map(all.map((r, i) => [r, i]));
    m = all.map(() => priorMean);
    S = all.map((_, i) => all.map((__, j) => (i === j ? priorVar : 0)));
    tLast = null;
  }
  let total = 0;
  for (const race of races) {
    requireDistinct(race.runners);
    const k = race.runners.length;
    for (const name of ["margins", "scores", "p_market"]) {
      if (race[name] == null) continue;
      const a = asArray(race[name], name).map(Number);
      if (a.length !== k) throw new Error(`race '${name}' must have one entry per runner; got length ${a.length} for ${k} runners`);
      const bad = a.findIndex(x => !Number.isFinite(x));
      if (bad >= 0) throw new Error(`race ${name}[${bad}] = ${a[bad]} is not finite. The filter folds this into state it keeps, so every entity's rating would be NaN from here on.`);
    }
    if ((race.order != null || race.winner != null) && race.margins == null && race.scores == null)
      throw new Error("rateHistory: order and winner outcomes (the factor-node mixture) are not ported to the browser yet; give margins or scores");
    if (race.V != null) throw new Error("rateHistory: race loadings V are not ported to the browser yet");
    let t;
    if (race.t == null) t = tLast ?? 0;
    else {
      t = Number(race.t);
      if (!Number.isFinite(t)) throw new Error(`race time t = ${race.t} is not finite`);
    }
    if (tLast != null && t < tLast)
      throw new Error(`race at t = ${t} is older than the filter state (t = ${tLast}). A forward filter cannot fold in an out-of-order observation; sort the races by time, or rerun from a state saved before t.`);
    if (tLast != null && t > tLast) ({ m, S } = diffuseFull(m, S, { dt: t - tLast, timescale, priorMean, priorVar }));
    tLast = t;
    const fresh = race.runners.filter(r => !index.has(r));
    if (fresh.length) {
      const nOld = m.length;
      for (const r of fresh) index.set(r, index.size);
      const nAll = index.size;
      m = m.concat(fresh.map(() => priorMean));
      S = Array.from({ length: nAll }, (_, i) => Array.from({ length: nAll }, (_, j) =>
        (i < nOld && j < nOld) ? S[i][j] : (i === j ? priorVar : 0)));
    }
    const idx = race.runners.map(r => index.get(r));
    if (race.p_market != null) {
      const r = marketFull(m, S, idx, race.p_market, { tau2, D: new Array(k).fill(beta2), base });
      ({ m, S } = r); total += r.logZ;
    }
    if (race.margins != null || race.scores != null) {
      const { y, logJac } = cardinalObservation({ margins: race.margins ?? null, scores: race.scores ?? null, lengthsScale, transform }, k);
      const r = liftContrastUpdate(m, S, idx, y, noiseCov(k, beta2, measVar), logJac);
      ({ m, S } = r); total += r.logZ;
    }
    S = psdRepair(S);
  }
  const ratings = Object.fromEntries([...index].map(([r, i]) => [r, [m[i], Math.sqrt(Math.max(S[i][i], 0))]]));
  if (!returnState) return { ratings, logZ: total };
  return { ratings, logZ: total,
           state: { m, S, t: tLast, index: Object.fromEntries(index), priorMean, priorVar, timescale } };
}

/* ---- the tracker (ratings/tracker.py::AbilityTracker) ----------------- */

const TRACKER_OPTS = new Set(["drift", "driftExp", "initVar", "beta2", "tau2",
                              "base", "orderMethod", "rho"]);
const OBSERVE_OPTS = new Set(["scores", "order", "prices", "winner", "groups",
                              "prefix", "top", "memberOfTop", "beta2"]);
const PREDICT_OPTS = new Set(["points", "groups", "beta2"]);
const TOP_K_OPTS = new Set(["t", "performance", "points"]);
const TOP_STABILITY_OPTS = new Set(["t", "points"]);

export class AbilityTracker {
  constructor(opts = {}) {
    checkOpts(opts, TRACKER_OPTS, "AbilityTracker");
    const { drift = 0.02, driftExp = 0.5, initVar = 4.0, beta2 = 1.0, tau2 = 0.25,
            base = "normal", orderMethod = "exact", rho = 0.0 } = opts;
    if (orderMethod !== "exact")
      throw new Error(`AbilityTracker: orderMethod ${JSON.stringify(orderMethod)} is not ported to the browser yet ("exact" only)`);
    requireNormal(base, "AbilityTracker");
    if (rho !== 0) throw new Error("AbilityTracker: block correlation (rho > 0) is not ported to the browser yet");
    for (const [k, x] of [["drift", drift], ["initVar", initVar], ["beta2", beta2], ["tau2", tau2]])
      if (typeof x !== "number" || !Number.isFinite(x) || x < 0)
        throw new Error(`AbilityTracker: ${k} must be a finite number >= 0; got ${x}`);
    if (typeof driftExp !== "number" || !Number.isFinite(driftExp) || driftExp < 0)
      throw new Error(`drift_exp must be a finite number >= 0; got ${driftExp}`);
    Object.assign(this, { drift, driftExp, initVar, beta2, tau2, base, orderMethod, rho });
    this.evidence = 0;
    this.state = new Map();           // id -> { mean, var, lastTime }
  }

  _checkTime(ids, t, what) {
    if (typeof t !== "number" || !Number.isFinite(t))
      throw new Error(`${what} time t = ${t} is not finite`);
    for (const i of ids) {
      const s = this.state.get(i);
      if (s && t < s.lastTime) {
        if (what === "prediction")
          throw new Error(`prediction time t = ${t} is older than the state of entity ${JSON.stringify(i)} (t = ${s.lastTime}); the state already holds later evidence. Predict from a tracker saved before t.`);
        throw new Error(`contest at t = ${t} is older than the state of entity ${JSON.stringify(i)} (t = ${s.lastTime}). A forward filter cannot fold in an out-of-order observation; sort the contests by time, or rerun from a tracker saved before t.`);
      }
    }
  }

  // one observation's performance noise: the tracker's, or the event's own
  // (a scalar: a judge class is a property of the event, not of an entrant)
  _eventBeta2(beta2) {
    if (beta2 == null) return this.beta2;
    if (typeof beta2 !== "number")
      throw new Error(`beta2 must be one number for the event; got ${JSON.stringify(beta2)}`);
    if (!Number.isFinite(beta2) || beta2 <= 0)
      throw new Error(`beta2 must be a finite number > 0; got ${beta2}`);
    return beta2;
  }

  _gather(ids, t) {
    const m = [], v = [];
    for (const i of ids) {
      const s = this.state.get(i);
      if (!s) { m.push(0); v.push(this.initVar); continue; }
      const dt = Math.max(t - s.lastTime, 0);
      m.push(s.mean);
      v.push(s.var + (dt > 0 ? this.drift * dt ** this.driftExp : 0));
    }
    return [m, v];
  }

  _store(ids, m, v, t) {
    ids.forEach((i, k) => this.state.set(i, { mean: m[k], var: Math.max(v[k], 0), lastTime: t }));
  }

  predict(ids, t, opts = {}) {
    checkOpts(opts, PREDICT_OPTS, "predict");
    const { points = 257, groups = null, beta2 = null } = opts;
    if (groups != null) throw new Error("predict: groups (block correlation) is not ported to the browser yet");
    ids = asArray(ids, "ids");
    requireDistinct(ids, "ids");
    this._checkTime(ids, t, "prediction");
    const eb2 = this._eventBeta2(beta2);
    const [m, v] = this._gather(ids, t);
    return raceProbabilities(m.map(x => -x), { D: v.map(x => x + eb2), points });
  }

  observe(ids, t, opts = {}) {
    checkOpts(opts, OBSERVE_OPTS, "observe");
    const { scores = null, order = null, prices = null, winner = null, groups = null,
            prefix = null, top = null, memberOfTop = null, beta2 = null } = opts;
    const given = [["order", order], ["prefix", prefix], ["top", top],
                   ["memberOfTop", memberOfTop], ["winner", winner]].filter(([, x]) => x != null).map(([k]) => k);
    if (given.length > 1)
      throw new Error(`give one outcome, not ${given.join(", ")}: they are not independent evidence`);
    for (const [k, x] of [["groups", groups], ["prefix", prefix], ["top", top],
                          ["memberOfTop", memberOfTop], ["winner", winner]])
      if (x != null) throw new Error(`observe: ${k} is not ported to the browser yet; give scores or order`);
    ids = asArray(ids, "ids");
    requireDistinct(ids, "ids");
    this._checkTime(ids, t, "contest");
    const n = ids.length;
    for (const [name, seq] of [["scores", scores], ["prices", prices]]) {
      if (seq == null) continue;
      const a = asArray(seq, name).map(Number);
      if (a.length !== n)
        throw new Error(`${name} must have one entry per entrant; got length ${a.length} for ${n} ids`);
      const bad = a.findIndex(x => !Number.isFinite(x));
      if (bad >= 0)
        throw new Error(`${name}[${bad}] = ${a[bad]} is not finite (${a.filter(x => !Number.isFinite(x)).length} of ${n} are). A tracker folds evidence into state it keeps, so this would leave every entity's rating NaN and no later contest would recover it.`);
    }
    const eb2 = this._eventBeta2(beta2);
    let [m, v] = this._gather(ids, t);
    if (prices != null) {
      const r = updateMarket(m, v, prices, { tau2: this.tau2, D: new Array(n).fill(eb2), base: this.base });
      ({ m, v } = r); this.evidence += r.logZ;
    }
    if (scores != null) {
      const r = updateMarket(m, v, scores, { tau2: eb2, invert: s => asArray(s, "scores").map(x => -Number(x)) });
      ({ m, v } = r); this.evidence += r.logZ;
    } else if (order != null) {
      const o = asOrder(order, n);
      const r = orderStep(m, v, o, eb2);
      ({ m, v } = r);
      this.evidence += r.lz;
    }
    this._store(ids, m, v, t);
  }

  rating(i) {
    const s = this.state.get(i);
    return s ? [s.mean, Math.sqrt(s.var)] : null;
  }

  _when(ids, t) {
    if (t != null) return t;
    const seen = ids.filter(i => this.state.has(i)).map(i => this.state.get(i).lastTime);
    return seen.length ? Math.max(...seen) : 0;
  }

  // P(entity i is among the k best of ids) under the belief at one common
  // time t (default: the latest time any of them was seen; an entity last
  // seen earlier carries its drift up to t). Ability by default;
  // performance: true adds beta2, and at k = 1 equals predict().
  topK(ids, k, opts = {}) {
    checkOpts(opts, TOP_K_OPTS, "topK");
    const { t = null, performance = false, points = 513 } = opts;
    ids = asArray(ids, "ids");
    requireDistinct(ids, "ids");
    if (ids.length === 0) throw new Error("top_k needs at least one entity");
    if (!isInt(k) || k < 1 || k > ids.length)
      throw new Error(`k must lie in 1..${ids.length}; got ${k}`);
    const tt = this._when(ids, t);
    this._checkTime(ids, tt, "prediction");
    const [m, v] = this._gather(ids, tt);
    if (ids.length === k) return new Array(k).fill(1);
    return topKProbabilities(m.map(x => -x), k,
      { D: v.map(x => x + (performance ? this.beta2 : 0)), points });
  }

  // How settled the top is: the k largest means are shown, and stability is
  // the mean of their P(among the k best), the expected fraction of the
  // shown top k that truly belongs there.
  topStability(ids, k, opts = {}) {
    checkOpts(opts, TOP_STABILITY_OPTS, "topStability");
    const { t = null, points = 513 } = opts;
    const q = this.topK(ids, k, { t, points });
    ids = asArray(ids, "ids");
    const [m] = this._gather(ids, this._when(ids, t));
    const shown = argsortBy(m, x => -x).slice(0, k);
    const pTop = shown.map(j => q[j]);
    return { shown: shown.map(j => ids[j]), pTop,
             stability: pTop.reduce((a, b) => a + b, 0) / k, topK: q };
  }

  toJSON() {
    return { drift: this.drift, driftExp: this.driftExp, initVar: this.initVar,
             beta2: this.beta2, tau2: this.tau2, base: this.base,
             orderMethod: this.orderMethod, evidence: this.evidence,
             state: [...this.state].map(([id, s]) => [id, s.mean, s.var, s.lastTime]) };
  }

  static fromJSON(j) {
    const trk = new AbilityTracker({ drift: j.drift, driftExp: j.driftExp, initVar: j.initVar,
                                     beta2: j.beta2, tau2: j.tau2, base: j.base, orderMethod: j.orderMethod });
    trk.evidence = j.evidence;
    for (const [id, mean, vr, lastTime] of j.state) trk.state.set(id, { mean, var: vr, lastTime });
    return trk;
  }
}

function winnerOf(c) {
  if (c.scores != null) {
    let w = 0;
    c.scores.forEach((s, i) => { if (s < c.scores[w]) w = i; });   // min-wins, first of ties
    return w;
  }
  if (c.order != null) return c.order[0];
  if (c.winner != null) return c.winner;
  return null;
}

const WALK_OPTS = new Set(["warmup", "marketArm", ...TRACKER_OPTS]);

// tracker.walk_forward: predict each contest from the history strictly before
// it (winner log-loss), then fold it in.
export function walkForward(contests, opts = {}) {
  checkOpts(opts, WALK_OPTS, "walkForward");
  const { warmup = 20, marketArm = true, ...params } = opts;
  const trk = new AbilityTracker(params);
  let llModel = 0, llMarket = 0, nScored = 0;
  const records = [];
  contests.forEach((c, i) => {
    const ids = c.runners, t = Number(c.t ?? 0), w = winnerOf(c);
    if (i >= warmup && w != null) {
      const p = trk.predict(ids, t, { beta2: c.beta2 ?? null });
      llModel += Math.log(Math.max(p[w], 1e-12));
      const rec = { i, pModel: p, winner: w };
      if (c.p_market != null) {
        const s = c.p_market.reduce((a, b) => a + b, 0);
        const pm = c.p_market.map(x => x / s);
        llMarket += Math.log(Math.max(pm[w], 1e-12)); rec.pMarket = pm;
      }
      records.push(rec); nScored++;
    }
    trk.observe(ids, t, { scores: c.scores ?? null, order: c.order ?? null,
                          winner: c.winner ?? null,
                          prices: marketArm ? (c.p_market ?? null) : null,
                          beta2: c.beta2 ?? null });
  });
  return { logLossModel: llModel, logLossMarket: llMarket, nScored, records,
           tracker: trk, evidence: trk.evidence };
}

