// factor_ratings.mjs -- the browser port of winning.ratings.factor_ratings:
// MAP abilities mu = Z theta from ranked contests, through the engine's
// ordered-statistics likelihood (slice C, issue #1098).
//
// Python (winning/ratings/factor_ratings.py) is the reference. The design
// assembly, the likelihood and its gradient, the finite-difference Hessian
// and the Laplace standard errors follow it line for line: the same fixed
// 4001-point lattice, the same batching of events by (field size, ranked
// rows) and the same chunking, so each event's lattice is the grid Python
// gives it. Parity vectors: js/ratings/gen_test_vectors.py, checked by
// js/ratings/test_parity.mjs.
//
// One deliberate difference: the optimiser. Python minimises with scipy's
// L-BFGS-B; this file takes Newton steps on the penalised Hessian with a
// backtracking line search. The objective is the same function and the
// optimum is unique (the normal order likelihood is log-concave in mu and a
// positive ridge makes the posterior strictly so), so the parity claim is
// about the optimum, held against Python's optimum polished to a gradient
// far below L-BFGS-B's default stopping rule, and about the objective and
// gradient at any theta, which agree to rounding.
//
// Not ported, refused by name: bases other than normal, sweep_offset_ridge
// (it needs winning.ratings.tuning.select), and standard errors above 2000
// coefficients (Python switches to a sparse LU there).
//
// Max-wins throughout, as in Python: order lists rows best first, higher
// theta is better, and predictFactor negates into the min-wins race engine.

import { ndtr, logndtr, checkOpts } from "./core.mjs";
import { asOrder, requireDistinct, _orderPassOnGrid } from "./ratings.mjs";
import { raceProbabilities } from "./races.mjs";

const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);
const WORK_BUDGET = 4000000;        // factor_ratings._WORK_BUDGET
const LP_FLOOR = -700;              // factor_ratings._LP_FLOOR
const LATTICE_L = 4001;             // factor_ratings._LATTICE_L
const FD_STEP = 1e-3;               // nway._fd_eps("normal", 1e-3)
const DENSE_MAX = 2000;             // factor_ratings._diag_inverse
const NOISE_FLOOR = 1e-11;          // relative: see fit()

const isInt = x => typeof x === "number" && Number.isInteger(x);

function requireNormal(base, where) {
  if (base !== "normal")
    throw new Error(`${where}: base=${JSON.stringify(base)} is not ported; the browser fits the normal base only. Use the python package for other bases.`);
}

function asCount(x, name, min = 0) {
  if (!isInt(x) || x < min) throw new Error(`${name} must be an integer >= ${min}; got ${String(x)}`);
  return x;
}

function asFinite(x, name) {
  const a = Array.from(x ?? [], Number);
  a.forEach((v, i) => { if (!Number.isFinite(v)) throw new Error(`${name}[${i}] is not finite`); });
  return a;
}

/* ---- design assembly ---------------------------------------------------- */

// Row permutation: the ordered rows first, best first, then the unranked rows
// ascending (a partial order marginalises them exactly). factor_ratings._finish_perm.
function finishPerm(order, K) {
  const o = asOrder(order, K, "order");
  if (o.length < 1 || o.length > K) throw new Error("order must list between 1 and K distinct rows");
  const listed = new Set(o);
  const rest = [];
  for (let i = 0; i < K; i++) if (!listed.has(i)) rest.push(i);
  return [[...o, ...rest], o.length];
}

// A contest's design as stored entries [row, col, value] (zeros dropped, as a
// CSR from a dense array stores them), from dense rows or { shape, entries }.
function designEntries(Z, nFeat) {
  if (Z && !Array.isArray(Z) && Array.isArray(Z.shape)) {
    const [K, nf] = Z.shape;
    if (!isInt(K) || K < 1) throw new Error("a sparse design needs shape [K, nFeat] with K >= 1");
    if (nf !== nFeat) throw new Error(`Z has ${nf} columns, expected nFeat=${nFeat}`);
    const out = [];
    for (const e of Z.entries ?? []) {
      const [r, c, v] = e;
      if (!isInt(r) || r < 0 || r >= K) throw new Error(`design entry row ${String(r)} is outside 0..${K - 1}`);
      if (!isInt(c)) throw new Error(`design entry column ${String(c)} is not an integer`);
      if (!Number.isFinite(v)) throw new Error("design Z has a non-finite entry");
      out.push([r, c, v]);
    }
    return [K, out];
  }
  if (!Array.isArray(Z) || Z.length === 0) throw new Error("Z must be an array of K rows, or { shape, entries }");
  const rows = Array.isArray(Z[0]) ? Z : [Z];             // np.atleast_2d
  const out = [];
  rows.forEach((row, r) => {
    if (!Array.isArray(row) || row.length !== nFeat) throw new Error(`Z has ${Array.isArray(row) ? row.length : "no"} columns, expected nFeat=${nFeat}`);
    row.forEach((v, c) => {
      if (typeof v !== "number" || Number.isNaN(v) || !Number.isFinite(v)) {
        if (v !== 0) throw new Error("design Z has a non-finite entry");
      }
      if (v !== 0) out.push([r, c, v]);
    });
  });
  return [rows.length, out];
}

function designTriplets(events, nFeat) {
  return Array.from(events, ev => {
    if (!Array.isArray(ev) || ev.length !== 2) throw new Error("design events are [Z, order]");
    const [Z, order] = ev;
    const [K, ents] = designEntries(Z, nFeat);
    const [perm, n] = finishPerm(order, K);
    const at = new Array(K);
    perm.forEach((r, i) => { at[r] = i; });
    // Zc[perm].tocoo(): rows in finishing position, each row's entries by column
    const byRow = Array.from({ length: K }, () => []);
    for (const [r, c, v] of ents) byRow[at[r]].push([c, v]);
    const trip = [];
    byRow.forEach((l, i) => l.sort((a, b) => a[0] - b[0]).forEach(([c, v]) => trip.push([i, c, v])));
    return { trip, K, n };
  });
}

function factorRows(subset, x, nEntities, nCov) {
  const s = Array.from(subset ?? []);
  s.forEach((e, i) => {
    if (typeof e !== "number" || !Number.isFinite(e) || !Number.isInteger(e))
      throw new Error(`subset[${i}] = ${String(e)} is not an integer label; it would be truncated, not rejected`);
  });
  const K = s.length;
  if (K === 0) throw new Error("empty subset");
  if (Math.min(...s) < 0 || Math.max(...s) >= nEntities) throw new Error("entity index out of range for nEntities");
  requireDistinct(s, "subset");
  const xs = Array.from(x ?? []);
  let X;
  if (xs.length > 0 && !Array.isArray(xs[0])) {
    if (xs.length !== nCov) throw new Error(`x must have length nCov=${nCov}`);
    X = s.map(() => xs.map(Number));
  } else if (xs.length === K && xs.every(r => Array.isArray(r) && r.length === nCov)) {
    X = xs.map(r => r.map(Number));
  } else {
    throw new Error("x must be (nCov,) shared by the field or (K, nCov) per entrant");
  }
  if (!X.every(r => r.every(Number.isFinite))) throw new Error("covariates x have a non-finite entry");
  return [s, X];
}

function factorTriplets(events, nEntities, nCov) {
  return Array.from(events, ev => {
    if (!Array.isArray(ev) || ev.length !== 3) throw new Error("factor events are [subset, order, x]");
    const [subset, order, x] = ev;
    const [s, X] = factorRows(subset, x, nEntities, nCov);
    const K = s.length;
    const [perm, n] = finishPerm(order, K);
    const trip = [];
    perm.forEach((r, i) => X[r].forEach((v, c) => { if (v !== 0) trip.push([i, s[r] * nCov + c, v]); }));
    return { trip, K, n };
  });
}

// Every event's rows stacked, in finishing order; events grouped by
// (K, ranked rows) in first-seen order, as factor_ratings._Stacked.
function stack(triplets, nFeat) {
  const rows = [];                  // per stacked row: [[col, value], ...]
  const starts = [], sizes = [], nOrdered = [];
  for (const { trip, K, n } of triplets) {
    const r0 = rows.length;
    for (let i = 0; i < K; i++) rows.push([]);
    for (const [r, c, v] of trip) {
      if (c < 0 || c >= nFeat) throw new Error("feature index out of range for nFeat");
      rows[r0 + r].push([c, v]);
    }
    starts.push(r0); sizes.push(K); nOrdered.push(n);
  }
  if (starts.length === 0) throw new Error("no events");
  // duplicates summed and columns sorted, as a CSR built from COO
  const Z = rows.map(l => {
    const m = new Map();
    for (const [c, v] of l) m.set(c, (m.get(c) ?? 0) + v);
    return [...m].sort((a, b) => a[0] - b[0]);
  });
  const groups = new Map();
  starts.forEach((_, e) => {
    const key = `${sizes[e]},${nOrdered[e]}`;
    if (!groups.has(key)) groups.set(key, { K: sizes[e], n: nOrdered[e], idx: [] });
    groups.get(key).idx.push(e);
  });
  return { nFeat, nRows: rows.length, nEvents: starts.length, starts, sizes, nOrdered, Z, groups: [...groups.values()] };
}

const matvec = (st, theta) => st.Z.map(l => { let s = 0; for (const [c, v] of l) s += v * theta[c]; return s; });

/* ---- likelihood, batched by field size ---------------------------------- */

function linspace(lo, hi, L) {        // as numpy: start + i*step, last = stop
  const step = (hi - lo) / (L - 1);
  const x = new Array(L);
  for (let i = 0; i < L; i++) x[i] = lo + i * step;
  x[L - 1] = hi;
  return x;
}

const pairLogpGrad = (c, s) => {      // nway._pair_contrast_logp_grad
  const z = c / s;
  const lp = logndtr(z);
  return [lp, Math.exp(-0.5 * z * z - LOG_SQRT_2PI - lp) / s];
};

// log P(row 0 is the maximum) and its gradient, for a batch of mean vectors
// on one shared lattice: factor_ratings._winner_batch.
function winnerBatch(Ms) {
  const K = Ms[0].length;
  let mn = Infinity, mx = -Infinity;
  for (const M of Ms) for (const v of M) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const x = linspace(mn - 8, mx + 8, LATTICE_L);
  const dx = x[1] - x[0], L = LATTICE_L;
  const clip = a => Math.exp(Math.min(Math.max(a, -745), 0));
  return Ms.map(M => {
    const g = [], logF = [];
    let dg0 = null;
    for (let j = 0; j < K; j++) {
      const gj = new Float64Array(L), Fj = new Float64Array(L), m = M[j];
      const dgj = j === 0 ? new Float64Array(L) : null;
      for (let i = 0; i < L; i++) {
        const z = (x[i] - m) / 1;
        gj[i] = Math.exp(-0.5 * z * z) / (1 * SQ2PI);
        if (dgj) dgj[i] = gj[i] * z / 1;
        Fj[i] = Math.log(Math.max(ndtr(z), 1e-300));
      }
      g.push(gj); logF.push(Fj);
      if (dgj) dg0 = dgj;
    }
    const A = new Float64Array(L);
    for (let j = 1; j < K; j++) { const F = logF[j]; for (let i = 0; i < L; i++) A[i] += F[i]; }
    let s = 0, s0 = 0;
    for (let i = 0; i < L; i++) { const R = clip(A[i]); s += g[0][i] * R; s0 += dg0[i] * R; }
    const p = Math.max(s * dx, 1e-300);
    const grad = new Array(K);
    grad[0] = s0 * dx / p;
    for (let j = 1; j < K; j++) {
      let t = 0;
      const gj = g[j], F = logF[j];
      for (let i = 0; i < L; i++) t += g[0][i] * gj[i] * clip(A[i] - F[i]);
      grad[j] = -t * dx / p;
    }
    return [Math.log(p), grad];
  });
}

// _order_pass_batch on rows 0..n-1 ranked, unit noise, one lattice over the batch.
function orderBatch(Ms, n) {
  const K = Ms[0].length;
  if (n === 2) {
    return Ms.map(M => {
      const [lp, d] = pairLogpGrad(M[0] - M[1], Math.hypot(1, 1));
      const grad = new Array(K).fill(0);
      grad[0] = d; grad[1] = -d;
      return [lp, grad];
    });
  }
  let lo = Infinity, hi = -Infinity;
  for (const M of Ms) for (let j = 0; j < n; j++) { lo = Math.min(lo, M[j] - 8); hi = Math.max(hi, M[j] + 8); }
  const x = linspace(lo, hi, LATTICE_L);
  const xs = Float64Array.from(x);
  const sd = new Array(K).fill(1);
  const order = Array.from({ length: n }, (_, i) => i);
  return Ms.map(M => fastOrderRow(M, n, xs) ?? _orderPassOnGrid(M, sd, order, x));
}

// ratings.mjs's _orderPassOnGrid for unit noise and rows 0..n-1 ranked, in the
// same arithmetic on typed arrays: a batch fit runs it K times per event per
// Hessian. Null where that pass would leave the linear domain (an underflowed
// stage, #655, or a broken shift invariance, #1079); the caller then runs the
// shared pass, which reruns in logs.
const ORDER_TINY = 1e-250, ORDER_SHIFT_TOL = 1e-6, SQ2PI = Math.sqrt(2 * Math.PI);
function fastOrderRow(M, n, x) {
  const L = x.length, dx = x[1] - x[0], K = M.length;
  const g = [], dg = [];
  for (let t = 0; t < n; t++) {
    const gr = new Float64Array(L), dgr = new Float64Array(L), m = M[t];
    for (let i = 0; i < L; i++) {
      const z = (x[i] - m) / 1;
      const gi = Math.exp(-0.5 * z * z) / (1 * SQ2PI);
      gr[i] = gi; dgr[i] = gi * z / 1;
    }
    g.push(gr); dg.push(dgr);
  }
  const max = a => { let v = -Infinity; for (let i = 0; i < a.length; i++) if (a[i] > v) v = a[i]; return v; };
  const dot = (a, b) => { let v = 0; for (let i = 0; i < a.length; i++) v += a[i] * b[i]; return v; };
  const T = new Array(n + 1), sT = new Float64Array(n + 1);
  const Fl = new Float64Array(L), ml = M[n - 1];
  for (let i = 0; i < L; i++) Fl[i] = ndtr((x[i] - ml) / 1);
  T[n] = Fl;
  for (let t = n - 1; t > 1; t--) {
    const gt = g[t - 1], Tn = T[t + 1], c = new Float64Array(L);
    const y0 = gt[0] * Tn[0];
    let s = 0, mx = -Infinity;
    for (let i = 0; i < L; i++) { const y = gt[i] * Tn[i]; s += y; const v = s * dx - 0.5 * dx * (y + y0); c[i] = v; if (v > mx) mx = v; }
    if (mx <= ORDER_TINY * max(gt) * dx) return null;
    for (let i = 0; i < L; i++) c[i] = c[i] / mx;
    T[t] = c; sT[t] = sT[t + 1] + Math.log(mx);
  }
  const rawP = dot(g[0], T[2]) * dx;
  if (rawP <= ORDER_TINY * max(g[0]) * dx) return null;
  const logP = Math.log(rawP) + sT[2];
  const grad = new Array(K).fill(0);
  grad[0] = dot(dg[0], T[2]) * dx / rawP;
  let u = new Float64Array(L);
  for (let i = 0; i < L; i++) u[i] = g[0][i] * dx;
  const w = new Float64Array(L);
  for (let t = 2; t < n; t++) {
    let s = 0;
    const last = u[L - 1];
    for (let i = L - 1; i >= 0; i--) { s += u[i]; w[i] = s * dx - 0.5 * dx * (u[i] + last); }
    const denom = dot(u, T[t]);
    if (denom <= ORDER_TINY * max(u)) return null;
    const gt = g[t - 1], dgt = dg[t - 1], Tn = T[t + 1];
    let num = 0;
    for (let i = 0; i < L; i++) num += w[i] * dgt[i] * Tn[i];
    grad[t - 1] = (num / denom) * Math.exp(sT[t + 1] - sT[t]);
    const un = new Float64Array(L);
    let mx = -Infinity;
    for (let i = 0; i < L; i++) { const v = w[i] * gt[i]; un[i] = v; if (v > mx) mx = v; }
    if (mx <= ORDER_TINY * max(w) * max(gt)) return null;
    for (let i = 0; i < L; i++) un[i] = un[i] / mx;
    u = un;
  }
  const denom = dot(u, T[n]);
  if (denom <= ORDER_TINY * max(u)) return null;
  grad[n - 1] = -dot(u, g[n - 1]) / denom;
  let sum = 0, big = 0;
  for (const v of grad) { sum += v; big = Math.max(big, Math.abs(v)); }
  if (Math.abs(sum) > ORDER_SHIFT_TOL * (big + 1)) return null;
  return [logP, grad];
}

// factor_ratings._lattice_terms: each contest's own origin removed first.
function latticeTerms(Ms, n) {
  const Mc = Ms.map(M => M.map(v => v - M[0]));
  const out = n >= 2 ? orderBatch(Mc, n) : winnerBatch(Mc);
  for (const [, g] of out) { let s = 0; for (let j = 1; j < g.length; j++) s += g[j]; g[0] = -s; }
  return out;
}

function eventMeans(st, mu, e) {
  const r0 = st.starts[e];
  return mu.slice(r0, r0 + st.sizes[e]);
}

// Per-event log-likelihood and d loglik / d mu per stacked row.
function loglikTerms(theta, st) {
  const mu = matvec(st, theta);
  const lp = new Array(st.nEvents);
  const dmu = new Array(st.nRows).fill(0);
  for (const { K, n, idx } of st.groups) {
    if (K === 2) {
      for (const e of idx) {
        const [m0, m1] = eventMeans(st, mu, e);
        const t = (m0 - m1) / Math.SQRT2;
        const lpv = logndtr(t);
        const h = Math.exp(-0.5 * t * t - LOG_SQRT_2PI - lpv) / Math.SQRT2;
        lp[e] = lpv; dmu[st.starts[e]] = h; dmu[st.starts[e] + 1] = -h;
      }
      continue;
    }
    const chunk = Math.max(1, Math.floor(WORK_BUDGET / (K * LATTICE_L)));
    for (let c0 = 0; c0 < idx.length; c0 += chunk) {
      const es = idx.slice(c0, c0 + chunk);
      const res = latticeTerms(es.map(e => eventMeans(st, mu, e)), n);
      es.forEach((e, i) => {
        let [lpv, gr] = res[i];
        // a lattice sum above one is clamped to log p = 0 with a zero score (#267)
        if (lpv > 0) { lpv = 0; gr = gr.map(() => 0); }
        lp[e] = Number.isFinite(lpv) ? lpv : LP_FLOOR;
        gr.forEach((g, j) => { dmu[st.starts[e] + j] = g; });
      });
    }
  }
  return [lp, dmu];
}

// Per-event (K, K) Hessians in mu-space: analytic for K = 2, else central
// differences of the lattice gradient, both copies of a chunk in ONE pass.
function hessianBlocks(theta, st) {
  const mu = matvec(st, theta);
  const blocks = new Array(st.nEvents);
  for (const { K, n, idx } of st.groups) {
    if (K === 2) {
      for (const e of idx) {
        const [m0, m1] = eventMeans(st, mu, e);
        const t = (m0 - m1) / Math.SQRT2;
        const lpv = logndtr(t);
        const h = Math.exp(-0.5 * t * t - LOG_SQRT_2PI - lpv);
        const c = -h * (h + t) / 2;
        blocks[e] = [[c * 1, c * -1], [c * -1, c * 1]];
      }
      continue;
    }
    const chunk = Math.max(1, Math.floor(WORK_BUDGET / (2 * K * LATTICE_L)));
    for (let c0 = 0; c0 < idx.length; c0 += chunk) {
      const es = idx.slice(c0, c0 + chunk);
      const Mc = es.map(e => { const M = eventMeans(st, mu, e); return M.map(v => v - M[0]); });
      const Ec = es.length;
      const H = es.map(() => Array.from({ length: K }, () => new Array(K).fill(0)));
      for (let j = 0; j < K; j++) {
        const plus = Mc.map(M => M.map((v, q) => (q === j ? v + FD_STEP : v + 0)));
        const minus = Mc.map(M => M.map((v, q) => (q === j ? v - FD_STEP : v - 0)));
        const g = latticeTerms([...plus, ...minus], n).map(([, gr]) => gr);
        for (let i = 0; i < Ec; i++) for (let r = 0; r < K; r++) H[i][r][j] = (g[i][r] - g[Ec + i][r]) / (2 * FD_STEP);
      }
      es.forEach((e, i) => {
        blocks[e] = H[i].map((row, r) => row.map((v, q) => 0.5 * (v + H[i][q][r])));
      });
    }
  }
  return blocks;
}

// diag(lam) - Z' blockdiag(w_e H_e) Z, dense.
function penalisedHessian(theta, st, lam, w) {
  const blocks = hessianBlocks(theta, st);
  const p = st.nFeat;
  const A = Array.from({ length: p }, (_, i) => { const r = new Array(p).fill(0); r[i] = lam[i]; return r; });
  for (let e = 0; e < st.nEvents; e++) {
    const r0 = st.starts[e], K = st.sizes[e], H = blocks[e];
    for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) {
      const h = -w[e] * H[a][b];
      if (h === 0) continue;
      for (const [ca, va] of st.Z[r0 + a]) for (const [cb, vb] of st.Z[r0 + b]) A[ca][cb] += va * h * vb;
    }
  }
  return A;
}

function cholesky(A) {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let j = 0; j < n; j++) {
    let d = A[j][j];
    for (let k = 0; k < j; k++) d -= L[j][k] * L[j][k];
    if (!(d > 0) || !Number.isFinite(d)) return null;
    const ljj = Math.sqrt(d);
    L[j][j] = ljj;
    for (let i = j + 1; i < n; i++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = s / ljj;
    }
  }
  return L;
}

function cholSolve(L, b) {
  const n = L.length, y = new Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * y[k]; y[i] = s / L[i][i]; }
  return y;
}

// Diagonal of the inverse: inf on a singular matrix (a zero ridge on an
// unidentified direction), as Python reports it.
function diagInverse(A, seFor = null) {
  const n = A.length;
  const cols = seFor ?? Array.from({ length: n }, (_, i) => i);
  if (n > DENSE_MAX) throw new Error(`standard errors for ${n} coefficients are not ported (above ${DENSE_MAX} python uses a sparse LU); use the python package`);
  const L = cholesky(A);
  if (L === null) return cols.map(() => Infinity);
  return cols.map(c => {
    const ec = new Array(n).fill(0); ec[c] = 1;
    return cholSolve(L, ec)[c];
  });
}

function asRidge(ridge, nFeat) {
  const lam = typeof ridge === "number" ? new Array(nFeat).fill(ridge) : Array.from(ridge ?? [], Number);
  if (lam.length !== nFeat) throw new Error(`ridge must be a scalar or one value per feature (${nFeat})`);
  if (!lam.every(Number.isFinite)) throw new Error("ridge penalties must be finite");
  if (lam.some(v => v < 0)) throw new Error("ridge penalties must be non-negative");
  return lam;
}

function asEventWeights(weights, nEvents) {
  if (weights == null) return new Array(nEvents).fill(1);
  const w = Array.from(weights, Number);
  if (w.length !== nEvents) throw new Error(`weights must have one entry per event: got ${w.length} for ${nEvents} events`);
  if (!w.every(Number.isFinite)) throw new Error("weights must be finite");
  if (w.some(v => v < 0)) throw new Error("weights must be non-negative");
  return w;
}

function objective(theta, st, lam, w) {
  const [lp, dmu] = loglikTerms(theta, st);
  let pen = 0, ll = 0;
  for (let i = 0; i < theta.length; i++) pen += theta[i] * (lam[i] * theta[i]);
  for (let e = 0; e < lp.length; e++) ll += w[e] * lp[e];
  const grad = theta.map((t, i) => lam[i] * t);
  for (let e = 0; e < st.nEvents; e++) {
    const r0 = st.starts[e];
    for (let r = r0; r < r0 + st.sizes[e]; r++) {
      const d = dmu[r] * w[e];
      for (const [c, v] of st.Z[r]) grad[c] -= v * d;
    }
  }
  return { value: 0.5 * pen - ll, grad, loglik: ll, lp };
}

const maxAbs = a => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

// Newton on the penalised Hessian with a backtracking line search; gradient
// steps where the Hessian is not positive definite (a zero ridge).
function fit(st, lam, w, nIter, theta0, gtol) {
  let theta = theta0 == null ? new Array(st.nFeat).fill(0) : asFinite(theta0, "theta0");
  if (theta.length !== st.nFeat) throw new Error(`theta0 must have length ${st.nFeat}`);
  let cur = objective(theta, st, lam, w);
  let it = 0, converged = maxAbs(cur.grad) <= gtol, message = converged ? "gradient below tolerance" : "iteration limit";
  while (!converged && it < nIter) {
    it++;
    const L = st.nFeat <= DENSE_MAX ? cholesky(penalisedHessian(theta, st, lam, w)) : null;
    const d = L === null ? cur.grad.map(g => -g) : cholSolve(L, cur.grad.map(g => -g));
    const slope = d.reduce((s, v, i) => s + v * cur.grad[i], 0);
    // The lattice objective is smooth to about 1e-11 relative (the grid's ends
    // follow the extreme means), so near the optimum its value and the root of
    // its gradient can disagree at that level. Steps within that floor count as
    // descent, so Newton ends at the gradient's root, where Python's does.
    const floor = NOISE_FLOOR * (1 + Math.abs(cur.value));
    let t = 1, next = null;
    for (let h = 0; h < 40; h++) {
      const cand = theta.map((v, i) => v + t * d[i]);
      const o = objective(cand, st, lam, w);
      if (o.value <= cur.value + 1e-4 * t * slope + floor) { next = { cand, o }; break; }
      t /= 2;
    }
    const still = next === null || next.cand.every((v, i) => v === theta[i]);
    if (still || maxAbs(next.o.grad) >= maxAbs(cur.grad) && maxAbs(cur.grad) <= 1e-6) {
      if (next !== null && maxAbs(next.o.grad) < maxAbs(cur.grad)) { theta = next.cand; cur = next.o; }
      converged = maxAbs(cur.grad) <= 1e-6;
      message = "no further progress at the lattice's noise floor";
      break;
    }
    theta = next.cand; cur = next.o;
    if (maxAbs(cur.grad) <= gtol) { converged = true; message = "gradient below tolerance"; }
  }
  return { theta, info: { objective: cur.value, nIter: it, converged, message, loglik: cur.loglik, ridge: lam, maxGrad: maxAbs(cur.grad) } };
}

/* ---- public: design form ------------------------------------------------ */

const FIT_DESIGN_OPTS = new Set(["ridge", "weights", "base", "nIter", "theta0", "se", "gtol"]);

// MAP theta of mu = Z theta. events: [[Z, order], ...]; Z is K dense rows of
// nFeat, or { shape: [K, nFeat], entries: [[row, col, value], ...] }; order
// lists rows best first (full, partial, or one row for winner-only).
// Returns { theta, info } and, with se: true, the Laplace standard errors.
export function fitDesignRatings(events, nFeat, opts = {}) {
  checkOpts(opts, FIT_DESIGN_OPTS, "fitDesignRatings");
  const { ridge = 1, weights = null, base = "normal", nIter = 300, theta0 = null, se = false, gtol = 1e-9 } = opts;
  requireNormal(base, "fitDesignRatings");
  asCount(nFeat, "nFeat", 1);
  const st = stack(designTriplets(events, nFeat), nFeat);
  const lam = asRidge(ridge, nFeat);
  const w = asEventWeights(weights, st.nEvents);
  const { theta, info } = fit(st, lam, w, asCount(nIter, "nIter"), theta0, gtol);
  const out = { theta, info };
  if (se) out.se = diagInverse(penalisedHessian(theta, st, lam, w)).map(Math.sqrt);
  return out;
}

const DESIGN_SE_OPTS = new Set(["ridge", "weights", "base", "seFor"]);

export function designSe(theta, events, nFeat, opts = {}) {
  checkOpts(opts, DESIGN_SE_OPTS, "designSe");
  const { ridge = 1, weights = null, base = "normal", seFor = null } = opts;
  requireNormal(base, "designSe");
  const th = asFinite(theta, "theta");
  const st = stack(designTriplets(events, nFeat), nFeat);
  const lam = asRidge(ridge, nFeat);
  const w = asEventWeights(weights, st.nEvents);
  return diagInverse(penalisedHessian(th, st, lam, w), seFor == null ? null : Array.from(seFor, c => asCount(c, "seFor"))).map(Math.sqrt);
}

const LOGLIK_OPTS = new Set(["base"]);

// Per-event log-likelihood at theta: the validation objective.
export function designLoglik(theta, events, opts = {}) {
  checkOpts(opts, LOGLIK_OPTS, "designLoglik");
  const { base = "normal" } = opts;
  requireNormal(base, "designLoglik");
  const th = asFinite(theta, "theta");
  const st = stack(designTriplets(events, th.length), th.length);
  return loglikTerms(th, st)[0];
}

const OBJECTIVE_OPTS = new Set(["ridge", "weights", "base"]);

// The penalised negative log-posterior the fit minimises, and its gradient,
// at theta. Python has no public twin (factor_ratings._fit's nlp); exported so
// a caller can check an optimum, and held to the private one by the vectors.
export function designObjective(theta, events, nFeat, opts = {}) {
  checkOpts(opts, OBJECTIVE_OPTS, "designObjective");
  const { ridge = 1, weights = null, base = "normal" } = opts;
  requireNormal(base, "designObjective");
  const th = asFinite(theta, "theta");
  const st = stack(designTriplets(events, nFeat), nFeat);
  const o = objective(th, st, asRidge(ridge, nFeat), asEventWeights(weights, st.nEvents));
  return { value: o.value, grad: o.grad };
}

/* ---- public: factor form ------------------------------------------------ */

function factorRidge(ridge, nEntities, nCov) {
  if (typeof ridge === "number") return ridge;
  const lam = Array.from(ridge ?? [], Number);
  if (lam.length === nCov) return Array.from({ length: nEntities * nCov }, (_, i) => lam[i % nCov]);
  return lam;
}

const reshape = (a, nCov) => Array.from({ length: a.length / nCov }, (_, i) => a.slice(i * nCov, (i + 1) * nCov));

const FIT_FACTOR_OPTS = new Set(["ridge", "weights", "base", "nIter", "B0", "se", "gtol"]);

// Entity i's ability in a contest with covariate x is B[i] . x. events:
// [[subset, order, x], ...]; order lists positions into subset, best first;
// x is (nCov,) for the field or (K, nCov) per entrant. Returns { B, info }
// and, with se: true, standard errors shaped like B.
export function fitFactorRatings(events, nEntities, nCov, opts = {}) {
  checkOpts(opts, FIT_FACTOR_OPTS, "fitFactorRatings");
  const { ridge = 1, weights = null, base = "normal", nIter = 300, B0 = null, se = false, gtol = 1e-9 } = opts;
  requireNormal(base, "fitFactorRatings");
  asCount(nEntities, "nEntities", 1); asCount(nCov, "nCov", 1);
  const p = nEntities * nCov;
  const st = stack(factorTriplets(events, nEntities, nCov), p);
  const lam = asRidge(factorRidge(ridge, nEntities, nCov), p);
  const w = asEventWeights(weights, st.nEvents);
  const theta0 = B0 == null ? null : Array.from(B0).flatMap(r => Array.from(r));
  const { theta, info } = fit(st, lam, w, asCount(nIter, "nIter"), theta0, gtol);
  const out = { B: reshape(theta, nCov), info };
  if (se) out.se = reshape(diagInverse(penalisedHessian(theta, st, lam, w)).map(Math.sqrt), nCov);
  return out;
}

const FACTOR_SE_OPTS = new Set(["ridge", "weights", "base"]);

export function factorSe(B, events, opts = {}) {
  checkOpts(opts, FACTOR_SE_OPTS, "factorSe");
  const { ridge = 1, weights = null, base = "normal" } = opts;
  requireNormal(base, "factorSe");
  const rows = Array.from(B, r => asFinite(r, "B"));
  const nEntities = rows.length, nCov = rows[0].length;
  const st = stack(factorTriplets(events, nEntities, nCov), nEntities * nCov);
  const lam = asRidge(factorRidge(ridge, nEntities, nCov), nEntities * nCov);
  const w = asEventWeights(weights, st.nEvents);
  return reshape(diagInverse(penalisedHessian(rows.flat(), st, lam, w)).map(Math.sqrt), nCov);
}

export function factorLoglik(B, events, opts = {}) {
  checkOpts(opts, LOGLIK_OPTS, "factorLoglik");
  const { base = "normal" } = opts;
  requireNormal(base, "factorLoglik");
  const rows = Array.from(B, r => asFinite(r, "B"));
  const nEntities = rows.length, nCov = rows[0].length;
  const st = stack(factorTriplets(events, nEntities, nCov), nEntities * nCov);
  return loglikTerms(rows.flat(), st)[0];
}

// mu (K,) = B[subset] . x for one contest.
export function factorAbilities(B, subset, x) {
  const rows = Array.from(B, r => asFinite(r, "B"));
  const [s, X] = factorRows(subset, x, rows.length, rows[0].length);
  return s.map((e, k) => X[k].reduce((acc, v, c) => acc + rows[e][c] * v, 0));
}

const PREDICT_FACTOR_OPTS = new Set(["base", "points"]);

// Win probabilities of one contest under B: the race engine at the fitted
// abilities with unit base noise, the model the likelihood conditioned on.
export function predictFactor(B, subset, x, opts = {}) {
  checkOpts(opts, PREDICT_FACTOR_OPTS, "predictFactor");
  const { base = "normal", points = 257 } = opts;
  requireNormal(base, "predictFactor");
  const mu = factorAbilities(B, subset, x);
  return raceProbabilities(mu.map(v => -v), { D: mu.map(() => 1), base, points });
}

// Does each entity's covariate vary across its own contests (assigned), or is
// it a property of the entity (chosen)? ratio near one: assigned.
export function covariateContrastReport(events, nEntities, nCov) {
  asCount(nEntities, "nEntities", 1); asCount(nCov, "nCov", 1);
  const counts = new Array(nEntities).fill(0);
  const sums = Array.from({ length: nEntities }, () => new Array(nCov).fill(0));
  const tot = new Array(nCov).fill(0), tot2 = new Array(nCov).fill(0);
  let N = 0;
  for (const ev of events) {
    const [subset, , x] = ev;
    const [s, X] = factorRows(subset, x, nEntities, nCov);
    s.forEach((e, k) => {
      counts[e] += 1;
      X[k].forEach((v, c) => { sums[e][c] += v; tot[c] += v; tot2[c] += v * v; });
    });
    N += s.length;
  }
  if (N === 0) throw new Error("no events");
  const seen = counts.map(c => c > 0);
  const share = sums.map((r, e) => (seen[e] ? r.map(v => v / counts[e]) : r.map(() => NaN)));
  const popMean = tot.map(v => v / N);
  const popVar = tot2.map((v, c) => Math.max(v / N - popMean[c] ** 2, 0));
  const seenRows = share.filter((_, e) => seen[e]);
  const sdObs = new Array(nCov).fill(0).map((_, c) => {
    if (seenRows.length <= 1) return 0;
    const m = seenRows.reduce((a, r) => a + r[c], 0) / seenRows.length;
    return Math.sqrt(seenRows.reduce((a, r) => a + (r[c] - m) ** 2, 0) / seenRows.length);
  });
  const inv = counts.filter(c => c > 0).map(c => 1 / c);
  const meanInv = inv.reduce((a, b) => a + b, 0) / inv.length;
  const sdNull = popVar.map(v => Math.sqrt(v * meanInv));
  return {
    share, counts, popMean, sdObserved: sdObs, sdNull,
    ratio: sdNull.map((v, c) => (v > 0 ? sdObs[c] / v : NaN)),
    nEntitiesSeen: seen.filter(Boolean).length
  };
}

export function sweepOffsetRidge() {
  throw new Error("sweepOffsetRidge is not ported: it needs winning.ratings.tuning.select. Fit fitFactorRatings per grid value and score factorLoglik on the validation slice, or use the python package.");
}
