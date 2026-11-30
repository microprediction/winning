// tuning.mjs -- the browser port of winning.ratings.tuning: hyperparameter
// selection that reports whether the tuning was real (slice D1b, #1098).
//
// Python (winning/ratings/tuning.py) is the reference, line for line.
// select returns the argmin of a validation sweep together with the three
// ways a sweep can mislead:
//   INERT      the spread of scores across the grid is below tol: the
//              choice is a tie-break and must not be called tuned;
//   EDGE       the winner sits at a grid end, so the grid wants extending;
//   SATURATED  the winner sits at an end but is indistinguishable from its
//              neighbour: the curve has converged and the edge is benign.
//
// Grid values are keys. Python's are any hashables; here a sweep is given as
// a Map or as [value, loss] pairs, so numeric grid values stay numbers.

import { checkOpts } from "./core.mjs";

function asPairs(scores, where) {
  if (scores instanceof Map) return [...scores];
  if (Array.isArray(scores) && scores.every(p => Array.isArray(p) && p.length === 2)) return scores.map(p => [p[0], p[1]]);
  throw new Error(`${where}: scores must be a Map or an array of [value, loss] pairs`);
}

const sameKey = (a, b) => (Array.isArray(a) && Array.isArray(b) ? a.length === b.length && a.every((x, i) => Object.is(x, b[i])) : Object.is(a, b));
const indexOf = (keys, k) => keys.findIndex(x => sameKey(x, k));

// Numbers in the report text as Python writes them: repr of a float (grid
// values are floats here, so 3 is written 3.0) and the spread as {:.2e}.
function pyRepr(x) {
  if (typeof x !== "number") return Array.isArray(x) ? `(${x.map(pyRepr).join(", ")}${x.length === 1 ? "," : ""})` : JSON.stringify(x);
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mant, ex] = x.toExponential().split("e");
  const e = Number(ex);
  if (e < -4 || e >= 16) return `${mant.includes(".") ? mant : mant}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
  const t = String(x);
  return t.includes(".") || t.includes("e") ? t : `${t}.0`;
}
const pyExp2 = x => {
  const [m, ex] = x.toExponential(2).split("e");
  const e = Number(ex);
  return `${m}e${e < 0 ? "-" : "+"}${String(Math.abs(e)).padStart(2, "0")}`;
};

function report(name, best, spread, inert, atEdge, saturated) {
  const r = { name, best, spread, inert, atEdge, saturated };
  r.trustworthy = !inert && (saturated || !atEdge);
  const head = `${name}=${pyRepr(best)}`;
  if (inert) r.text = `${head}  INERT (spread ${pyExp2(spread)}): the choice is a tie-break, not tuning`;
  else if (atEdge && saturated) r.text = `${head}  edge but SATURATED (spread ${pyExp2(spread)}): the curve has converged and the edge is benign`;
  else if (atEdge) r.text = `${head}  AT GRID EDGE: extend the grid`;
  else r.text = `${head}  ok (spread ${pyExp2(spread)})`;
  return Object.freeze(r);
}

function requireFinite(pairs) {
  const bad = pairs.filter(([, v]) => !Number.isFinite(Number(v))).map(([k]) => k);
  if (bad.length) throw new Error(`scores must be finite; non-finite at ${JSON.stringify(bad)}`);
}

const SELECT_OPTS = new Set(["name", "tol", "satTol", "order"]);

// The lowest-scoring grid value and how it was reached: { best, report }.
// order: the grid's natural ordering, which decides the two ends; default the
// order the scores are given in. It must list every scored value once (#810).
export function select(scores, opts = {}) {
  checkOpts(opts, SELECT_OPTS, "select");
  const { name = "param", tol = 1e-6, satTol = 1e-4, order = null } = opts;
  const pairs = asPairs(scores, "select");
  if (pairs.length === 0) throw new Error("select needs a non-empty mapping of scores");
  // a Map or pair list with a repeated value keeps the last loss, as a dict does
  const scored = [];
  for (const [k, v] of pairs) {
    const i = indexOf(scored.map(p => p[0]), k);
    if (i >= 0) scored[i][1] = v; else scored.push([k, v]);
  }
  const keys = order != null ? Array.from(order) : scored.map(p => p[0]);
  const missing = keys.filter(k => indexOf(scored.map(p => p[0]), k) < 0);
  if (missing.length) throw new Error(`order lists values absent from scores: ${JSON.stringify(missing)}`);
  if (order != null) {
    const twice = keys.some((k, i) => indexOf(keys, k) !== i);
    if (twice) throw new Error(`order lists a value twice: ${JSON.stringify(keys)}`);
    const omitted = scored.map(p => p[0]).filter(k => indexOf(keys, k) < 0);
    if (omitted.length) throw new Error(`order omits scored values: ${JSON.stringify(omitted)}`);
  }
  const values = keys.map(k => Number(scored[indexOf(scored.map(p => p[0]), k)][1]));
  requireFinite(keys.map((k, i) => [k, values[i]]));
  let bestI = 0;
  for (let i = 1; i < values.length; i++) if (values[i] < values[bestI]) bestI = i;   // first minimum, as min()
  const best = keys[bestI];
  const spread = Math.max(...values) - Math.min(...values);
  if (keys.length === 1) return { best, report: report(name, best, 0, true, true, false) };
  const atEdge = bestI === 0 || bestI === keys.length - 1;
  let saturated = false;
  if (atEdge) {
    const neighbour = bestI === 0 ? 1 : keys.length - 2;
    saturated = Math.abs(values[bestI] - values[neighbour]) < satTol;
  }
  return { best, report: report(name, best, spread, spread < tol, atEdge, saturated) };
}

const SELECT_GRID_OPTS = new Set(["tol", "satTol"]);

// A product grid: scores as [[tuple, loss], ...]. Each axis is profiled by
// the best score at each of its values and reported on its own.
export function selectGrid(scores, names, opts = {}) {
  checkOpts(opts, SELECT_GRID_OPTS, "selectGrid");
  const { tol = 1e-6, satTol = 1e-4 } = opts;
  const pairs = asPairs(scores, "selectGrid");
  if (pairs.length === 0) throw new Error("selectGrid needs a non-empty mapping of scores");
  const width = pairs[0][0].length;
  if (names.length !== width) throw new Error(`${names.length} names for ${width} axes`);
  requireFinite(pairs);
  let best = pairs[0];
  for (const p of pairs) if (p[1] < best[1]) best = p;
  const reports = {};
  names.forEach((nm, axis) => {
    const values = [...new Set(pairs.map(([c]) => c[axis]))].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    const profile = values.map(v => [v, Math.min(...pairs.filter(([c]) => Object.is(c[axis], v)).map(([, s]) => s))]);
    reports[nm] = select(profile, { name: nm, tol, satTol, order: values }).report;
  });
  return { best: best[0], reports };
}

// Throws when a parameter described as tuned does not move the metric.
export function requireLive(rep) {
  if (rep.inert)
    throw new Error(`${rep.name} is inert (spread ${pyExp2(rep.spread)}): selecting it is a tie-break, not tuning, and it cannot be reported as a tuned parameter`);
}
