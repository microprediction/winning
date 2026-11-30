// Parity of the browser ratings port against the Python reference.
//   node js/ratings/test_parity.mjs
// Vectors: test_vectors.json from gen_test_vectors.py (seeded). Every family
// is first shown to MOVE the answer, so a constant or identity update cannot
// pass by matching an unmoved prior.
import { readFileSync } from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const R = await import(here + "../../docs/js/winning/ratings.mjs");
const FR = await import(here + "../../docs/js/winning/factor_ratings.mjs");
const TU = await import(here + "../../docs/js/winning/tuning.mjs");
const V = JSON.parse(readFileSync(here + "test_vectors.json", "utf8"));

let fails = 0, checks = 0;
const worst = {};
const close = (fam, a, b, tol, label) => {
  checks++;
  const A = Array.isArray(a) ? a : [a], B = Array.isArray(b) ? b : [b];
  let err = A.length === B.length ? 0 : Infinity;
  for (let i = 0; i < A.length && err < Infinity; i++) {
    if (A[i] === B[i]) continue;                        // equal infinities
    err = Math.max(err, Math.abs(A[i] - B[i]) / (1 + Math.abs(B[i])));
  }
  worst[fam] = Math.max(worst[fam] ?? 0, err);
  if (!(err <= tol)) { fails++; console.log(`FAIL  ${fam} ${label}: rel err ${err.toExponential(2)} > ${tol}`); }
};
const moved = (fam, before, after, label) => {
  checks++;
  const d = Math.max(...before.map((x, i) => Math.abs(x - after[i])));
  if (!(d > 1e-6)) { fails++; console.log(`FAIL  ${fam} ${label}: the reference did not move (${d})`); }
};
const same = (fam, a, b, label) => {
  checks++;
  if (JSON.stringify(a) !== JSON.stringify(b)) { fails++; console.log(`FAIL  ${fam} ${label}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`); }
};

for (const [i, c] of V.orders.entries()) {
  same("orders", R.orderFromPerformance(c.perf), c.order_from_performance, `perf ${i}`);
  same("orders", R.orderFromTimes(c.perf), c.order_from_times, `times ${i}`);
  same("orders", R.orderFromPositions(c.perf), c.order_from_positions, `positions ${i}`);
  same("orders", R.positionsFromOrder(c.order_from_performance), c.positions_from_order, `inverse ${i}`);
}

for (const [i, c] of V.order_loglik.entries()) {
  const { logp, grad } = R.orderLoglik(c.m, c.sd, c.order, c.points ? { points: c.points } : {});
  const label = c.name ?? `case ${i} k=${c.m.length} |order|=${c.order.length}`;
  close("order_loglik", logp, c.logp, 1e-9, label);
  close("order_loglik", grad, c.grad, 1e-8, label + " grad");
}

for (const [i, c] of V.update_ranking_exact.entries()) {
  moved("update_ranking_exact", c.m, c.m_post, `case ${i}`);
  const r = R.updateRankingExact(c.m, c.v, c.order, { beta2: c.beta2 });
  close("update_ranking_exact", r.m, c.m_post, 1e-9, `case ${i} m`);
  close("update_ranking_exact", r.v, c.v_post, 1e-6, `case ${i} v`);
}

for (const [i, c] of V.update_market.entries()) {
  moved("update_market", c.m, c.m_post, `${c.kind} ${i}`);
  const r = c.kind === "scores"
    ? R.updateMarket(c.m, c.v, c.obs, { tau2: c.tau2, invert: s => s.map(x => -x) })
    : R.updateMarket(c.m, c.v, c.obs, { tau2: c.tau2, D: c.m.map(() => 1), base: "normal" });
  // prices go through the inverse race map, which stops at its tolerance
  const tol = c.kind === "scores" ? 1e-12 : 5e-6;
  close("update_market", r.m, c.m_post, tol, `${c.kind} ${i} m`);
  close("update_market", r.v, c.v_post, tol, `${c.kind} ${i} v`);
  close("update_market", r.logZ, c.logZ, tol, `${c.kind} ${i} logZ`);
}

const camel = p => Object.fromEntries(Object.entries(p).map(([k, x]) =>
  [k.replace(/_([a-z])/g, (_, ch) => ch.toUpperCase()), x]));

for (const h of V.tracker) {
  const trk = new R.AbilityTracker(camel(h.params));
  h.contests.forEach((c, j) => {
    const s = h.steps[j];
    const p = trk.predict(c.runners, c.t, { beta2: c.beta2 ?? null });
    // the forward race map at 257 points: the engine's own parity tolerance
    close("tracker.predict", p, s.predict, 1e-9, `${h.name} #${j}`);
    trk.observe(c.runners, c.t, { scores: c.scores ?? null, order: c.order ?? null,
                                  beta2: c.beta2 ?? null });
    const got = c.runners.map(i => trk.rating(i)).flat();
    const want = c.runners.map(i => s.after[i]).flat();
    close("tracker.ratings", got, want, 1e-7, `${h.name} #${j}`);
    close("tracker.evidence", trk.evidence, s.evidence, 1e-9, `${h.name} #${j}`);
  });
  // the history must move the beliefs: a tracker that ignored evidence would
  // still match the joining prior on any entity seen only once
  const last = h.steps.at(-1).after;
  moved("tracker", Object.values(last).map(() => 0), Object.values(last).map(r => r[0]), h.name);
  for (const c of h.top_k) {
    const q = trk.topK(h.ids, c.k, { performance: c.performance });
    close("tracker.topK", q, c.q, 1e-8, `${h.name} k=${c.k}${c.performance ? " perf" : ""}`);
  }
  const st = trk.topStability(h.ids, h.stability.k);
  same("tracker.topStability", st.shown, h.stability.shown, `${h.name} shown`);
  close("tracker.topStability", st.stability, h.stability.stability, 1e-8, h.name);
  // a saved and restored tracker is the same tracker
  const back = R.AbilityTracker.fromJSON(JSON.parse(JSON.stringify(trk.toJSON())));
  same("tracker.json", back.toJSON(), trk.toJSON(), h.name);
}

{
  const g = V.top_k_large;
  const trk = R.AbilityTracker.fromJSON({ drift: 0.02, driftExp: 0.5, initVar: 4, beta2: 1,
    tau2: 0.25, base: "normal", orderMethod: "exact", evidence: 0, state: g.state });
  const ids = g.state.map(r => r[0]);
  for (const c of g.cases) {
    const t0 = performance.now();
    const q = trk.topK(ids, c.k);
    const ms = performance.now() - t0;
    close("topK large", q, c.q, 1e-8, `n=${ids.length} k=${c.k}`);
    console.log(`time  topK n=${ids.length} k=${c.k}: ${ms.toFixed(0)} ms`);
  }
  close("topK large", trk.topStability(ids, 10).stability, g.stability, 1e-8, "stability");
}

for (const [i, c] of V.update_margins_full.entries()) {
  moved("update_margins_full", c.m, c.m_post, `case ${i}`);
  const o = c.opts;
  const r = R.updateMarginsFull(c.m, c.S, { margins: o.margins ?? null, scores: o.scores ?? null,
    lengthsScale: o.lengths_scale, beta2: o.beta2 ?? 1, measVar: o.meas_var ?? 0,
    transform: o.transform_name === "double" ? (L => L.map(x => 2 * x)) : (o.transform ?? null) });
  close("update_margins_full", r.m, c.m_post, 1e-10, `case ${i} m`);
  close("update_margins_full", r.S.flat(), c.S_post.flat(), 1e-10, `case ${i} S`);
  close("update_margins_full", r.logZ, c.logZ, 1e-10, `case ${i} logZ`);
}

const denseOpts = p => ({ lengthsScale: p.lengths_scale, tau2: p.tau2, transform: p.transform ?? null,
  measVar: p.meas_var, timescale: p.timescale, priorVar: p.prior_var });
const defined = o => Object.fromEntries(Object.entries(o).filter(([, x]) => x !== undefined));
for (const h of V.rate_history) {
  // the races one at a time from a saved state, as a resumed filter
  let state = null;
  h.races.forEach((race, j) => {
    const base = defined(denseOpts(h.params));
    const opts = state == null ? base
      : defined({ ...base, timescale: undefined, priorVar: undefined, state });
    const r = R.rateHistory([race], { ...opts, returnState: true });
    state = r.state;
    const ids = Object.keys(h.steps[j].ratings);
    close("rateHistory.step", ids.map(i => r.ratings[i]).flat(), ids.map(i => h.steps[j].ratings[i]).flat(), 1e-8, `${h.name} #${j}`);
    close("rateHistory.step", r.logZ, h.steps[j].logZ, 1e-8, `${h.name} #${j} logZ`);
  });
  // and the whole history in one pass equals the split one, as python's does (#776)
  const w = R.rateHistory(h.races, defined(denseOpts(h.params)));
  const ids = Object.keys(h.whole);
  close("rateHistory.whole", ids.map(i => w.ratings[i]).flat(), ids.map(i => h.whole[i]).flat(), 1e-8, h.name);
  close("rateHistory.whole", w.logZ, h.logZ, 1e-8, `${h.name} logZ`);
  moved("rateHistory", ids.map(() => 0), ids.map(i => h.whole[i][0]), h.name);
}

{
  const w = V.walk_forward;
  const r = R.walkForward(w.contests, { warmup: w.warmup, marketArm: false });
  same("walk_forward", r.nScored, w.n_scored, "n_scored");
  close("walk_forward", r.logLossModel, w.log_loss_model, 1e-8, "log loss");
  close("walk_forward", r.evidence, w.evidence, 1e-9, "evidence");
}

// guards: refused by name, never silently ignored
const rejects = (fn, why, expect) => {
  checks++;
  try { fn(); fails++; console.log(`FAIL  guard ${why}: accepted`); }
  catch (e) { if (!e.message.includes(expect)) { fails++; console.log(`FAIL  guard ${why}: ${e.message}`); } }
};
const T = () => new R.AbilityTracker();
rejects(() => T().observe(["a", "a"], 0, { order: [0, 1] }), "repeated id", "repeats");
rejects(() => T().observe(["a", "b"], 0, { scores: [0, NaN] }), "NaN score", "not finite");
rejects(() => { const t = T(); t.observe(["a", "b"], 5, { order: [0, 1] }); t.observe(["a", "b"], 4, { order: [0, 1] }); }, "time backwards", "older than");
rejects(() => T().observe(["a", "b", "c"], 0, { order: [0, 0, 1] }), "repeated label", "repeats label");
rejects(() => T().observe(["a", "b"], 0, { order: [0, 2] }), "label out of range", "outside");
rejects(() => T().observe(["a", "b"], 0, { order: [0, 1], winner: 0 }), "two outcomes", "give one outcome");
rejects(() => T().observe(["a", "b"], 0, { scroes: [0, 1] }), "misspelled option", "unknown option");
rejects(() => new R.AbilityTracker({ orderMethod: "moment" }), "unported order method", "not ported");
rejects(() => new R.AbilityTracker({ base: "gumbel" }), "unported base", "not ported");
rejects(() => T().observe(["a", "b"], 0, { groups: [1, 1] }), "unported groups", "not ported");
rejects(() => T().observe(["a", "b"], 0, { scores: [0] }), "short scores", "one entry per entrant");
rejects(() => R.orderFromPerformance([1, 1]), "tie in converter", "tie");
rejects(() => T().topK(["a", "b"], 3), "k too large", "k must lie");
rejects(() => R.rateHistory([{ runners: ["a", "b"], order: [0, 1] }]), "dense order not ported", "not ported");
rejects(() => R.rateHistory([{ runners: ["a", "b"], t: 2, scores: [0, 1] }, { runners: ["a", "b"], t: 1, scores: [0, 1] }]), "dense time backwards", "older than");
rejects(() => R.rateHistory([{ runners: ["a", "b"], margins: [0, NaN] }]), "dense NaN margin", "not finite");
rejects(() => R.rateHistory([{ runners: ["a", "b"], margins: [0, 1] }], { lengthsScale: 0 }), "lengths scale 0", "lengths_scale");
rejects(() => R.updateMarginsFull([0, 0], [[1, 0], [0, 1]], { margins: [0, 1], scores: [1, 0] }), "margins and scores", "exactly one");
for (const bad of [0, -1, NaN, Infinity, [1, 2], true])
  rejects(() => T().observe(["a", "b"], 0, { order: [0, 1], beta2: bad }), `event beta2 ${String(bad)}`, "beta2 must be");
rejects(() => T().topK(["a", "b"], 1, { perfomance: true }), "misspelled topK option", "unknown option");

// batch fits (factor_ratings): the objective, gradient, likelihood and standard
// errors at a given theta agree to rounding; the optimum to the polished MAP.
for (const c of V.batch_design) {
  const o = { ridge: c.ridge, weights: c.weights };
  const t0 = performance.now();
  const f = FR.fitDesignRatings(c.events, c.n_feat, { ...o, se: true });
  const ms = performance.now() - t0;
  same("batch design", f.info.converged, true, `${c.name}: converged`);
  close("batch design", f.theta, c.theta, 1e-9, `${c.name}: theta`);
  close("batch design", f.se, c.se, 1e-8, `${c.name}: se at the fit`);
  close("batch design", FR.designSe(c.theta, c.events, c.n_feat, o), c.se, 1e-11, `${c.name}: se`);
  close("batch design", FR.designSe(c.theta, c.events, c.n_feat, { ...o, seFor: c.se_for }), c.se_some, 1e-9, `${c.name}: se_for`);
  const ob = FR.designObjective(c.probe, c.events, c.n_feat, o);
  close("batch design", ob.value, c.objective, 1e-11, `${c.name}: objective`);
  close("batch design", ob.grad, c.grad, 1e-10, `${c.name}: gradient`);
  close("batch design", FR.designLoglik(c.probe, c.events), c.loglik_probe, 1e-10, `${c.name}: loglik`);
  const far = FR.designLoglik(c.far, c.events);
  close("batch design", far, c.loglik_far, 1e-9, `${c.name}: loglik far out`);
  same("batch design", far.filter(v => !(v <= 0)), [], `${c.name}: a probability is at most one (#267)`);
  // the answer moves when the evidence does: drop the weights, or the position column's ridge
  const other = c.weights ? { ridge: c.ridge } : { ridge: c.ridge, weights: c.events.map((_, e) => (e % 2 ? 0.25 : 1)) };
  moved("batch design", c.theta, FR.fitDesignRatings(c.events, c.n_feat, other).theta, `${c.name}: weights move the fit`);
  console.log(`time  fitDesignRatings ${c.name}: ${ms.toFixed(0)} ms, ${f.info.nIter} Newton steps`);
}
for (const c of V.batch_factor) {
  const o = { ridge: c.ridge };
  const f = FR.fitFactorRatings(c.events, c.n_entities, c.n_cov, { ...o, se: true });
  same("batch factor", f.info.converged, true, `${c.name}: converged`);
  close("batch factor", f.B.flat(), c.B.flat(), 1e-9, `${c.name}: B`);
  close("batch factor", f.se.flat(), c.se.flat(), 1e-8, `${c.name}: se at the fit`);
  close("batch factor", FR.factorSe(c.B, c.events, o).flat(), c.se.flat(), 1e-11, `${c.name}: se`);
  close("batch factor", FR.factorLoglik(c.B, c.events), c.loglik, 1e-10, `${c.name}: loglik`);
  const [s0, , x0] = c.events[0];
  close("batch factor", FR.factorAbilities(c.B, s0, x0), c.abilities, 1e-12, `${c.name}: abilities`);
  close("batch factor", FR.predictFactor(c.B, s0, x0), c.predict, 1e-9, `${c.name}: predict`);
  const r = FR.covariateContrastReport(c.events, c.n_entities, c.n_cov);
  const nn = a => a.map(v => (Number.isNaN(v) ? null : v));
  const ref = c.contrast;
  same("batch factor", nn(r.share.flat()).map(v => v === null), ref.share.map(v => v === null), `${c.name}: contrast unseen`);
  close("batch factor", r.share.flat().filter(v => !Number.isNaN(v)), ref.share.filter(v => v !== null), 1e-12, `${c.name}: contrast share`);
  close("batch factor", r.counts, ref.counts, 0, `${c.name}: contrast counts`);
  close("batch factor", r.sdObserved, ref.sd_observed, 1e-12, `${c.name}: sd observed`);
  close("batch factor", r.sdNull, ref.sd_null, 1e-12, `${c.name}: sd null`);
  same("batch factor", nn(r.ratio).map(v => v === null), ref.ratio.map(v => v === null), `${c.name}: ratio undefined`);
  close("batch factor", r.ratio.filter(v => !Number.isNaN(v)), ref.ratio.filter(v => v !== null), 1e-12, `${c.name}: ratio`);
}
// the Hessian's row cache gives the same blocks bit for bit as no cache, on
// every design case and at each theta: a wrong cache key fails here whatever
// its size, including keys whose effect on a standard error is below tolerance
for (const c of V.batch_design) {
  for (const [tag, th] of [["theta", c.theta], ["probe", c.probe], ["far", c.far]]) {
    const { cached, uncached } = FR._hessianCacheCheck(th, c.events, c.n_feat);
    const flat = b => b.flatMap(H => H.flat());
    const a = flat(cached), u = flat(uncached);
    same("batch hessian cache", a.length === u.length && a.every((v, i) => Object.is(v, u[i])), true, `${c.name} at ${tag}: cached == uncached, bit for bit`);
  }
}
// the tracker's order step through the typed pass and its row cache gives the
// same means, variances and evidence bit for bit as _orderPassOnGrid alone, on
// the Python update cases and on seeded cases: partial orders, ties in a
// runner's (mean, sd) or in its mean alone, far-apart fields that underflow into the log pass
{
  let seed = 7;
  const u = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return (seed + 0.5) / 2147483648; };
  const cases = V.update_ranking_exact.filter(c => typeof c.beta2 === "number").map(c => [c.m, c.v, c.order, c.beta2, "python"]);
  for (let i = 0; i < 24; i++) {
    const n = 3 + (i % 10), k = i % 3 === 0 ? Math.max(3, n - 2) : n;
    const m = Array.from({ length: n }, () => 3 * (u() - 0.5)), v = Array.from({ length: n }, () => 0.05 + u());
    if (i % 4 === 1) { m[1] = m[0]; v[1] = v[0]; }      // two runners share their rows
    if (i % 4 === 2) m[1] = m[0];                       // a shared mean under different sds
    const order = Array.from({ length: n }, (_, j) => j).sort(() => u() - 0.5).slice(0, k);
    cases.push([m, v, order, 0.2 + u(), `seeded ${i} n=${n} k=${k}`]);
  }
  // fields that leave the linear domain: the last stage tiny but not zero
  // (the last finisher 52 sd clear), and a wholly reversed far-apart field
  const far = [[[0, 0, 52], [0.5, 0.5, 0.5], [0, 1, 2], 0.5, "a stage below the floor"],
               [[60, 0, -60, 1], [1e-3, 1e-3, 1e-3, 1e-3], [3, 2, 1, 0], 1e-3, "underflow into logs"]];
  const S = R._ORDER_STATS;
  const run = (list, expectFallback) => {
    const before = { ...S };
    for (const [m, v, order, b2, label] of list) {
      const { fast, ref } = R._orderUpdateCheck(m, v, order, b2);
      const a = [...fast.m, ...fast.v, fast.lz], b = [...ref.m, ...ref.v, ref.lz];
      same("order step", a.length === b.length && a.every((x, i) => Object.is(x, b[i])), true, `${label}: typed and cached == reference, bit for bit`);
      if (expectFallback) same("order step", S.fallback > before.fallback, true, `${label}: falls back to the reference pass`);
    }
    return { fast: S.fast - before.fast, hits: S.hits - before.hits, fallback: S.fallback - before.fallback };
  };
  // in the linear domain every pass is the typed one, so a fault that the
  // fallback would mask (a wrong row caught only by the shift test) fails here
  const lin = run(cases, false);
  same("order step", [lin.fast > 0, lin.hits > 0, lin.fallback], [true, true, 0], "linear cases: typed pass and row-cache hits, no fallback");
  for (const c of far) run([c], true);
}
{
  const c = V.batch_near_certain;
  const lp = FR.designLoglik(c.theta, c.events);
  close("batch near-certain", lp, c.loglik, 1e-12, "loglik");
  same("batch near-certain", lp.filter(v => !(v <= 0)), [], "a probability is at most one (#267)");
  same("batch near-certain", lp.filter(v => v === 0).length >= c.clamped, true, `${c.clamped} clamped events read exactly 0`);
}
{
  const c = V.batch_design[0];
  rejects(() => FR.fitDesignRatings(c.events, c.n_feat, { base: "gumbel" }), "batch unported base", "not ported");
  rejects(() => FR.fitDesignRatings(c.events, c.n_feat, { rigde: 1 }), "batch misspelled option", "unknown option");
  rejects(() => FR.fitDesignRatings(c.events, c.n_feat, { weights: [1] }), "batch short weights", "one entry per event");
  rejects(() => FR.fitDesignRatings(c.events, c.n_feat, { weights: c.events.map(() => -1) }), "batch negative weight", "non-negative");
  rejects(() => FR.fitDesignRatings(c.events, c.n_feat, { ridge: [1] }), "batch short ridge", "one value per feature");
  rejects(() => FR.fitDesignRatings([[c.events[0][0], [0, 0]]], c.n_feat), "batch repeated row", "repeats");
  rejects(() => FR.fitDesignRatings([[[[1, NaN]], [0]]], 2), "batch NaN design", "non-finite");
  rejects(() => FR.fitDesignRatings([], c.n_feat), "batch no events", "no events");
  rejects(() => FR.fitFactorRatings([[[0, 0], [0, 1], [1]]], 2, 1), "batch repeated entity", "repeats");
}

// tuning.select: the choice and the three ways a sweep misleads
const sameReport = (fam, r, ref, label, tol = 1e-15) => {
  same(fam, [r.inert, r.atEdge, r.saturated, r.trustworthy, r.text], [ref.inert, ref.at_edge, ref.saturated, ref.trustworthy, ref.text], `${label}: flags and text`);
  close(fam, r.spread, ref.spread, tol, `${label}: spread`);
};
for (const [i, c] of V.tuning.select.entries()) {
  const { best, report } = TU.select(c.scores, { name: c.name, order: c.order });
  same("tuning", best, c.report.best, `select ${i}: best`);
  sameReport("tuning", report, c.report, `select ${i}`);
}
{
  const g = V.tuning.grid;
  const { best, reports } = TU.selectGrid(g.scores, g.names);
  same("tuning", best, g.best, "selectGrid best");
  for (const nm of g.names) sameReport("tuning", reports[nm], g.reports[nm], `selectGrid ${nm}`);
  rejects(() => TU.select([]), "select empty", "non-empty");
  rejects(() => TU.select([[1, 0.5], [2, NaN]]), "select NaN", "finite");
  rejects(() => TU.select([[1, 0.5], [2, 0.4]], { order: [1, 3] }), "select order absent", "absent");
  rejects(() => TU.select([[1, 0.5], [2, 0.4]], { order: [1] }), "select order omits", "omits");
  rejects(() => TU.select([[1, 0.5], [2, 0.4]], { order: [1, 2, 1] }), "select order twice", "twice");
  rejects(() => TU.requireLive(TU.select(V.tuning.select[0].scores).report), "requireLive inert", "inert");
  rejects(() => TU.select([[1, 0.5]], { tolerance: 1 }), "select misspelled option", "unknown option");
}
for (const c of V.sweep_offset_ridge) {
  const r = FR.sweepOffsetRidge(c.train, c.val, c.n_entities, c.n_cov, { offsetGrid: c.grid });
  close("sweep", r.valLoss, c.val_loss, 1e-9, "validation loss per penalty");
  same("sweep", [r.offsetRidge, r.atScalarLimit, r.atEdge], [c.offset_ridge, c.at_scalar_limit, c.at_edge], "choice and flags");
  close("sweep", r.B.flat(), c.B.flat(), 1e-9, "B at the choice");
  sameReport("sweep", r.report, c.report, "report", 1e-9);   // its spread is of losses held to 1e-9
  rejects(() => FR.sweepOffsetRidge(c.train, c.val, c.n_entities, c.n_cov, { levelCol: 2 }), "sweep level column", "levelCol");
}

for (const [f, e] of Object.entries(worst)) console.log(`ok    ${f}: worst rel err ${e.toExponential(2)}`);
console.log(`${checks - fails}/${checks} checks pass`);
process.exit(fails ? 1 : 0);
