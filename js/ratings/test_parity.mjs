// Parity of the browser ratings port against the Python reference.
//   node js/ratings/test_parity.mjs
// Vectors: test_vectors.json from gen_test_vectors.py (seeded). Every family
// is first shown to MOVE the answer, so a constant or identity update cannot
// pass by matching an unmoved prior.
import { readFileSync } from "node:fs";
const here = new URL(".", import.meta.url).pathname;
const R = await import(here + "../../docs/js/winning/ratings.mjs");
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

for (const [f, e] of Object.entries(worst)) console.log(`ok    ${f}: worst rel err ${e.toExponential(2)}`);
console.log(`${checks - fails}/${checks} checks pass`);
process.exit(fails ? 1 : 0);
