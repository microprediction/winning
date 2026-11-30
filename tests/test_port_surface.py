"""The three engines are compared by 43 hand-written parity scenarios, and
a verb or option nobody wrote a scenario for is invisible. This file makes
the gaps declared instead of accidental.

Three divergences reached `main` before anyone noticed: the rank-one node
handover moved in python only (#153), the pair closed form's weight
normalisation moved in python only (#171), and the inverse's damping
likewise (#178). The audit that followed found two more that no scenario
could ever have caught, because no scenario called the code: the browser
port SILENTLY IGNORED `cov=` and returned the independent race, and R's
`fit_covariance` crashed outright on an n=8 fixture.

So every public verb must carry a declared status per port, and every
keyword of the two central verbs must be exercised or declared. Adding a
verb, or a keyword, fails these tests until someone decides what the ports
do about it. The rule that matters: a declared gap must be a LOUD gap --
a port that silently ignores what it does not implement is the one failure
mode that looks like an answer.
"""
import inspect
import pathlib
import re

import pytest

import winning.factor as wf
import winning.factor.blocks as wfb

ROOT = pathlib.Path(__file__).resolve().parents[1]
R_NS = (ROOT / "r" / "winning" / "NAMESPACE").read_text()
JS_SRC = "\n".join(f.read_text() for f in (ROOT / "docs/js/winning").glob("*.mjs"))
GEN = (ROOT / "parity" / "gen_vectors.py").read_text()
CHECK_R = (ROOT / "parity" / "check.R").read_text()
CHECK_JS = (ROOT / "parity" / "check.mjs").read_text()

PARITY = "parity"        # exercised by a parity scenario in all three
PRESENT = "present"      # exported by the port, deliberately not in parity
GAP = "gap"              # not in the port, with a reason


def _camel(name):
    head, *rest = name.split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


# verb -> (R status, js status, reason for any gap or uncovered presence)
SURFACE = {
    "abilities_from_block_race":           (PARITY, PARITY, ""),
    "abilities_from_probabilities":        (GAP, GAP,
                                        "alias of a verb that carries the parity scenario"),
    "abilities_from_probabilities_factor": (PRESENT, GAP,
                                        "alias of a verb that carries the parity scenario"),
    "abilities_from_race":                 (PARITY, PARITY, ""),
    "abilities_from_rank_marginal":        (PARITY, PARITY, ""),
    "abilities_from_softmax":              (GAP, GAP,
                                        "alias of a verb that carries the parity scenario"),
    "abilities_from_topk":                 (PARITY, PARITY, ""),
    "abilities_from_win_probabilities":    (GAP, GAP,
                                        "python only"),
    "block_race_jacobian":                 (PARITY, PARITY, ""),
    "block_race_probabilities":            (PARITY, PARITY, ""),
    "bottom_k_probabilities":              (PARITY, PARITY, ""),
    "calibrate_abilities":                 (PRESENT, GAP,
                                        "alias of abilities_from_race, which carries the"
                                        " scenario; the browser exposes the one name"),
    "concentration_matrix":                (PRESENT, PRESENT,
                                        "exported by all three and exercised by none:"
                                        " a scenario would be worth adding"),
    "crn_posterior":                       (GAP, GAP,
                                        "python only: a belief update (#624), not a race"
                                        " verb; its output feeds the ported verbs"),
    "crn_posterior_replicates":            (GAP, GAP,
                                        "python only: as crn_posterior"),
    "exponential_power_base":              (GAP, GAP,
                                        "a base density, not a verb: the ports carry normal,"
                                        "gumbel, logistic and laplace inline and take a"
                                        "callable for the rest"),
    "factor_model":                        (GAP, GAP,
                                        "covariance fitting, reached through cov= rather than"
                                        "called"),
    "factor_model_contrast":               (GAP, GAP,
                                        "python only"),
    "factor_model_projected":              (GAP, GAP,
                                        "python only"),
    "failure_base":                        (GAP, GAP,
                                        "a base density, not a verb: the ports carry normal,"
                                        "gumbel, logistic and laplace inline and take a"
                                        "callable for the rest"),
    "feature_bandit_posterior":            (GAP, GAP,
                                        "python only: as crn_posterior"),
    "fit_covariance":                      (PRESENT, GAP,
                                        "covariance fitting, reached through cov= rather than"
                                        "called"),
    "fit_factor_model_missing":            (GAP, GAP,
                                        "python only: estimation of the CRN posteriors'"
                                        " (V, D) from a score matrix with NaN (#637)"),
    "fit_tree":                            (GAP, GAP,
                                        "python only: dense-covariance intake onto a known"
                                        " genealogy (#622); the ports price the Tree it returns"),
    "harville_order_logprob":              (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "harville_place_probabilities":        (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "harville_prefix_logprob":             (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "hermite_nodes":                       (PARITY, PARITY, ""),
    "jacobian_vector_product":             (GAP, GAP,
                                        "python only"),
    "loc_scale_from_topk_pair":            (PARITY, PARITY, ""),
    "loc_scale_from_win_and_second":       (PARITY, PARITY, ""),
    "nested_race_jacobian":                (PARITY, PARITY, ""),
    "nested_race_probabilities":           (PARITY, PARITY, ""),
    "ordered_probabilities":               (GAP, GAP,
                                        "python only"),
    "plackett_luce_order_logprob":         (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "plackett_luce_prefix_logprob":        (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "plackett_luce_topk_probabilities":    (GAP, GAP,
                                        "order-statistics likelihood, python only"),
    "polish_race":                         (PARITY, PARITY, ""),
    "qmc_nodes":                           (GAP, GAP,
                                        "python only"),
    "race_jacobian":                       (PARITY, PARITY, ""),
    "race_jacobian_row":                   (GAP, GAP,
                                        "a single Jacobian row, an internal of the full"
                                        "Jacobian"),
    "race_probabilities":                  (PARITY, PARITY, ""),
    "rank_probabilities":                  (PARITY, PARITY, ""),
    "removal_shares":                      (GAP, GAP,
                                        "python only"),
    "skew_logistic_base":                  (GAP, GAP,
                                        "a base density, not a verb: the ports carry normal,"
                                        "gumbel, logistic and laplace inline and take a"
                                        "callable for the rest"),
    "skew_normal_base":                    (GAP, GAP,
                                        "a base density, not a verb: the ports carry normal,"
                                        "gumbel, logistic and laplace inline and take a"
                                        "callable for the rest"),
    "softmax_probabilities":               (GAP, GAP,
                                        "python only"),
    "student_base":                        (GAP, GAP,
                                        "a base density, not a verb: the ports carry normal,"
                                        "gumbel, logistic and laplace inline and take a"
                                        "callable for the rest"),
    "tie_densities":                       (GAP, GAP,
                                        "python only"),
    "top_k_jacobian":                      (GAP, GAP,
                                        "python only"),
    "top_k_jacobian_row":                  (GAP, GAP,
                                        "a single Jacobian row, an internal of the full"
                                        "Jacobian"),
    "top_k_jacobian_row_sigma":            (GAP, GAP,
                                        "a single Jacobian row, an internal of the full"
                                        "Jacobian"),
    "top_k_jacobians":                     (PARITY, PARITY, ""),
    "top_k_probabilities":                 (PARITY, PARITY, ""),
    "tree_race_jacobian":                  (PARITY, PARITY, ""),
    "tree_race_probabilities":             (PARITY, PARITY, ""),
    "update_contrast":                     (GAP, GAP,
                                        "python only: a belief update (#625), not a race"
                                        " verb; its output feeds the ported verbs"),
    "win_probabilities":                   (GAP, GAP,
                                        "alias of a verb that carries the parity scenario"),
    "win_probabilities_factor":            (PRESENT, GAP,
                                        "python only"),
}


# every module of the factor package, not just the top-level facade: the
# first cut inspected `winning.factor` and `winning.factor.blocks` only, so
# top_k_jacobians, race_jacobian, polish_race and fit_covariance -- three of
# them exported by R, two by the browser -- had no declared status at all
# while this file claimed to cover the surface (#187).
import winning.factor.core as wfc          # noqa: E402
import winning.factor.permutations as wfp  # noqa: E402
import winning.factor.polish as wfo        # noqa: E402
import winning.factor.races as wfr         # noqa: E402
import winning.factor.topk as wft          # noqa: E402

# winning.torch: PyTorch heads, python only by nature (a training-loop
# API, not a pricing verb; R and the browser have no autograd to serve).
# Not swept by _public_verbs (it is not winning.factor and importing it
# needs torch), so its public names are declared here and checked
# against the subpackage's __all__ statically, with or without torch.
TORCH_ONLY = {
    "race_log_prob":           "python only: PyTorch head (win log-probs, analytic backward)",
    "race_lattice":            "python only: PyTorch head (the lattice race_log_prob uses)",
    "race_log_prob_factor":    "python only: PyTorch head (factor race over fixed nodes)",
    "thurstone_nll":           "python only: PyTorch loss",
    "ordered_prefix_log_prob": "python only: PyTorch loss",
    "topk_log_prob":           "python only: PyTorch loss",
}


def test_torch_heads_are_declared_python_only():
    import ast
    tree = ast.parse((ROOT / "winning" / "torch" / "__init__.py").read_text())
    exported = None
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "__all__"
                        for t in node.targets)):
            exported = set(ast.literal_eval(node.value))
    assert exported == set(TORCH_ONLY), (
        "winning.torch.__all__ and TORCH_ONLY disagree: "
        f"undeclared {sorted(exported - set(TORCH_ONLY))}, "
        f"stale {sorted(set(TORCH_ONLY) - exported)}")
    r_exports = set(re.findall(r"^export\((\w+)\)", R_NS, re.M))
    js_exports = set(re.findall(r"export function (\w+)", JS_SRC))
    for name in TORCH_ONLY:
        assert name not in r_exports and _camel(name) not in js_exports, (
            f"{name} is declared python only but a port exports it")


_HELPERS = {"as_loadings", "as_idio", "as_variance", "load_fastrace",
            "forward_grid", "kink_lattice", "roots_hermitenorm", "ndtr",
            "ndtri",
            "log_ndtr", "logsumexp"}


def _public_verbs():
    seen = {}
    for mod in (wf, wfb, wfc, wfp, wfo, wfr, wft):
        for name in dir(mod):
            if name.startswith("_"):
                continue
            obj = getattr(mod, name)
            if inspect.ismodule(obj) or not callable(obj):
                continue
            if not getattr(obj, "__module__", "").startswith("winning.factor"):
                continue
            if name in _HELPERS:
                continue            # shape/dispatch helpers, not race verbs
            seen[name] = obj
    return seen


VERBS = _public_verbs()


def test_every_public_verb_has_a_declared_port_status():
    """A new verb must not arrive without someone deciding what R and the
    browser do about it. That decision is the whole point of this file."""
    undeclared = sorted(set(VERBS) - set(SURFACE))
    stale = sorted(set(SURFACE) - set(VERBS))
    assert not undeclared, (
        "public factor verbs with no entry in SURFACE -- add one saying "
        "whether each port has it, and why not:\n  " + "\n  ".join(undeclared))
    assert not stale, (
        "SURFACE names verbs that no longer exist:\n  " + "\n  ".join(stale))


@pytest.mark.parametrize("verb", sorted(SURFACE))
def test_declared_presence_matches_the_port_sources(verb):
    r_status, js_status, reason = SURFACE[verb]
    in_r = bool(re.search(rf"^export\({re.escape(verb)}\)", R_NS, re.M))
    in_js = bool(re.search(rf"export function {re.escape(_camel(verb))}\b",
                           JS_SRC))
    assert in_r == (r_status != GAP), (
        f"{verb}: SURFACE says R {r_status}, NAMESPACE says "
        f"{'exported' if in_r else 'absent'}")
    assert in_js == (js_status != GAP), (
        f"{verb}: SURFACE says js {js_status}, exports say "
        f"{'present' if in_js else 'absent'}")
    if GAP in (r_status, js_status) or PRESENT in (r_status, js_status):
        assert reason, f"{verb}: a gap or an uncovered export needs a reason"


@pytest.mark.parametrize("verb", sorted(v for v, s in SURFACE.items()
                                        if s[0] == PARITY or s[1] == PARITY))
def test_parity_claims_are_backed_by_a_scenario(verb):
    """Claiming PARITY means all three engines really run it on the same
    input: the verb is called in the generator AND named in both checkers."""
    assert re.search(rf"\b{re.escape(verb)}\(", GEN), \
        f"{verb} is declared PARITY but the generator never calls it"
    assert re.search(rf"\b{re.escape(verb)}\(", CHECK_R), \
        f"{verb} is declared PARITY but check.R never calls it"
    assert re.search(rf"\b{re.escape(_camel(verb))}\(", CHECK_JS), \
        f"{verb} is declared PARITY but check.mjs never calls it"


def _call_args(src, verb):
    """Argument text of every `verb(...)` call in src, parens balanced --
    a non-greedy regex stops at the first `)` and silently reports a call
    as not exercising the keywords past it."""
    out = []
    for m in re.finditer(rf"\b{re.escape(verb)}\(", src):
        i = m.end()
        depth = 1
        while i < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        out.append(src[m.end():i - 1])
    return out


# keyword -> reason it is not exercised by a parity scenario
OPTION_WAIVERS = {
    "race_probabilities": {
        "temperature": "softmin is python only",
        "structure": "covered by the grammar scenarios, which call the "
                     "dispatch directly",
        "F": "the node rule chooses F; hermite_nodes carries its own scenario",
        "W": "as F",
        "window": "covered by factor2_span",
        "delta": "a numerical floor, not a mode",
        "kink_split": "python-only opt-in (the split lattice); the ports "
                      "have the default uniform lattice the scenarios pin",
    },
    "abilities_from_race": {
        "temperature": "softmin is python only",
        "structure": "covered by invert_blocks",
        "F": "the node rule chooses F",
        "W": "as F",
        "target_floor": "a contract on the target, pinned by python tests",
        "return_info": "diagnostics, not a different race",
        "n_iter": "iteration budget, not a different race",
        "tol": "as n_iter",
        "kink_split": "python-only opt-in (the split lattice), as for "
                      "race_probabilities",
    },
}


@pytest.mark.parametrize("verb", sorted(OPTION_WAIVERS))
def test_every_keyword_is_exercised_or_waived(verb):
    """The `cov=` defect was an OPTION gap, not a verb gap: the browser
    accepted the key and ignored it. Every keyword of the two central verbs
    must therefore be either exercised by a scenario or waived by name."""
    sig = inspect.signature(VERBS[verb])
    kw = [p for p, v in sig.parameters.items()
          if v.default is not inspect.Parameter.empty]
    calls = _call_args(GEN, verb)
    exercised = {k for k in kw if any(re.search(rf"\b{k}\s*=", c) for c in calls)}
    waived = set(OPTION_WAIVERS[verb])
    missing = sorted(set(kw) - exercised - waived)
    assert not missing, (
        f"{verb}: keywords neither exercised by a parity scenario nor "
        f"waived in OPTION_WAIVERS:\n  " + "\n  ".join(missing))
    unknown = sorted(waived - set(kw))
    assert not unknown, f"{verb}: OPTION_WAIVERS names dead keywords: {unknown}"


def test_a_declared_option_gap_is_a_loud_gap():
    """The rule this whole file exists for. `cov=` is now served by R --
    it routes a degraded fit to GHK as python does, pinned by the
    cov_degraded_route scenario -- and is still absent from the browser,
    which must therefore REJECT the key. It used to swallow it and return
    the independent race, identical even for an all-zero covariance."""
    races = (ROOT / "docs/js/winning/races.mjs").read_text()
    core = (ROOT / "docs/js/winning/core.mjs").read_text()
    # the guard and its reasons moved to core.mjs when every module needed
    # them; `cov` still has to carry a reason rather than "unknown option"
    assert "export function checkOpts" in core
    assert "cov:" in core and "fitGrammar" in core, \
        "cov needs a reason, not just a rejection"
    # each API validates its OWN signature: one shared union let each accept
    # the other's options and ignore them (#186)
    for const in ("FORWARD_OPTS", "INVERSE_OPTS"):
        allowed = re.search(rf"const {const} = new Set\(\[(.*?)\]\)",
                            races, re.S).group(1)
        assert "cov" not in allowed, f"cov must not be in {const}"
    fwd = re.search(r"const FORWARD_OPTS = new Set\(\[(.*?)\]\)", races, re.S).group(1)
    inv = re.search(r"const INVERSE_OPTS = new Set\(\[(.*?)\]\)", races, re.S).group(1)
    assert "nIter" not in fwd and "tol" not in fwd, "inverse-only keys leaked forward"
    assert "returnSlopes" not in inv and "window" not in inv, "forward-only keys leaked"
    for fn, const in (("raceProbabilities", "FORWARD_OPTS"),
                      ("abilitiesFromRace", "INVERSE_OPTS")):
        i = races.index(f"export function {fn}(")
        assert f"checkOpts(opts, {const}," in races[i:i + 900], f"{fn} must check {const}"

    # R serves cov= but has no GHK, so it prices the fit where python
    # routes -- 4.6e-3 apart on the n=8 fixture, and it used to say
    # nothing at all. fit.R reports the two failure classes and races.R
    # warns on them.
    r_fit = (ROOT / "r/winning/R/fit.R").read_text()
    r_races = (ROOT / "r/winning/R/races.R").read_text()
    assert "degraded =" in r_fit, "fit.R must report the degradation"
    assert ".warn_degraded_cov" in r_races
    assert "warning(" in r_races
    for fn in ("race_probabilities <- function", "abilities_from_race <- function"):
        i = r_races.index(fn)
        # (window widened for #1051's routing budget line)
        assert ".warn_degraded_cov(fit," in r_races[i:i + 1600], fn


def test_python_and_r_reject_unknown_keywords_by_language():
    """Only a keyword-object API needs the guard above; pin that the other
    two really do raise, so nobody 'harmonises' by loosening them."""
    import numpy as np
    with pytest.raises(TypeError):
        wf.race_probabilities(np.array([0.0, 1.0]), D=np.ones(2), nope=1)


# an R or browser export that answers to no python verb: the registry is
# driven from python, so without this a port could grow a race verb the
# audit never sees (#187)
PORT_ONLY = {
    "R": {"ability_implied_dividends", "ability_implied_state_prices",
          "dividend_implied_ability", "dividends_from_prices",
          "prices_from_dividends", "solve_for_implied_offsets",
          "state_price_implied_ability", "state_prices_from_offsets",
          "skew_normal_density", "tree_from_hclust", "tree_from_linkage",
          "Blocks", "Factor", "Independent", "Nested", "Tree",
          "hermite_nodes", "win_probabilities_factor"},
    # browser-only: a reduced covariance fitter for the demo pages (blocks
    # omitted for latency, so NOT the package's fit_covariance), and the
    # dependency-free node family the ports use where python has Sobol
    # asFactorNodes is a browser-only guard: python gets the same
    # refusal free from numpy, which will not build a float array from
    # ragged rows and fails the matmul on a wrong rank (#290). Its
    # companion is named asWeights, matching python's as_weights.
    "js": {"fitGrammar", "haltonNormalNodes", "asFactorNodes",
           # boundary helpers and the demo's Monte Carlo factor (#334, #357,
           # #394): plumbing with race-like names, no python verb
           "asAbilities", "validateCovariance", "raceFactor",
           # polishRace's kink-split pair (#1011): python's
           # race_probabilities / race_jacobian(..., kink_split=True) in
           # one pass, exported across modules for the polish only
           "splitRaceJacobian"},
}


def _race_like(name):
    """The ports also export linear algebra and plumbing (cholesky, solve,
    mean, ndtr). Only names that read as race verbs are audited."""
    return any(k in name.lower() for k in
               ("race", "probabilit", "abilit", "topk", "top_k", "rank",
                "jacobian", "polish", "covariance", "nodes", "grammar"))


# winning.ratings verbs in the browser port (docs/js/winning/ratings.mjs and
# factor_ratings.mjs),
# held to the python reference by js/ratings/test_parity.mjs on vectors
# from js/ratings/gen_test_vectors.py, not by parity/gen_vectors.py (#1098).
# R and Julia do not have them.
RATINGS_JS = {"updateRankingExact", "orderLoglik", "updateMarket", "walkForward",
              "orderFromPositions", "orderFromPerformance", "orderFromTimes",
              "positionsFromOrder",
              # factor_ratings.mjs (slice C)
              "fitDesignRatings", "designSe", "designLoglik", "designObjective",
              "fitFactorRatings", "factorSe", "factorLoglik", "factorAbilities",
              "predictFactor", "covariateContrastReport", "sweepOffsetRidge",
              # tuning.mjs (slice D1b)
              "select", "selectGrid", "requireLive"}


def test_port_race_exports_are_all_declared():
    r_exports = set(re.findall(r"^export\((\w+)\)", R_NS, re.M))
    js_exports = set(re.findall(r"export function (\w+)", JS_SRC))
    known_py = set(SURFACE)
    r_undeclared = sorted(
        n for n in r_exports
        if _race_like(n) and n not in known_py and n not in PORT_ONLY["R"])
    js_undeclared = sorted(
        n for n in js_exports
        if _race_like(n) and n not in {_camel(v) for v in known_py}
        and n not in {_camel(v) for v in PORT_ONLY["R"]}
        and n not in PORT_ONLY["js"] and n not in RATINGS_JS)
    assert not r_undeclared, (
        "R exports race verbs with no declared status:\n  "
        + "\n  ".join(r_undeclared))
    assert not js_undeclared, (
        "the browser exports race verbs with no declared status:\n  "
        + "\n  ".join(js_undeclared))


def test_the_deployed_factor_race_copy_matches_its_source():
    """docs/assets/js/factor_race.mjs is what three doc pages actually
    load, and it is a COPY of js/factor/factor_race.mjs. It had silently
    missed the loading gauge fix (#139) and would have missed the tail fix
    (#182) the same way. Byte-identical or it is not a copy."""
    src = (ROOT / "js/factor/factor_race.mjs").read_bytes()
    deployed = (ROOT / "docs/assets/js/factor_race.mjs").read_bytes()
    assert src == deployed, (
        "docs/assets/js/factor_race.mjs has drifted from "
        "js/factor/factor_race.mjs; copy the source over it")

def test_every_browser_options_api_validates_its_options():
    """#186 guarded two entry points of twenty, and the reviewer walked
    into the rest within a day: rankProbabilities swallowed V and returned
    the independent rank matrix (#199), locScaleFromTopkPair swallowed V
    and reported converged where python raises (#200). Any export taking
    an options object must call checkOpts, and with its OWN allowlist."""
    offenders = []
    for path in sorted((ROOT / "docs/js/winning").glob("*.mjs")):
        text = path.read_text()
        for m in re.finditer(r"export function (\w+)\([^)]*opts\s*=\s*\{\}\s*\)\s*\{",
                             text):
            body = text[m.end():m.end() + 600]
            if "checkOpts(opts," not in body:
                offenders.append(f"{path.name}::{m.group(1)}")
    assert not offenders, (
        "browser exports taking an options object without validating it -- "
        "an object swallows a key nobody reads:\n  " + "\n  ".join(offenders))


def test_browser_and_standalone_options_are_all_checked():
    """An inline-destructured options object -- `fn(x, { loc, scale } = {})`
    -- skips checkOpts by construction, and the audit above only matched a
    parameter literally named `opts = {}`. skewNormalDensity({sacle})
    and dividendImpliedAbility({unti}) priced the defaults silently
    (#561). The standalone engine is a browser options API too (#559)."""
    offenders = []
    paths = sorted((ROOT / "docs/js/winning").glob("*.mjs")) + [
        ROOT / "js/factor/factor_race.mjs"]
    for path in paths:
        text = path.read_text()
        for m in re.finditer(r"export function (\w+)\(([^)]*)\)\s*\{", text):
            if re.search(r"\{[^}]*\}\s*=\s*\{\}", m.group(2)):
                offenders.append(f"{path.name}::{m.group(1)}")
            elif re.search(r"\bopts\s*=\s*\{\}", m.group(2)):
                body = text[m.end():m.end() + 400]
                if "checkOpts(opts," not in body:
                    offenders.append(f"{path.name}::{m.group(1)} (no checkOpts)")
    assert not offenders, (
        "browser exports whose options object is not validated:\n  "
        + "\n  ".join(offenders))


# helpers whose trailing destructured object is not a public options API
# (asFiniteVector is a boundary helper), or that sit outside the classic
# sweep of #561 and are tracked there (concentrationMatrix)
INLINE_DESTRUCTURE_OK = {"asFiniteVector", "concentrationMatrix"}


def test_no_browser_export_destructures_its_options_inline():
    """`f(x, { loc, scale } = {})` swallows a misspelt key exactly as an
    unchecked `opts` does, and the audit above only sees `opts = {}`: a
    `sacle` typo priced scale 1 and `unti` returned 10x abilities (#561)."""
    offenders = []
    for path in sorted((ROOT / "docs/js/winning").glob("*.mjs")):
        for m in re.finditer(r"export function (\w+)\(([^)]*)\)", path.read_text()):
            if re.search(r"\}\s*=\s*\{\}", m.group(2)) and m.group(1) not in INLINE_DESTRUCTURE_OK:
                offenders.append(f"{path.name}::{m.group(1)}")
    assert not offenders, "destructure into `opts = {}` and checkOpts it:\n  " + "\n  ".join(offenders)


def test_browser_allowlists_are_per_function():
    """A shared union is what let each API take the other's options."""
    names = set()
    for path in (ROOT / "docs/js/winning").glob("*.mjs"):
        names |= set(re.findall(r"const (\w+_OPTS) = new Set\(", path.read_text()))
    assert len(names) >= 18, f"only {len(names)} allowlists for 20 entry points: {sorted(names)}"
    assert "KNOWN_OPTS" not in names, "the shared union is back"


# a function may legitimately forward its whole options object to another;
# declared rather than guessed, because "the body mentions opts somewhere"
# would also have excused the bug this test exists for -- abilitiesFromRace
# forwards opts on its structure branch, and targetFloor still vanished
# on every other path (#226)
# A wrapper that hands `opts` straight to another API, mapped to the API
# it hands it to. The wrapper reads nothing itself, so exempting it from
# the audits below leaves its public signature unguarded in BOTH
# directions -- dropping a supported key from the wrapper's own allowlist
# would turn `bottomKProbabilities(mu, k, {D})` into `unknown option 'D'`
# while every source audit still passed (#237). Naming the callee instead
# turns the exemption into a checkable claim: the two allowlists must
# agree, because whatever one accepts the other has to.
# bottomKProbabilities left this table when it stopped forwarding: it now
# integrates the bottom tail directly (#365) and reads its own options,
# so the direct audits above cover it instead of this exemption.
FORWARDS_OPTS = {
    "topk.mjs::locScaleFromWinAndSecond": "topk.mjs::locScaleFromTopkPair",
}

# keys read only on a branch that forwards, and meaningless on the rest
FORWARD_ONLY_KEYS = {
    "races.mjs::abilitiesFromRace": {"qa", "qf"},   # the structure dispatch
}


def _balanced(text, open_at):
    """Index of the brace closing the one at open_at."""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced braces")


def _split_top_level(text):
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _public_keys_read(body, var="opts"):
    """The PUBLIC keys a function body reads off `var`.

    Destructuring renames freely -- `const { mu0: mu0In = null } = opts`
    reads the public key `mu0` into a local called `mu0In` -- so the key
    is what stands to the LEFT of the colon. Searching the body for the
    allowlisted string instead finds the local name and calls it read,
    which is how #207 passed this very test.
    """
    keys = set()
    for m in re.finditer(r"\{", body):
        close = _balanced(body, m.start())
        if not re.match(rf"\s*=\s*{var}\b", body[close + 1:close + 40]):
            continue
        for part in _split_top_level(body[m.start() + 1:close]):
            part = part.strip()
            if not part or part.startswith("..."):
                continue
            key = part.split(":")[0].split("=")[0].strip()
            if key:
                keys.add(key)
    keys |= set(re.findall(rf"{var}\.(\w+)", body))
    keys |= set(re.findall(rf'{var}\[\s*"(\w+)"\s*\]', body))
    return keys


def _guarded_browser_apis():
    """(key, allowlisted keys, public keys read) per guarded browser API."""
    out = []
    for path in sorted((ROOT / "docs/js/winning").glob("*.mjs")):
        text = path.read_text()
        allow = {
            m.group(1): set(re.findall(r'"(\w+)"', m.group(2)))
            for m in re.finditer(
                r"const (\w+_OPTS) = new Set\(\[(.*?)\]\)", text, re.S)
        }
        for m in re.finditer(
                r"export function (\w+)\([^)]*opts\s*=\s*\{\}\s*\)\s*\{", text):
            fn, start = m.group(1), m.end()
            end = text.find("\n}\n", start)
            body = text[start:end if end > 0 else len(text)]
            used = re.search(r"checkOpts\(opts,\s*(\w+)", body)
            if not used or used.group(1) not in allow:
                continue
            out.append((f"{path.name}::{fn}",
                        allow[used.group(1)], _public_keys_read(body)))
    return out


def test_the_browser_option_sweep_is_not_vacuous():
    """A sweep that finds nothing passes every assertion below it."""
    found = _guarded_browser_apis()
    assert len(found) >= 18, f"only {len(found)} guarded browser APIs found"
    names = {k.split("::")[1] for k, _a, _r in found}
    for expected in ("raceProbabilities", "abilitiesFromRace", "polishRace",
                     "topKProbabilities", "rankProbabilities"):
        assert expected in names, f"{expected} is guarded but was not swept"


def test_every_allowlisted_browser_option_is_actually_read():
    """An allowlist derived from python's signature rather than from what
    the function reads is worse than no allowlist: the key passes
    validation and is silently discarded, which is the exact failure the
    guard exists to prevent. `targetFloor` and `returnInfo` were
    advertised by abilitiesFromRace and read by nothing (#226).

    This is a relationship between two things in the same file, which is
    what source inspection is good for -- unlike behaviour, which needs
    parity/check_js_api.mjs.
    """
    offenders = []
    for key, allow, read in _guarded_browser_apis():
        if key in FORWARDS_OPTS:
            continue
        exempt = FORWARD_ONLY_KEYS.get(key, set())
        for k in sorted(allow - read - exempt):
            offenders.append(f"{key} advertises '{k}'")
    assert not offenders, (
        "browser options accepted by an allowlist but read by nothing -- "
        "they pass validation and vanish:\n  " + "\n  ".join(offenders))


def test_every_browser_option_read_is_allowlisted():
    """The other direction, and the one that refuses valid callers.

    #204 put the DESTRUCTURED LOCAL name in polishRace's allowlist, so
    `polishRace({mu0: ...})` -- supported since the function was written
    -- threw `unknown option 'mu0'`, while `mu0In` was accepted and
    ignored. Nothing caught it: the test above searched the body for the
    string `mu0In` and found the local, and no behavioural check made
    either call (#207).
    """
    offenders = []
    for key, allow, read in _guarded_browser_apis():
        for k in sorted(read - allow):
            offenders.append(f"{key} reads '{k}'")
    assert not offenders, (
        "browser options the function reads but its allowlist rejects -- "
        "a supported call now throws:\n  " + "\n  ".join(offenders))


def test_the_forwarding_exemptions_are_real():
    """A declared exemption must still forward; otherwise it is a way to
    hide the bug above."""
    for key, callee in FORWARDS_OPTS.items():
        fname, fn = key.split("::")
        _cfile, cfn = callee.split("::")
        text = (ROOT / "docs/js/winning" / fname).read_text()
        i = text.index(f"export function {fn}(")
        body = text[i:text.find("\n}\n", i)]
        assert "opts)" in body or "...opts" in body, (
            f"{key} is exempted as a forwarder but no longer forwards")
        assert f"{cfn}(" in body, (
            f"{key} is declared to forward to {cfn}, which it never calls")


def test_a_forwarder_and_its_callee_allow_the_same_options():
    """The half #237 found missing.

    A forwarder reads nothing off `opts`, so the audits above have
    nothing to compare its allowlist against and skipped it entirely.
    That left the rejected-valid-key direction unguarded exactly where
    two option lists can drift apart: removing "D" from
    BOTTOM_K_PROBABILITIES_OPTS made `bottomKProbabilities(mu, k, {D})`
    throw `unknown option 'D'` while all three source audits passed.

    The wrapper validates first and then hands `opts` on, so its list has
    to name everything the callee accepts -- a key the callee supports and
    the wrapper omits is refused before it ever arrives, and a key the
    wrapper allows and the callee does not is refused one call later with
    a message naming the wrong function.
    """
    allow = {k: a for k, a, _r in _guarded_browser_apis()}
    for key, callee in FORWARDS_OPTS.items():
        assert key in allow, f"{key} is declared a forwarder but not guarded"
        assert callee in allow, f"{callee} is a declared callee but not guarded"
        missing = sorted(allow[callee] - allow[key])
        extra = sorted(allow[key] - allow[callee])
        assert not missing, (
            f"{key} forwards to {callee}, which accepts "
            f"{', '.join(missing)} -- the wrapper refuses them first")
        assert not extra, (
            f"{key} accepts {', '.join(extra)} but {callee}, which it "
            f"forwards to, rejects them")


# Optional tail attributes of a callable base (#511 follow-up), by port:
# python name -> (R status, browser status, reason for any gap). They are
# not keywords, so the option audit above cannot see them.
BASE_TAIL_ATTRIBUTES = {
    "cdf": (GAP, PRESENT,
            "python and browser only: R's callable bases keep 1 - S for the "
            "lower tail (the named bases there reflect, as everywhere)"),
    "log_cdf": (GAP, PRESENT, "as cdf"),
    "log_sf": (GAP, PRESENT,
               "R reads log_sf only from its named bases; a callable's is "
               "python and browser only"),
}


@pytest.mark.parametrize("attr", sorted(BASE_TAIL_ATTRIBUTES))
def test_callable_base_tail_attributes_are_declared(attr):
    r_status, js_status, reason = BASE_TAIL_ATTRIBUTES[attr]
    races_src = (ROOT / "winning/factor/races.py").read_text()
    assert f'"{attr}"' in races_src, f"python no longer reads base.{attr}"
    if js_status == PRESENT:
        assert re.search(rf"\bfn\.{_camel(attr)}\b|\"{_camel(attr)}\"",
                         JS_SRC), f"the browser does not read base.{_camel(attr)}"
    assert r_status == GAP and reason
