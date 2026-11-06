# Top-k nodes: plan

Working title: *Top-k Nodes for Structured Gaussian Bayes Nets* (user's working name:
"Top-K Gaussian Networks"). Follow-up to papers/win_nodes, which is the k = 1 case.
Prose follows ~/github/style/analysis/style_dossier.md, hard rules first.

## The object

For jointly Gaussian X = (X_1..X_n), the top-k node is S = the set of indices of the k
largest values. Queries and evidence:

| | quantity | factor parents | chain parents |
|---|---|---|---|
| Q1 | membership q_i = P(i in S) | count DP + leave-one-out deconvolution, O(nkLQ) (package `top_k_probabilities`) | counted forward-backward, O(nkL^3) (`chain_topk.py`) |
| Q2 | law of the k-th largest, P(X_(k) <= u) = P(N(u) <= k-1) | count DP, O(nkLQ) per threshold | counted forward pass, O(nkL^2) per threshold (`chain_kth_cdf`) |
| Q3 | rank marginals P(i has rank r) = q^(r)_i - q^(r-1)_i | from Q1 at k = r, r-1 | same |
| Q4 | derivative dq/dm | tie density with exactly k-1 others above; Laplacian | out of scope (state as future work) |
| E1 | likelihood of an observed top-k SET A | E_z sum_{i in A} int f_i prod_{A\i}(1-F) prod_{not A} F dx, O(nLQ) | out of scope unless cheap |
| E2 | likelihood of an observed ORDERED prefix i_1 > ... > i_k | nested lattice integral, O((n+k)LQ) per observation | out of scope |

## Results to state and prove

R1. Membership formula (conditional independence given z; count of others above x).
R2. Jacobian: J_ij = -E_z int f_i f_j P(N_{-ij}(x) = k-1) dx (j != i); J symmetric, zero
    row sums, positive semidefinite, because q = grad_m E[sum of the k largest] and that
    expectation is convex in m (sum of top k is convex; expectation preserves it).
R3. Identities: sum_i q_i = k; q^(1) = win probabilities; q^(n) = 1; q^(k) increasing in k;
    the rank-marginal matrix R[i, r] is doubly stochastic.
R4. Order-statistic law from the same count distribution; sum_r E[X_(r)] = sum_i m_i.
R5. Set likelihood E1 and ordered likelihood E2; consistency: sum over all k-sets = 1,
    sum over sets containing i = q_i, sum over orderings of A = P(S = A).
R6. Chain: Markov property splits the count at X_t into independent left and right counts;
    membership is their convolution; k = 1 recovers the chain argmax.
R7. Multiple-play Thompson sampling (Komiyama et al. 2015) shows arm i with probability
    q_i: the top-k node gives slate propensities.
R8. CENTRAL RESULT: linear on both sides (user, 2026-11-06). Input side: m = A theta + b
    (linear Gaussian parents). Output side: evidence is a linear functional of rank
    indicators, i.e. a prize schedule c (c_r paid for rank r; "100 if wins, 20 if places"
    is c = (120, 20, 0, ...)). Expected prizes pi_i(m) = sum_r c_r P(rank_i = r).
    (a) pi = grad Phi_c, Phi_c(m) = E[sum_r c_r X_(r)] (generalized Williams-Daly-Zachary
        surplus; Mueller et al. 2019 for the win case).
    (b) c nonincreasing => Phi_c convex for ANY noise law and dependence (rearrangement:
        sum_r c_r x_(r) = max over permutations of linear functions).
    (c) Hessian J_c = sum_k (c_k - c_{k+1}) J^(k): nonnegative sum of top-k Laplacians;
        Gaussian => all tie densities > 0 => strictly convex on contrasts.
    (d) Calibration to observed expected prizes t: min Phi_c(m) - t'm, convex; with
        m = A theta across many contests, sum_races [Phi(A theta) - t'A theta] convex in
        theta, Hessian A'JA by JVPs; Gaussian prior keeps convexity.
    (e) Gumbel i.i.d. + win schedule: Phi = logsumexp + gamma -> multinomial logistic
        regression. Gaussian top-k is the probit analogue for any schedule. Phi* is a
        generalized entropy (exponential-family-style duality).
    (f) Range of grad Phi_c = interior of the permutohedron of c: feasibility test
        sum t = sum c plus majorization.
    (g) Limit: separate schedules priced separately (win, place, show pools) overdetermine
        m; matching each needs extra parameters (per-runner scale); convexity may fail.
    (h) Soft evidence: noisy price as Gaussian likelihood on pi(m); score J_c' residual.
R9. Posteriors of factor form: cite win-nodes paper Section 4 (CRN, factor bandit).

## Invariants and checks (all scripted, seeded, results.json with commit hash)

C1  sum q = k (factor and chain), reported, never renormalized.
C2  k = 1 equals the win probabilities: factor vs race_probabilities; chain vs chain_argmax.
C3  k = n gives ones; k = n-1 gives 1 - P(i is the minimum).
C4  q^(k) increasing in k; rank marginals >= 0; rank matrix rows and columns sum to 1.
C5  Exchangeable components: q_i = k/n. Reflection X -> -X maps top-k to bottom-k.
C6  Translation m -> m + c1 and joint scaling (m, sd) -> (a m, a sd) leave q unchanged.
C7  Factor centering B -> PB leaves q unchanged; rotation changes it by quadrature error only.
C8  Small closed forms: n = 2; independent equal-variance case against a high-order 1-D
    quadrature reference; n = 3 via bivariate orthants.
C9  Monte Carlo agreement within ~3 standard errors: factor ranks 0..3, chains AR(1) at
    phi in {0, 0.5, 0.9}, random walk, an inhomogeneous chain.
C10 Jacobian: symmetric, zero row sums, PSD; finite differences; equals the Hessian of
    E[sum of top k] by finite differences of an independently computed E[sum of top k].
C11 k-th order statistic cdf: monotone, limits 0 and 1, k = 1 equals max-CDF, k = n equals
    min-CDF; Monte Carlo; sum_r E[X_(r)] = sum m.
C12 Set likelihood: sums to 1 over all subsets (small n); marginals equal q; Monte Carlo
    frequencies; score by finite differences.
C13 Ordered prefix: orderings of A sum to P(S = A); agrees with package ordered_probabilities
    for k <= 3.
C14 Lattice convergence: L doubling shows second order; window sensitivity.
C17 Prize schedules: grad Phi_c = expected prizes (FD of independently computed Phi_c);
    Hessian = sum_k (c_k - c_{k+1}) J^(k) (FD); gradient monotone along random segments;
    Phi_c convex for c nonincreasing and NOT for an increasing c (counterexample);
    calibration recovers m (up to translation) from several starts, factor and chain;
    Gumbel + win schedule reproduces softmax/logsumexp; targets outside the permutohedron
    are rejected; multi-contest m = A theta fit recovers theta.
C16 Linear functionals: gradient = sum_k w_k J^(k) by finite differences; Phi convex
    (gradient monotone along random segments, Hessian PSD); calibration recovers true m
    up to translation from synthetic win+place(+show) prices, from several starts; the
    win-only case matches the package's win calibration.
C15 Independent implementation: own numpy factor top-k vs the package.

## Applications (user, 2026-11-06: no horses, no tennis; new examples, post-processing)

A1  Slate propensities for multiple-play Thompson sampling on a correlated factor bandit:
    computed q vs MP-TS frequencies; marginal approximations' error.
A2  Points-based leaderboards (factor + prize schedule, R8): tasks award points by rank
    (e.g. 10/5/2), averaged over seeds; each task evaluates a subset of models; models of
    one family share a factor. Average points = expected prizes; recover skills theta
    (m_task = A_task theta) by the convex program across all tasks. Compare win-only
    vs points schedule under price noise; several starts.
A3  Coincident-peak demand charges (chain): tariffs bill load in the season's k highest-
    demand intervals (UK Triads, ERCOT 4CP motivate; stylized here). From an AR/Kalman
    forecast posterior of daily peak demand, P(day t is a charging day) by chain top-k;
    expected saving from curtailing day t = rate x kW x q_t (linear functional).
A4  Top-m selection stopping on a CRN posterior using the set likelihood E1 (optional).

## Order of work

1. research/topk/: own factor implementation (Q1, Q2, E1, E2) + checks C1-C15 -> results.json.
2. Applications A1-A3 scripts.
3. papers/topk_nodes/paper.tex, then PDF, then review against the style dossier.
