# Findings — Neyman-optimal drift-aware client sampling

**Verdict: MIXED.** The variance-reduction *mechanism* the idea proposes is real
and matches Neyman theory quantitatively, but it does **not** translate into the
predicted rounds-to-target advantage with the deployable EMA drift estimate on
this fast-converging convex toy. A clean, honest, partly-negative result.

## Setup (identical across all three arms)

- softmax (multinomial logistic) regression, d=30, 10 classes, ill-conditioned
  anisotropic Gaussian blobs (cond ~ 30).
- K=100 clients, C=0.1 => m=10 sampled per round, E=5, B=10, lr=0.5.
- **Heterogeneous-drift non-IID regime:** equal client sizes (pathological
  2-shards/client partition), but class amplitudes spread geometrically
  (class_amp=20) so clients holding "loud" classes drift far more than clients
  holding "quiet" ones. This is the regime where the Neyman premise bites: drift
  is heterogeneous while **size carries no drift signal**, so size-proportional
  is approximately uniform and only the drift factor can separate clients. IID
  is the homogeneous-drift control.
- All arms share data, partition, shared init (W=0), and lr; they differ **only**
  in inclusion probabilities p_k and the HT weights 1/p_k. All are exactly
  unbiased for the same target vbar (Horvitz-Thompson estimator), so any
  difference is pure variance. The fixed-size systematic pps sampler was verified
  to hit target marginals to <0.006 and produce exactly m=10 clients every draw.

## Measured stdout (8 seeds, seed 0; runtime ~7 s on CPU)

```
==========================================================================================
Neyman-optimal drift-aware client sampling vs uniform & size-proportional
softmax regression | d=30 classes=10 K=100 C=0.1 m=10 E=5 B=10 lr=0.5 cond~30 class_amp=20
all arms share data/partition/init/lr; ONLY the sampling design differs; unbiased HT aggregation
==========================================================================================
(A) PRIMARY mechanism test -- HT estimator MSE  E||vbar_hat - vbar||^2
    (Monte-Carlo, 800 trials at a fixed warmed-up W; oracle drift; lower = better)
    partition   drift cv      uniform    size-prop       neyman  neyman/uniform
    noniid         0.564   1.2596e-01   1.2009e-01   8.9401e-02             71%
    iid            0.290   3.2033e-02   3.1598e-02   2.8299e-02             88%
------------------------------------------------------------------------------------------
(B) DOWNSTREAM test -- median rounds to 93% test acc over 8 seeds (EMA drift, real method)
    partition      uniform   size-prop      neyman    neyman vs best-other
    noniid             4.0         4.0         5.0      -1.0 rounds (-25%)
    iid                1.5         1.0         1.0       +0.0 rounds (+0%)
    per-seed rounds (U=uniform S=size-prop N=neyman):
      noniid   U=[3, 3, 4, 5, 4, 4, 5, 4]
      noniid   S=[4, 4, 3, 4, 4, 6, 4, 7]
      noniid   N=[4, 4, 4, 8, 4, 6, 8, 7]
      iid      U=[1, 2, 2, 2, 2, 1, 1, 1]
      iid      S=[2, 2, 1, 1, 1, 1, 2, 1]
      iid      N=[2, 2, 1, 1, 1, 1, 2, 1]
------------------------------------------------------------------------------------------
(C) non-IID test cross-entropy by round (mean over seeds; lower = better)
    -- DEPLOYABLE EMA drift (the real method):
    r    1 r    2 r    3 r    4 r    5 r    6 r    7 r    8
    uniform    2.533  0.867  0.456  0.278  0.160  0.120  0.091  0.071
    size-prop  2.702  1.077  0.689  0.352  0.198  0.137  0.095  0.065
    neyman     2.702  1.569  0.993  0.490  0.267  0.262  0.208  0.090
    -- ORACLE drift (full d_k refresh each round; upper bound, diagnostic):
    r    1 r    2 r    3 r    4 r    5 r    6 r    7 r    8
    uniform    2.533  0.867  0.456  0.278  0.160  0.120  0.091  0.071
    size-prop  2.702  1.077  0.689  0.352  0.198  0.137  0.095  0.065
    neyman     4.020  1.203  0.594  0.305  0.168  0.109  0.084  0.063
------------------------------------------------------------------------------------------
VERDICT: MIXED -- Neyman achieves the predicted VARIANCE reduction (non-IID MSE 26% below best-other) but it does not surface downstream: rounds-to-target 5.0 vs 4.0, and not even oracle drift produces a clean loss-curve lead.
==========================================================================================
total runtime: 7.38s
```

## What held (the mechanism)

- **(A) Neyman minimizes the HT-estimator variance, exactly as derived.** On
  non-IID it cuts MSE to **71% of uniform** and **74% of size-proportional**
  (26% reduction). The reduction **shrinks toward parity on IID** (88% of
  uniform) as the drift coefficient-of-variation drops from 0.564 to 0.290 --
  the qualitative scaling the Neyman theorem predicts.
- **Size-proportional ~ uniform here** (1.20e-1 vs 1.26e-1), confirming that
  when client sizes are equal, size-proportional adds essentially nothing and
  the *only* useful signal is the drift factor Neyman supplies.

## What failed (the downstream claim)

- **(B) The predicted rounds-to-target win did not materialize** -- Neyman's
  median is 5.0 rounds vs 4.0 for both baselines on non-IID (it was *worse*),
  and IID is a 3-way tie at ~1 round. The testable prediction ("strictly fewer
  rounds than both") is **not supported**.
- **(C) The loss trajectory explains why.** With the *deployable EMA* estimate,
  Neyman is the worst arm in early rounds (r2 1.569 vs uniform 0.867): at t=0
  all d_k=1, and rarely-sampled clients carry stale d_k, so the marginals are
  mis-allocated precisely in the first rounds that decide a 4-round race. Even
  with *oracle* drift, Neyman starts behind at round 1 (4.020, because at W=0 the
  oracle pass over-weights a few clients) and only overtakes uniform from round
  ~6 (0.109 vs 0.120) -- too late for a 93% target hit at round 4.

## Honest interpretation

1. **The estimation-theory claim is correct; the deployment claim is not -- in
   this regime.** Minimum-variance Neyman allocation provably and measurably
   reduces server-step variance. But "less variance per round" only buys "fewer
   rounds" when (a) the horizon is long enough for a per-round constant-factor
   variance cut to compound, and (b) the drift estimate is accurate when it
   matters. A convex toy that converges in 4 rounds violates both: no horizon to
   compound over, and the EMA never warms up.
2. **The cold-start penalty is intrinsic, not a bug.** Any drift-aware sampler
   that learns d_k only by sampling faces an explore/exploit problem in the first
   few rounds. On short horizons the exploration cost exceeds the variance
   benefit. The fix (uniform warm-up, optimistic init, or a cheap server-side
   drift proxy) is itself a research question.
3. **Size-proportional is a red herring when sizes are equal.** The idea framed
   size-proportional as the suboptimal baseline to beat; here it is
   indistinguishable from uniform, and a separate probe (heavy power-law sizes)
   showed the *opposite* failure mode -- when one client holds most of the data,
   size-proportional is near-optimal and Neyman's drift factor only adds noise
   (size-prop MSE 3.6e-5 vs Neyman 35). Neyman's regime of advantage is narrow:
   heterogeneous *drift* that is *not* explained by size.

## Caveats / threats to validity

- Convex softmax proxy, not the paper's non-convex nets; non-convex landscapes
  with longer horizons (where variance compounds over hundreds of rounds) are
  exactly where a per-round variance cut is most likely to pay off -- untested
  here and the most promising follow-up.
- Drift magnitude ||v_k|| is used as a proxy for ||v_k - vbar||; the centering
  term is absorbed by renormalization but is not exact.
- Rounds-to-target is a coarse, discrete metric; the variance diagnostic (A) is
  the high-resolution mechanism test and is the trustworthy positive signal.
- 8 seeds is small; the per-seed rounds overlap heavily, so the non-IID rounds
  gap is within noise but the *direction* (Neyman not better) is robust.

**Bottom line:** the math is right and the variance falls as predicted, but on a
short-horizon convex toy with a learned drift estimate the variance reduction
does not convert into a communication-round saving. Reporting this honestly: the
mechanism is validated, the headline downstream prediction is **refuted in this
regime**.

## Adversarial verification

Independent skeptical re-run and audit (verifier, 2026-06-26). Verdict upheld: **MIXED, confirmed.**

**Reproduction — exact.** A fresh run of `prototype.py` reproduced every reported
number to the printed precision: non-IID MSE U/S/N = 1.2596e-01 / 1.2009e-01 /
8.9401e-02 (neyman = 71% of uniform, 74% of best-other); rounds-to-target 4.0 /
4.0 / 5.0; IID 1.5 / 1.0 / 1.0; and all (C) trajectory rows. drift cv 0.564 (non-IID)
/ 0.290 (IID). Runtime ~7 s.

**Fairness audit — passes.**
- *Baseline canonical.* The uniform arm is the paper's default C=0.1
  uniform-without-replacement selection, written as an unbiased HT estimator so all
  three arms target the same `vbar`. The partition is built once before any sampler,
  so data/partition/init (W=0)/LR/E/B are identical across arms.
- *Unbiasedness verified independently.* A 20k-trial Monte-Carlo probe at the
  warmed-up W gave relative bias ||E[vhat]-vbar||/||vbar|| of 0.0041 (uniform),
  0.0048 (size-prop), 0.0023 (neyman) — all at MC-noise level — and mean |S| = 10.000
  for all three. So differences are pure variance, not bias, as the derivation claims.
- *No test-set leakage.* Training/sampling never touch Xte; rerunning rounds-to-target
  on a freshly drawn independent test set preserved the winner ordering exactly
  (U=4.0, S=4.0, N=5.0). No metric gaming.
- *Diagnostic disclosure is honest.* (A) uses oracle drift to isolate the design's
  intrinsic variance; (B)/(C-EMA) use the deployable EMA. Both are clearly labeled in
  the code and report.

**Robustness probes (verifier-added).**
- *Variance win is not warmup-dependent.* Sweeping warmup rounds {0,1,3,6,10}, neyman
  stayed below best-other at every point (42%, 40%, 74%, 71%, 74%) and the gain tracked
  drift cv — the Neyman-theorem scaling. An analytic Poisson-surrogate check at the
  oracle centered a_k gave neyman*/uniform = 86%, consistent with (slightly looser than)
  the fixed-size MC result.
- *Downstream loss is not a 0.93 knife-edge.* Sweeping the target {0.90,…,0.95} over 16
  seeds, neyman was the worst arm in both median and mean at every threshold (e.g. at
  0.93: U mean 4.50, S 4.12, N 5.31). The "no rounds win" finding is robust to threshold
  and to doubling the seed count.

**Claim-vs-measurement.** The variance-minimization claim and its IID-parity / drift-CV
scaling are fully borne out. The downstream "strictly fewer rounds than both uniform and
size-proportional on heterogeneous non-IID" claim is contradicted by the measurement —
neyman is consistently slower here, driven by the EMA cold-start the report identifies.
The author's MIXED verdict and the honest "downstream prediction refuted in this regime"
framing match the evidence exactly; nothing is cherry-picked or overstated. confirmed = true.
