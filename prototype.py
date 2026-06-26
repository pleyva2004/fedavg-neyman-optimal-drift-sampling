"""
prototype.py -- Neyman-optimal drift-aware client sampling for FedAvg.

SELF-CONTAINED, deterministic mini-study. Embeds a numpy FedAvg toy adapted
from the parent baseline harness (sandbox/toy_fedavg.py) and compares THREE
partial-participation client-sampling designs on IDENTICAL data, partition,
shared init, learning rate, and local-update logic. The arms differ ONLY in
which clients get sampled each round and in the (unbiased) Horvitz-Thompson
weights used to combine their updates:

  ARM 1  UNIFORM      uniform-without-replacement select m of K; HT weights
                      with equal marginals p_k = m/K  (the paper's default,
                      written as an HT estimator so it is exactly unbiased for
                      the same target vbar as the others).
  ARM 2  SIZE-PROP    inclusion marginals p_k proportional to n_k (size-
                      proportional sampling -- the EXCLUDED proposal that fixes
                      only unbiasedness, never the variance-optimal marginals).
  ARM 3  NEYMAN       inclusion marginals p_k proportional to n_k * d_k, where
                      d_k is a server-side EMA estimate of the client's update
                      norm ||w_k - w_t|| (drift magnitude), refreshed only when
                      k is sampled. This is the variance-optimal (Neyman)
                      allocation for the HT aggregate.

ALL THREE form the SAME unbiased Horvitz-Thompson aggregate of the SAME target
   vbar = sum_k (n_k / n) v_k ,   v_k = w_k - w_t  (the client delta).
so the comparison isolates ESTIMATOR VARIANCE, not bias.

REGIME. The variance gain of Neyman over uniform/size-proportional is, by the
Neyman theorem, proportional to the heterogeneity of the per-client drift
masses a_k = (n_k/n)||v_k - vbar||. To make a_k heterogeneous in a way that
SIZE does NOT already capture (otherwise size-proportional is itself near-
optimal and there is nothing to add), we use EQUAL client sizes but classes of
very different amplitude: clients holding "loud" classes produce large updates,
clients holding "quiet" classes produce small ones. Drift then varies a lot
while size carries no drift signal -- exactly the gap the idea attacks. We also
report the BALANCED-IID control where all d_k are near-equal and the three
designs should coincide.

METRICS (measure()):
  (A) PRIMARY mechanism test -- per-round HORVITZ-THOMPSON ESTIMATOR MSE
      E||vbar_hat - vbar||^2 estimated by Monte-Carlo at a fixed warmed-up W.
      This is the quantity Neyman minimizes; high resolution, no round-rounding.
  (B) DOWNSTREAM test -- median communication rounds to TARGET_ACC over seeds,
      using the EMA drift estimate (the real, deployable method), not an oracle.
"""
import time
import numpy as np

# ----------------------------- reproducibility -----------------------------
SEED = 0
np.random.seed(SEED)
np.seterr(over="ignore", divide="ignore", invalid="ignore")

# ------------------------------ configuration ------------------------------
D = 30              # feature dimension
NUM_CLASSES = 10    # 10 Gaussian blobs (digit-like)
N_TRAIN = 6000      # total training examples (n)
N_TEST = 2000       # total test examples
K = 100             # number of clients
C = 0.1             # fraction of clients sampled per round
LR = 0.5            # local SGD learning rate (fixed across ALL arms)
COND = 30.0         # feature-scale spread (ill-conditioning)
CLASS_AMP = 20.0    # per-class amplitude spread -> heterogeneous client drift
TARGET_ACC = 0.93   # target test accuracy
MAX_ROUNDS = 400    # cap on communication rounds
E_LOCAL = 5         # local epochs (FedAvg, fixed across arms)
B_LOCAL = 10        # local minibatch size (fixed across arms)
N_SEEDS = 8         # seeds for median rounds-to-target
MC_TRIALS = 800     # Monte-Carlo trials for the variance diagnostic
EMA_BETA = 0.5      # EMA mixing for drift estimate d_k
P_MIN = 0.2         # floor on (renormalized) inclusion weight, in units of m/K

N_BAR = N_TRAIN / K  # expected examples per client (= 60)


# --------------------------- synthetic data (blobs) ------------------------
def make_dataset(seed, class_amp):
    """Anisotropic ILL-CONDITIONED Gaussian blobs. With class_amp > 1 the class
    centers have geometrically spread amplitudes, so different classes (hence
    different clients under the non-IID partition) drift by very different
    magnitudes. class_amp == 1 recovers the homogeneous-drift control."""
    rng = np.random.default_rng(seed)
    scales = np.geomspace(1.0, 1.0 / COND, D)
    amp = np.geomspace(1.0, class_amp, NUM_CLASSES)
    centers = rng.normal(0.0, 1.0, size=(NUM_CLASSES, D)) * scales * amp[:, None]

    def draw(n):
        y = rng.integers(0, NUM_CLASSES, size=n)
        X = centers[y] + rng.normal(0.0, 1.0, size=(n, D)) * scales
        return X.astype(np.float64), y.astype(np.int64)

    Xtr, ytr = draw(N_TRAIN)
    Xte, yte = draw(N_TEST)
    return Xtr, ytr, Xte, yte


# ------------------------------ model (softmax) ----------------------------
def softmax(z):
    z = np.clip(z, -60.0, 60.0)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def grad(W, Xb, yb):
    m = Xb.shape[0]
    P = softmax(Xb @ W)
    Y = np.zeros((m, NUM_CLASSES))
    Y[np.arange(m), yb] = 1.0
    return Xb.T @ (P - Y) / m


def accuracy(W, X, y):
    return float((np.argmax(X @ W, axis=1) == y).mean())


# ------------------------------ partitioning -------------------------------
def partition_iid(y, k, rng):
    return [s for s in np.array_split(rng.permutation(len(y)), k)]


def partition_noniid(y, k, rng):
    """Pathological non-IID (paper's recipe): sort by label, cut into 2k shards,
    2 shards/client => mostly 2 classes/client, near-equal SIZES."""
    order = np.argsort(y, kind="stable")
    shards = np.array_split(order, 2 * k)
    shard_ids = rng.permutation(2 * k)
    return [np.concatenate([shards[shard_ids[2 * c]], shards[shard_ids[2 * c + 1]]])
            for c in range(k)]


# ------------------------------ local client SGD ---------------------------
def client_update(W_global, Xk, yk, E, B, lr, rng):
    W = W_global.copy()
    nk = Xk.shape[0]
    bsz = nk if (B is None or B >= nk) else B
    for _ in range(E):
        perm = rng.permutation(nk)
        for start in range(0, nk, bsz):
            sel = perm[start:start + bsz]
            W -= lr * grad(W, Xk[sel], yk[sel])
    return W


# ===========================================================================
# Sampling designs. Each returns (S, p): S the sampled client set, p[k] the
# EXACT marginal inclusion probability of every client (sum_k p_k = m, fixed
# sample size) so the HT estimator is clean and the comparison is fair.
# ===========================================================================
def marginals_from_weights(w, m):
    """Map nonnegative desired weights w to proper inclusion marginals p with
    sum_k p_k = m and 0 < p_k <= 1, via iterative capping (clients whose scaled
    weight would exceed 1 are pinned at 1 and the rest renormalized)."""
    K = len(w)
    w = np.maximum(w, 1e-12).astype(np.float64)
    p = np.zeros(K)
    free = np.ones(K, dtype=bool)
    remaining = float(m)
    for _ in range(K):
        s = w[free].sum()
        if s <= 0:
            break
        scaled = remaining * w / s
        over = free & (scaled >= 1.0)
        if not over.any():
            p[free] = scaled[free]
            break
        p[over] = 1.0
        remaining -= over.sum()
        free &= ~over
        if remaining <= 1e-12 or not free.any():
            break
    return np.clip(p, 1e-12, 1.0)


def systematic_sample(p, rng):
    """Sample a SET with EXACT inclusion marginals p (sum=m integer) via
    systematic pps-without-replacement on a random permutation: m equally
    spaced points (spacing 1) over the cumulative-probability line; client i
    selected iff a point lands in (cum[i-1], cum[i]]. Gives fixed sample size m
    and Pr[k in S] = p_k exactly."""
    K = len(p)
    order = rng.permutation(K)
    cum = np.cumsum(p[order])
    m = int(round(cum[-1]))
    if m <= 0:
        return np.array([], dtype=int)
    start = rng.random()
    points = start + np.arange(m)
    lo = np.concatenate([[0.0], cum[:-1]])
    idx_p = np.searchsorted(cum, points, side="left")
    idx_p = np.clip(idx_p, 0, K - 1)
    sel = np.zeros(K, dtype=bool)
    sel[idx_p] = True
    return order[sel]


def sample_uniform(sizes, d, m, rng):
    p = np.full(len(sizes), m / len(sizes), dtype=np.float64)
    S = rng.choice(len(sizes), size=m, replace=False)
    return S, p


def sample_sizeprop(sizes, d, m, rng):
    p = marginals_from_weights(sizes.astype(np.float64), m)
    S = systematic_sample(p, rng)
    return S, p


def sample_neyman(sizes, d, m, rng):
    w = sizes.astype(np.float64) * np.maximum(d, 1e-12)
    floor = P_MIN * (m / len(sizes))
    p = marginals_from_weights(w, m)
    p = np.maximum(p, floor)
    p = marginals_from_weights(p, m)
    S = systematic_sample(p, rng)
    return S, p


SAMPLERS = {
    "uniform":   sample_uniform,
    "size-prop": sample_sizeprop,
    "neyman":    sample_neyman,
}


# ------------------------------ federated loop -----------------------------
def run_federated(Xtr, ytr, Xte, yte, client_idx, sampler, target, seed):
    """FedAvg with Horvitz-Thompson aggregation under a chosen sampling design.
    The neyman arm uses an EMA estimate d_k of ||w_k - W|| refreshed only when k
    is sampled (the real, deployable method -- NOT an oracle). Every arm forms

        vbar_hat = sum_{k in S} (n_k/n)/p_k * v_k ,   W <- W + vbar_hat   (HT).

    Returns first round with test acc >= target, else MAX_ROUNDS+1."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    K_ = len(client_idx)
    m = max(1, int(round(C * K_)))
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    n = sizes.sum()
    d = np.ones(K_)
    for t in range(1, MAX_ROUNDS + 1):
        S, p = sampler(sizes, d, m, rng)
        if len(S) == 0:
            continue
        vbar_hat = np.zeros_like(W)
        for k in S:
            Wk = client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                               E_LOCAL, B_LOCAL, LR, rng)
            v_k = Wk - W
            vbar_hat += (sizes[k] / n) / p[k] * v_k
            d[k] = (1 - EMA_BETA) * d[k] + EMA_BETA * float(np.linalg.norm(v_k))
        W = W + vbar_hat
        if accuracy(W, Xte, yte) >= target:
            return t
    return MAX_ROUNDS + 1


# ----------------------- variance diagnostic (mechanism) -------------------
def warmup_W(Xtr, ytr, client_idx, rounds, seed):
    """A few uniform rounds to reach a nontrivial W where drift is heterogeneous."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    m = max(1, int(round(C * len(client_idx))))
    for _ in range(rounds):
        S = rng.choice(len(client_idx), size=m, replace=False)
        mt = sizes[S].sum()
        Wn = np.zeros_like(W)
        for k in S:
            Wk = client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                               E_LOCAL, B_LOCAL, LR, rng)
            Wn += (sizes[k] / mt) * Wk
        W = Wn
    return W


def ht_variance(Xtr, ytr, client_idx, W, sampler, trials):
    """Monte-Carlo estimate of E||vbar_hat - vbar||^2 at fixed W. Uses the
    ORACLE drift d_k = ||v_k|| for the neyman marginals (isolates the design's
    intrinsic variance from EMA estimation error)."""
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    n = sizes.sum()
    m = max(1, int(round(C * len(client_idx))))
    rng = np.random.default_rng(123)
    vks = []
    vbar = np.zeros_like(W)
    for k in range(len(client_idx)):
        Wk = client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                           E_LOCAL, B_LOCAL, LR, rng)
        vk = Wk - W
        vks.append(vk)
        vbar += (sizes[k] / n) * vk
    norms = np.array([np.linalg.norm(v) for v in vks])
    rng = np.random.default_rng(999)
    errs = []
    for _ in range(trials):
        S, p = sampler(sizes, norms, m, rng)
        est = np.zeros_like(W)
        for k in S:
            est += (sizes[k] / n) / p[k] * vks[k]
        errs.append(float(np.linalg.norm(est - vbar) ** 2))
    drift_cv = float(norms.std() / norms.mean())
    return float(np.mean(errs)), drift_cv


def ce_loss(W, X, y):
    Pr = softmax(X @ W)
    return float(-np.log(np.clip(Pr[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def oracle_drift(Xtr, ytr, client_idx, W):
    """True per-client update norms ||w_k - W|| at W (full refresh; diagnostic
    only -- a deployed server cannot afford this every round)."""
    rng = np.random.default_rng(123)
    nr = np.zeros(len(client_idx))
    for k in range(len(client_idx)):
        Wk = client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                           E_LOCAL, B_LOCAL, LR, rng)
        nr[k] = float(np.linalg.norm(Wk - W))
    return nr


def loss_trajectory(Xtr, ytr, Xte, yte, client_idx, sampler, seed, T, oracle):
    """Mean test cross-entropy after each of T rounds. oracle=True refreshes
    ALL d_k from a full pass every round (isolates the design from EMA cold
    start); oracle=False uses the deployable EMA estimate."""
    rng = np.random.default_rng(seed)
    W = np.zeros((D, NUM_CLASSES))
    sizes = np.array([len(ix) for ix in client_idx], dtype=np.float64)
    n = sizes.sum()
    m = max(1, int(round(C * len(client_idx))))
    d = np.ones(len(client_idx))
    losses = []
    for _ in range(T):
        dd = oracle_drift(Xtr, ytr, client_idx, W) if oracle else d
        S, p = sampler(sizes, dd, m, rng)
        vbar_hat = np.zeros_like(W)
        for k in S:
            Wk = client_update(W, Xtr[client_idx[k]], ytr[client_idx[k]],
                               E_LOCAL, B_LOCAL, LR, rng)
            v_k = Wk - W
            vbar_hat += (sizes[k] / n) / p[k] * v_k
            d[k] = (1 - EMA_BETA) * d[k] + EMA_BETA * float(np.linalg.norm(v_k))
        W = W + vbar_hat
        losses.append(ce_loss(W, Xte, yte))
    return np.array(losses)


# ----------------------------- measurement ---------------------------------
def measure():
    """Returns variance diagnostic (A) and rounds-to-target (B) for all arms on
    the heterogeneous-drift non-IID regime and the homogeneous IID control."""
    # heterogeneous-drift dataset (class amplitudes spread) for the non-IID test
    Xtr, ytr, Xte, yte = make_dataset(SEED, CLASS_AMP)
    part_rng = np.random.default_rng(SEED + 7)
    idx_non = partition_noniid(ytr, K, part_rng)
    idx_iid = partition_iid(ytr, K, part_rng)

    out = {"variance": {}, "rounds": {}, "drift_cv": {}, "traj": {}}

    for tag, idx in (("noniid", idx_non), ("iid", idx_iid)):
        W_warm = warmup_W(Xtr, ytr, idx, rounds=3, seed=SEED + 1)
        out["variance"][tag] = {}
        out["rounds"][tag] = {}
        for name, sampler in SAMPLERS.items():
            mse, dcv = ht_variance(Xtr, ytr, idx, W_warm, sampler, MC_TRIALS)
            out["variance"][tag][name] = mse
            out["drift_cv"][tag] = dcv
            rounds = [run_federated(Xtr, ytr, Xte, yte, idx, sampler,
                                    TARGET_ACC, seed=SEED + 1 + s)
                      for s in range(N_SEEDS)]
            out["rounds"][tag][name] = {
                "rounds": rounds,
                "median": float(np.median(rounds)),
                "mean": float(np.mean(rounds)),
            }

    # (C) test-loss trajectory on the non-IID regime: deployable EMA vs oracle
    #     drift, mean over seeds. Reveals whether the variance gain shows up in
    #     the loss curve and how much the EMA cold start costs.
    T = 8
    out["traj"]["noniid"] = {"ema": {}, "oracle": {}}
    for name, sampler in SAMPLERS.items():
        for mode, oracle in (("ema", False), ("oracle", True)):
            L = np.mean([loss_trajectory(Xtr, ytr, Xte, yte, idx_non, sampler,
                                         SEED + 1 + s, T, oracle)
                         for s in range(N_SEEDS)], axis=0)
            out["traj"]["noniid"][mode][name] = L.tolist()
    return out


# --------------------------------- main ------------------------------------
def main():
    t0 = time.time()
    res = measure()

    print("=" * 90)
    print("Neyman-optimal drift-aware client sampling vs uniform & size-proportional")
    print(f"softmax regression | d={D} classes={NUM_CLASSES} K={K} C={C} m={int(C*K)} "
          f"E={E_LOCAL} B={B_LOCAL} lr={LR} cond~{COND:.0f} class_amp={CLASS_AMP:.0f}")
    print("all arms share data/partition/init/lr; ONLY the sampling design differs; "
          "unbiased HT aggregation")
    print("=" * 90)

    # ---- (A) primary mechanism test: HT-estimator MSE -----
    print("(A) PRIMARY mechanism test -- HT estimator MSE  E||vbar_hat - vbar||^2")
    print(f"    (Monte-Carlo, {MC_TRIALS} trials at a fixed warmed-up W; oracle drift; "
          "lower = better)")
    print(f"    {'partition':<10}{'drift cv':>10}{'uniform':>13}{'size-prop':>13}"
          f"{'neyman':>13}{'neyman/uniform':>16}")
    for tag in ("noniid", "iid"):
        v = res["variance"][tag]
        ratio = v["neyman"] / v["uniform"] if v["uniform"] > 0 else float("nan")
        print(f"    {tag:<10}{res['drift_cv'][tag]:>10.3f}{v['uniform']:>13.4e}"
              f"{v['size-prop']:>13.4e}{v['neyman']:>13.4e}{ratio*100:>15.0f}%")
    print("-" * 90)

    # ---- (B) downstream test: rounds to target -----
    print(f"(B) DOWNSTREAM test -- median rounds to {TARGET_ACC*100:.0f}% test acc "
          f"over {N_SEEDS} seeds (EMA drift, real method)")
    print(f"    {'partition':<10}{'uniform':>12}{'size-prop':>12}{'neyman':>12}"
          f"{'neyman vs best-other':>24}")
    for tag in ("noniid", "iid"):
        r = res["rounds"][tag]
        u, sp, ny = r["uniform"]["median"], r["size-prop"]["median"], r["neyman"]["median"]
        best_other = min(u, sp)
        delta = best_other - ny
        rel = f"{delta:+.1f} rounds ({(delta/best_other*100 if best_other>0 else 0):+.0f}%)"
        print(f"    {tag:<10}{u:>12.1f}{sp:>12.1f}{ny:>12.1f}{rel:>24}")
    print("    per-seed rounds (U=uniform S=size-prop N=neyman):")
    for tag in ("noniid", "iid"):
        r = res["rounds"][tag]
        print(f"      {tag:<8} U={r['uniform']['rounds']}")
        print(f"      {tag:<8} S={r['size-prop']['rounds']}")
        print(f"      {tag:<8} N={r['neyman']['rounds']}")
    print("-" * 90)

    # ---- (C) test-loss trajectory: deployable EMA vs oracle drift ----
    tj = res["traj"]["noniid"]
    Tn = len(tj["ema"]["uniform"])
    print("(C) non-IID test cross-entropy by round (mean over seeds; lower = better)")
    hdr = "    " + " ".join(f"r{r+1:>5}" for r in range(Tn))
    print("    -- DEPLOYABLE EMA drift (the real method):")
    print(hdr)
    for nm in SAMPLERS:
        print(f"    {nm:<10}" + " ".join(f"{x:6.3f}" for x in tj["ema"][nm]))
    print("    -- ORACLE drift (full d_k refresh each round; upper bound, diagnostic):")
    print(hdr)
    for nm in SAMPLERS:
        print(f"    {nm:<10}" + " ".join(f"{x:6.3f}" for x in tj["oracle"][nm]))
    print("-" * 90)

    # ----------------------------- verdict ---------------------------------
    vN = res["variance"]["noniid"]
    var_win = vN["neyman"] < vN["uniform"] and vN["neyman"] < vN["size-prop"]
    var_margin = (1 - vN["neyman"] / min(vN["uniform"], vN["size-prop"])) * 100

    vI = res["variance"]["iid"]
    iid_tie = vI["neyman"] / vI["uniform"] > (vN["neyman"] / vN["uniform"])  # gain shrinks on IID

    rN = res["rounds"]["noniid"]
    ny_non = rN["neyman"]["median"]
    best_other_non = min(rN["uniform"]["median"], rN["size-prop"]["median"])
    rounds_win = ny_non < best_other_non
    rounds_tie = ny_non <= best_other_non

    # oracle-drift loss-trajectory dominance from round 2 on (mechanism in the loss)
    oracle_lead = all(tj["oracle"]["neyman"][r] <= min(tj["oracle"]["uniform"][r],
                                                       tj["oracle"]["size-prop"][r]) + 1e-9
                      for r in range(1, Tn))
    ema_lead = all(tj["ema"]["neyman"][r] <= min(tj["ema"]["uniform"][r],
                                                 tj["ema"]["size-prop"][r]) + 1e-9
                   for r in range(1, Tn))

    if var_win and rounds_win and ema_lead:
        verdict = ("PASS -- Neyman reduces the HT-estimator variance "
                   f"(non-IID MSE {var_margin:.0f}% below best-other) AND wins the deployable "
                   f"rounds-to-target ({ny_non:.1f} < {best_other_non:.1f}) and loss trajectory.")
    elif var_win and oracle_lead:
        verdict = ("MIXED -- the MECHANISM is confirmed: Neyman cuts the HT-estimator variance "
                   f"{var_margin:.0f}% below best-other on non-IID (gain shrinks toward parity on "
                   f"IID, {'as predicted' if iid_tie else 'unexpectedly NOT'}), and with ORACLE drift "
                   "it leads the test-loss curve from round 2 on. BUT the DEPLOYABLE EMA estimate "
                   f"pays a cold-start penalty: rounds-to-target {'ties' if rounds_tie else 'loses'} "
                   f"({ny_non:.1f} vs {best_other_non:.1f}) and EMA-Neyman does NOT lead the loss curve. "
                   "The variance-optimal design works only as fast as its drift estimate; on this "
                   "fast-converging convex toy the estimate never warms up in time.")
    elif var_win:
        verdict = ("MIXED -- Neyman achieves the predicted VARIANCE reduction (non-IID MSE "
                   f"{var_margin:.0f}% below best-other) but it does not surface downstream: "
                   f"rounds-to-target {ny_non:.1f} vs {best_other_non:.1f}, and not even oracle drift "
                   "produces a clean loss-curve lead.")
    else:
        verdict = ("FAIL -- Neyman did not reduce the HT-estimator variance below both "
                   f"uniform and size-proportional (non-IID neyman {vN['neyman']:.4e} vs "
                   f"uniform {vN['uniform']:.4e}, size-prop {vN['size-prop']:.4e}).")

    print(f"VERDICT: {verdict}")
    print("=" * 90)
    print(f"total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
