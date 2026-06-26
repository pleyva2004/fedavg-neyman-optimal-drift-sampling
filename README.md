# Neyman-optimal drift-aware client sampling for FedAvg

[![Render LaTeX](https://github.com/pleyva2004/fedavg-neyman-optimal-drift-sampling/actions/workflows/render.yml/badge.svg)](https://github.com/pleyva2004/fedavg-neyman-optimal-drift-sampling/actions/workflows/render.yml)

> A forward-looking mathematical extension to **FedAvg** ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)). Companion to the [parent study](https://github.com/pleyva2004/communication-efficient-learning-of-deep-networks).

**Parent:** McMahan et al. 2017, *Communication-Efficient Learning of Deep
Networks from Decentralized Data* ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).
**Lens:** estimation theory & variance reduction. **Kind:** experimental.

## The FedAvg gap

With partial participation ($C=0.1$, $m=10$ of $K=100$ clients per round),
every FedAvg server step is a *random estimate* of the full-participation step
$\bar v=\sum_k\frac{n_k}{n}v_k$ (where $v_k=w_k-w_t$ is client $k$'s delta). Two
candidate without-replacement designs are unbiased for $\bar v$ via the
Horvitz–Thompson (HT) estimator $\widehat{\bar v}=\sum_{k\in S}\frac{1}{p_k}\frac{n_k}{n}v_k$:
**uniform** ($p_k=m/K$) and the often-proposed **size-proportional**
($p_k\propto n_k$). Both control *bias*; neither minimizes *variance*.

## The mechanism

The HT variance is $\sum_k a_k^2/p_k$ with masses $a_k=\frac{n_k}{n}\lVert v_k-\bar v\rVert$.
Its minimizer under $\sum_k p_k=m$ is **Neyman allocation**

$$ p_k^\* \;\propto\; n_k\,\lVert v_k-\bar v\rVert \quad(\text{size}\times\text{drift, not size alone}). $$

The server tracks an EMA estimate $d_k$ of each client's update norm (refreshed
only when sampled), sets $p_k\propto\mathrm{clip}(n_k d_k,p_{\min},1)$ summing to
$m$, draws the set by exact fixed-size systematic pps sampling, and aggregates
with $1/p_k$ HT weights (so it stays exactly unbiased). Size-proportional is the
special case that *drops the drift factor*; by Cauchy–Schwarz it equals Neyman
iff all drift norms are equal — i.e. only on IID data. See
[`01-derivation.md`](01-derivation.md).

## The math result

Neyman strictly minimizes the HT-aggregate variance; the gap over
size-proportional grows with the coefficient of variation of the per-client
drift masses $a_k$ and vanishes on IID. **Predicted:** fewer rounds-to-target on
heterogeneous-drift non-IID, parity on IID.

## The MEASURED result (verdict: MIXED)

On the heterogeneous-drift non-IID softmax toy ($K=100$, $C=0.1$, $m=10$):

| metric (non-IID) | uniform | size-prop | **neyman** |
|---|---|---|---|
| **(A) HT-estimator MSE** $\mathbb E\lVert\widehat{\bar v}-\bar v\rVert^2$ (oracle drift) | 1.26e-1 | 1.20e-1 | **8.94e-2** (−26%) |
| (A) MSE ratio neyman/uniform: non-IID **71%** vs IID **88%** (gain shrinks toward parity on IID, as predicted) |
| **(B) median rounds to 93% acc** (EMA, 8 seeds) | 4.0 | 4.0 | **5.0** (worse) |

**The variance-reduction mechanism is real** — Neyman cuts the HT-estimator MSE
26% below the best baseline on non-IID, and the gain shrinks toward parity on
IID exactly as the Neyman theorem predicts. **But it does not surface
downstream.** The deployable EMA drift estimate pays a cold-start penalty (all
$d_k=1$ at $t=0$, stale for rarely-sampled clients), and the convex toy reaches
target in ~4 rounds — far too few rounds for the estimate to warm up or for a
26% per-round variance cut to cross a whole-round threshold. With *oracle* drift
the Neyman loss curve does pull ahead in later rounds, confirming the mechanism;
with the realistic EMA estimate it does not. See [`findings.md`](findings.md).

## How to run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python prototype.py          # ~8 s on CPU, deterministic (seed 0)
```

The script runs all three sampling designs on **identical** data, partition,
shared init, and learning rate — only the inclusion probabilities and HT weights
differ — and prints (A) the variance diagnostic, (B) rounds-to-target, (C) the
EMA-vs-oracle loss trajectory, and a `VERDICT:` line.
