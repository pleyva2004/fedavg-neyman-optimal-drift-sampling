# 01 — Derivation: Neyman-optimal drift-aware client sampling for FedAvg

Parent: McMahan et al., *Communication-Efficient Learning of Deep Networks from
Decentralized Data*, arXiv:1602.05629. Lens: **estimation theory & variance
reduction**.

---

## 1. FedAvg as a stochastic estimate of a full-participation step

Let there be $K$ clients, client $k$ holding $n_k$ examples, $n=\sum_k n_k$.
Round $t$ has global weights $w_t$. Each selected client runs $E$ local epochs of
minibatch SGD and returns $w_k$; write its **delta**

$$ v_k \;=\; w_k - w_t . $$

The *full-participation* FedAvg step (every client every round) is the
size-weighted mean delta

$$ \bar v \;=\; \sum_{k=1}^{K}\frac{n_k}{n}\,v_k, \qquad w_{t+1}^{\text{full}} = w_t + \bar v . $$

This $\bar v$ is the **target**. With partial participation (the paper's default
$C=0.1$, so only $m=\lceil CK\rceil$ clients per round), the server only sees a
random subset $S$ and must *estimate* $\bar v$. The paper's aggregation

$$ w_{t+1} \;=\; \sum_{k\in S}\frac{n_k}{\sum_{j\in S}n_j}\,w_k $$

is a **self-normalized (ratio) estimator** of $\bar v$. It is consistent but
introduces estimator variance into every server step — variance that sits *on
top of* the heterogeneity drift among the $v_k$. This study attacks that
variance.

## 2. Horvitz–Thompson: an exactly unbiased family

Fix a *without-replacement* sampling design with **first-order inclusion
probabilities** $p_k=\Pr[k\in S]$, $\sum_k p_k=m$. The Horvitz–Thompson (HT)
estimator of $\bar v$ is

$$ \widehat{\bar v}(S) \;=\; \sum_{k\in S}\frac{1}{p_k}\,\frac{n_k}{n}\,v_k . $$

It is **exactly unbiased** for any design with $p_k>0$:

$$ \mathbb E\big[\widehat{\bar v}\big] = \sum_{k=1}^K \Pr[k\in S]\,\frac{1}{p_k}\frac{n_k}{n}v_k = \sum_{k=1}^K \frac{n_k}{n}v_k = \bar v . $$

Three designs all live in this family and differ **only in the $p_k$**:

| design | inclusion marginals $p_k$ | what it controls |
|---|---|---|
| **uniform** (paper default) | $p_k=m/K$ | unbiased, but ignores $n_k$ and drift |
| **size-proportional** (the *excluded* proposal) | $p_k\propto n_k$ | unbiased; matches the size weight, ignores drift |
| **Neyman (this work)** | $p_k\propto n_k\,\lVert v_k-\bar v\rVert$ | unbiased **and variance-optimal** |

Because all three are unbiased for the *same* target $\bar v$, any difference in
convergence is **pure variance**, not bias — this is what makes the comparison
clean.

## 3. The variance and its Neyman minimizer

For a fixed-size HT design the (trace) variance is governed by the per-client
**masses** $a_k=\frac{n_k}{n}\lVert v_k-\bar v\rVert$. Treating the inclusions as
approximately independent Poisson with rate $p_k$ (the standard surrogate that
makes the allocation problem tractable; conditional-Poisson/Sampford realize it
exactly at fixed size), the aggregate variance is

$$ \mathrm{Var}\big[\widehat{\bar v}\big] \;\approx\; \sum_{k=1}^{K}\frac{1-p_k}{p_k}\,a_k^2 \;=\; \sum_{k=1}^{K}\frac{a_k^2}{p_k} \;-\; \sum_k a_k^2 . $$

Minimize $\sum_k a_k^2/p_k$ subject to $\sum_k p_k=m$. Lagrangian
$\sum_k a_k^2/p_k + \lambda(\sum_k p_k - m)$, set $\partial/\partial p_k =
-a_k^2/p_k^2 + \lambda = 0$:

$$ \boxed{\;p_k^\* \;=\; m\,\frac{a_k}{\sum_j a_j} \;=\; m\,\frac{(n_k/n)\,\lVert v_k-\bar v\rVert}{\sum_j (n_j/n)\,\lVert v_j-\bar v\rVert}\;} $$

This is **Neyman allocation** (Neyman 1934, optimal stratified sampling): put
inclusion probability where the *mass* $a_k$ is large — i.e. toward clients that
are both **big** ($n_k$) and **drift hard** ($\lVert v_k-\bar v\rVert$). Capping at
$p_k\le 1$ and renormalizing handles clients whose $a_k$ is so large they should
be sampled every round.

**Why size-proportional is provably suboptimal.** Size-proportional uses
$p_k\propto n_k$, i.e. it *omits the drift factor* $\lVert v_k-\bar v\rVert$. By
the Cauchy–Schwarz lower bound on $\sum_k a_k^2/p_k$ subject to $\sum p_k=m$,

$$ \sum_k \frac{a_k^2}{p_k} \;\ge\; \frac{1}{m}\Big(\sum_k a_k\Big)^2, $$

with **equality iff** $p_k\propto a_k$ — i.e. iff size-proportional already
equals Neyman, which happens **only when $\lVert v_k-\bar v\rVert$ is the same for
all $k$**. Whenever client drift norms are heterogeneous (the non-IID regime),
size-proportional is strictly above the bound and Neyman strictly improves it.
The relative gap grows with the **coefficient of variation of $a_k$**: more
heterogeneous drift ⇒ bigger Neyman win. On IID data all $a_k$ are near-equal,
so the three designs coincide. This is exactly the testable prediction.

## 4. The deployable estimator: EMA drift, refreshed on sampling

The optimal $p_k^\*$ needs $\lVert v_k-\bar v\rVert$, which the server does not
know before sampling. We approximate the drift magnitude by an **exponential
moving average** $d_k$ of the observed update norm, refreshed *only when $k$ is
sampled*:

$$ d_k \;\leftarrow\; (1-\beta)\,d_k + \beta\,\lVert v_k\rVert \quad(\text{only if }k\in S), \qquad p_k \;\propto\; \mathrm{clip}\big(n_k\,d_k,\ p_{\min},\ 1\big),\ \textstyle\sum_k p_k=m. $$

(We use $\lVert v_k\rVert$ rather than $\lVert v_k-\bar v\rVert$ as a cheap proxy
— the centering term is a rank-1 shift that the renormalization largely absorbs.)
A floor $p_{\min}$ keeps every $p_k$ bounded away from $0$ so the HT weights
$1/p_k$ never blow up and unbiasedness stays numerically safe. The fixed-size
draw uses **systematic pps-without-replacement** sampling, which hits the target
marginals $p_k$ exactly (verified empirically to $<0.006$ marginal error and
exact sample size $m$).

**The estimation/variance tension.** The catch is that $d_k$ is itself a *stale,
noisy estimate*: a client sampled rarely keeps an outdated $d_k$, and at $t=0$
all $d_k=1$ (cold start). The variance reduction of §3 is only realized to the
extent $d_k\approx\lVert v_k-\bar v\rVert$. So the method trades a guaranteed
oracle variance reduction for an *estimated* one, and the estimate must warm up
before the gain appears. This tension is the crux of the measured result.

## 5. Relation to the heterogeneity term

Decompose the round-$t$ server error against the full-participation step:

$$ w_{t+1} - w_{t+1}^{\text{full}} \;=\; \underbrace{\widehat{\bar v}(S) - \bar v}_{\text{sampling variance (this work)}} . $$

FedAvg's known non-IID slowdown has two sources: (i) **client drift** — the
$v_k$ point in different directions, so even $\bar v$ is a compromised step; and
(ii) **sampling variance** — $\widehat{\bar v}$ is a noisy estimate of $\bar v$.
Neyman sampling cannot fix (i) (it does not change $\bar v$, by unbiasedness),
but it *minimizes* (ii). The prediction is therefore a **second-order** effect:
faster convergence to the *same* fixed point, with the speedup proportional to
the drift-norm heterogeneity. It is complementary to, not a substitute for,
drift-correction methods (e.g. control variates) that attack (i).
