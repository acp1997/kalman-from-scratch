# Kalman-from-scratch

Unobserved Components Models (UCM) / State Space Models (SSM) / structural time series using Kalman filters,
implemented from scratch in numpy. Each stage adds one piece 
— **the Kalman filter**, **the likelihood**, **the smoother**, **the seasonal matrices**.

Each file is a set of `IMPLEMENT ME` blanks that checks itself against `statsmodels` when you
run it. Worked solutions are in `solutions/`.

Needs numpy, scipy and statsmodels — the last is the **user**, not an optional extra — plus
basic probability, and matplotlib if you want Stage 0's plot.

```bash
pip install -r requirements.txt
python stage00_exponential_smoothing.py
```

## The ladder

| Stage | File | Model | You implement | Checked against |
|---|---|---|---|---|
| 0 | `stage00_exponential_smoothing.py` | SES / Holt (no KF) | fixed-gain recursions | statsmodels `holtwinters`; and SES(α=K_ss) ≙ local-level KF |
| 1 | `stage01_local_level.py` | Local level (random walk + noise) | scalar Kalman filter + flat forecast | statsmodels `filtered_state`, `llf`, `forecast` on synthetic + Nile |
| 2 | `stage02_mle.py` | Local level | log-likelihood + MLE via `scipy.optimize` | lands near the **known** synthetic σ²; agrees with the Nile MLE to ~1% (σ²_ε≈15078, σ²_η≈1479)† |
| 3 | `stage03_smoother.py` | Local level | RTS state smoother | statsmodels `smoothed_state` |
| 4 | `stage04_local_linear_trend.py` | Local linear trend (level + slope) | **general matrix-form** filter + build T,Z,R,Q | statsmodels trend model |
| 5 | `stage05_seasonal.py` | Local level + dummy seasonal(12) | build seasonal state matrices | statsmodels seasonal model |

(`≙` above means "is the same model as".)

† The Nile estimates shift a little with the optimizer — Durbin & Koopman publish
`15099 / 1469`, Stage 2 lands on `15108 / 1464` — because the likelihood is nearly flat
along `σ²_η`, which is why Stage 2 checks the llf tightly and the variances loosely.

Start at Stage 0 — no Kalman filter, just exponential smoothing, and it shows that SES *is*
the local-level filter at steady state, with `α` equal to the Kalman gain `K`. Stages 0 and
1 go deepest on intuition; later stages assume both and cover only what's new. The ladder
stops at seasonality — no cycle component.

## The theory

### The state-space form

```
observation:   y_t = Z x_t + ε_t          ε_t ~ N(0, H)
state (trans):  x_t = T x_{t-1} + R η_t    η_t ~ N(0, Q)
```

`x_t` is the hidden state (level, or [level, slope], or [level, seasonal…]). `Z` (1×k) maps
state → observation, `T` (k×k) evolves it, `R` (k×r) selects which states get shocked,
`Q` (r×r) is the shock covariance, `H` the scalar irregular variance. Every model in the
ladder is just a choice of those five:

| Model | state x | Z | T | shocked states (R, Q diag) |
|---|---|---|---|---|
| Local level | `[μ]` | `[1]` | `[[1]]` | μ: σ²_level |
| Local linear trend | `[μ, β]` | `[1,0]` | `[[1,1],[0,1]]` | μ: σ²_level, β: σ²_trend |
| Level + seasonal(s) | `[μ, γ₁,…,γ_{s-1}]` | `[1,1,0,…,0]` | level=1; seasonal block: first row `-1…-1`, then shifted identity | μ: σ²_level, γ₁: σ²_seasonal |

### The filter

Entering step `t`, the belief `(a_t, P_t)` holds the prior `x_{t|t-1}`, `P_{t|t-1}`:

```
1. prediction error   v_t = y_t − Z a_t
2. its variance       F_t = Z P_t Zᵀ + H
3. Kalman gain        K_t = P_t Zᵀ / F_t

   UPDATE — fold in y_t (shrinks P):
4. a_t ← a_t + K_t v_t            P_t ← P_t − K_t Z P_t

   TRANSITION — roll forward to t+1 (grows P):
5. a_t ← T a_t                    P_t ← T P_t Tᵀ + R Q Rᵀ
```

The five symbols:

```
a   state estimate        best guess of the state right now
P   state variance        how uncertain that guess is
v   innovation            the surprise: observed minus predicted
F   innovation variance   how much surprise was expected
K   Kalman gain           how much of the surprise to act on
```

`a` and `P` come as a pair — together they *are* the belief: the state is about `a`, give
or take `√P`. That pairing is the whole difference from exponential smoothing, which tracks
only `a`. Tracking the uncertainty is what lets the filter decide, on its own, how much to
trust each new observation.

`a_t` and `P_t` are overwritten in place, as in the code: after step 4 they hold the
filtered `x_{t|t}`, `P_{t|t}` — this is what statsmodels calls `filtered_state` — and after
step 5, the prior for the next step.

### The gain

Rearranged, exponential smoothing is the same shape as step 4:

```
ℓ_t = α·y_t + (1−α)·ℓ_{t-1}   ⟺   ℓ_t = ℓ_{t-1} + α·(y_t − ℓ_{t-1})
                                          └ old ┘       └ surprise ┘
```

Every filter in this repo is `updated = predicted + gain × error`. That is why `0 < α < 1`:
α = 0 ignores new data entirely, α = 1 keeps only the last point. The useful behaviour is
in between, and the only real question is what sets the fraction.

Exponential smoothing tunes it. The Kalman filter derives it — for the local level,

```
K = P / (P + σ²_ε)
```

your uncertainty over your uncertainty plus the measurement noise. `P` large (you're
clueless) → K → 1, jump onto the data; `σ²_ε` large (the measurements are garbage) → K → 0,
keep your current guess. It is a weighted vote between two witnesses that both lie a
little: a prior that summarises all the past but is stale, and an observation that is fresh
but noisy.

That weighting is Gaussian Bayes, not a heuristic. Using `F = P + σ²_ε`:

```
P_post = (1−K)·P = P·σ²_ε / (P + σ²_ε)     ⟹     1/P_post = 1/P + 1/σ²_ε
```

Precision (1/variance) is how much you know, and precisions **add**: what you knew, plus
what this observation taught you. The limits sanity-check it — perfect measurements
(σ²_ε → 0) give `P_post → 0` and `K → 1`; useless ones (σ²_ε → ∞) give `P_post → P` and
`K → 0`; a diffuse start (P → ∞) gives `P_post → σ²_ε`, as sure as a single reading.
`P_post` is always smaller than both `P` and `σ²_ε`, because combining two estimates is
never worse than either alone — which is why the update only ever shrinks uncertainty. In
matrix form the same step is `(I − KZ)P`.

And that is exactly the problem, because shrinking is all the update does. With no
transition, `P → 0`, `K → 0`, and the filter goes deaf: it stops responding to data and
becomes a static regression on everything it has already seen. The transition's `σ²_η`
re-inflates `P` every step, keeping `K > 0` so the state can keep tracking drift. Steady
state is the balance point where the update's shrink exactly cancels that growth, and `P`
and `K` stop moving. `σ²_η` keeps the filter adaptive, `σ²_ε` keeps it calm, and the ratio
`q = σ²_η/σ²_ε` decides where the tug-of-war settles.

This is also the failure mode behind a pinned `σ²_level`: MLE drives `σ²_η → 0`, the
transition stops inflating `P`, `K` collapses, and the level goes deaf and lags the tail.

At steady state the local-level filter *is* SES. With `p = (q + √(q²+4q))/2`, the
steady-state gain is `K = p/(p+1)` — so the α that exponential smoothing finds by
minimising SSE is what the Kalman filter derives from a variance ratio. SES estimates the
gain directly; the Kalman filter estimates two variances and lets the gain fall out of
them. On Nile they land at 0.247 and 0.268, differing only because the real `F_t` varies
during the diffuse startup, which plain SSE ignores. `demo_alpha_estimation()` in Stage 0
draws exactly this: the SSE curve over α, with the SSE-optimal α* and the Kalman `K_ss`
marked on it. How that α is actually found — and why minimising squared error turns out to
be maximum likelihood — is in the appendix on estimating α.

### The likelihood

```
log L = −½ Σ_t [ log(2π) + log F_t + v_t² / F_t ]
```

This is the prediction-error decomposition: `p(y_1,…,y_n) = ∏_t p(y_t | past)`, each
conditional is `N(a_t, F_t)` because the model is linear-Gaussian, and the innovations are
uncorrelated because everything predictable has been subtracted out. The filter already
produced every term — running it *is* evaluating the likelihood, which is why Stage 2 can
hand it straight to an optimizer.

The three terms do different jobs. `log(2π)` is a fixed cost per observation and never
changes which σ² wins. `log F_t` penalises vagueness — claiming a huge `F` to explain
everything away. `v_t²/F_t` penalises misfit, measuring the surprise in units of the
variance you claimed. The last two pull against each other, and that tension is why MLE is
not least squares: shrink `F` and be wrong, `v²/F` explodes; inflate `F`, and `log F` grows.
MLE settles on the `F` that is calibrated — just confident enough.

Dividing by `F_t` is what makes errors from different steps comparable. Since
`v_t ~ N(0, F_t)`, `E[v_t²] = F_t`, so `E[v_t²/F_t] = 1` and the standardised innovation
`z_t = v_t/√F_t` is standard normal if the model is right. During the diffuse startup `F_t`
is enormous, so a large raw `v_t²` is not actually surprising and gets correctly
down-weighted. It also leaves a free diagnostic: after fitting, `v_t²/F_t ≈ 1` means the
predicted variances are honest, `> 1` means the model is overconfident, `< 1` means it is
too timid.

### The smoother

The filter gives `μ_{t|t}` — the state using data up to `t`. The smoother gives `μ_{t|n}`,
the state using *all* `n` observations, past and future. That is what you plot as "the
estimated level", and what statsmodels returns as `smoothed_state`.

Run the filter forward, storing `a_{t|t}`, `P_{t|t}` and the predictions `a_{t+1|t}`,
`P_{t+1|t}`. Then seed with the last filtered value and walk backward — RTS, in scalar form
for the local level (general `T` gives `G_t = P_{t|t}Tᵀ P_{t+1|t}⁻¹`; here `T = 1`, so the
gain is just a ratio):

```
G_t     = P_{t|t} / P_{t+1|t}                    where P_{t+1|t} = P_{t|t} + σ²_η
a_{t|n} = a_{t|t} + G_t·(a_{t+1|n} − a_{t+1|t})
P_{t|n} = P_{t|t} + G_t²·(P_{t+1|n} − P_{t+1|t})
```

The middle line is the update shape once more — base + gain × surprise — running backward.
The surprise is that at time `t` you predicted the next state would be `a_{t+1|t}`; with
all the data in, it turned out to be `a_{t+1|n}`. That discrepancy is the future's
correction to `t+1`, pulled back to `t` and scaled by `G_t`.

And `G_t = P_{t|t}/(P_{t|t} + σ²_η)` is the same trust ratio as `K`, asked in the other
direction: not "how much do I trust this observation" but "how much should news about
`t+1` revise my estimate at `t`". The answer is how tightly the two are coupled through the
transition. `σ²_η` small (the state barely moves) → `G_t ≈ 1`, and information about `t+1`
transfers almost fully to `t`. `σ²_η` large (the state jumps freely) → `G_t ≈ 0`, because a
big random shock sits between them and knowing `t+1` tells you little about `t`.

One step back is enough, because of the Markov property: given `x_{t+1}`, `x_t` is
independent of everything after `t+1`. All the future information relevant to `t` is
already summarised in the neighbour you just computed, `a_{t+1|n}` — you never look further
than one step ahead.

Smoothing can only sharpen. Since `P_{t+1|n} < P_{t+1|t}`, the correction
`G_t²·(P_{t+1|n} − P_{t+1|t})` is negative, so `P_{t|n} ≤ P_{t|t}`: the smoothed estimate is
never less certain than the filtered one. Filtered states also lag, since they only ever
see the past; smoothed states borrow strength from both directions, so a mid-series shift
shows up centred rather than late.

## Appendix: how α is estimated

Exponential smoothing has no `P` to work with, so it gets α some other way: either you
hand it in, or you estimate it by minimising the one-step-ahead squared error,

```
α* = argmin_α  Σ_t ( y_t − ℓ_{t-1}(α) )²
```

which is nonlinear least squares, not OLS. (**Unroll the recursion into itself and you see
why:** `ℓ_t = α·y_t + α(1−α)·y_{t-1} + α(1−α)²·y_{t-2} + …`. The weights are geometric and
sum to 1 — that is the exponentially-decaying memory the method is named for, and the same
`(1−α)^n` decay that reappears as `(1−K)^n` once α is the Kalman gain. Because α enters
every term as `α(1−α)^k`, the model is nonlinear in it and there is no `(XᵀX)⁻¹Xᵀy` to
solve.) A bounded optimizer searches `0 < α < 1` for the minimum — the same reason ARIMA
and GARCH are fit numerically.

That objective is not a rival to the filter's, though. Under additive Gaussian errors the
log-likelihood is `∝ −Σ(one-step error)²` — the constant variance drops out — so minimising
SSE *is* maximising the Gaussian likelihood, and "SSE-optimal" and "MLE" name the same α
for SES. They only part company for multiplicative-error models.

## Appendix: the diffuse start

Not part of the theory — this is what it takes to reproduce statsmodels' numbers exactly,
and the first thing to check when they disagree. Skip it until the checks go red.

A nonstationary state has no stationary distribution to start from, so there is no honest
prior. `UnobservedComponents` uses an approximate diffuse one — `a₀ = 0`, `P₀ = 1e6 · I` —
a variance large enough to mean "no opinion", so the filter effectively jumps onto the
first observations. Replicate it exactly and the match holds to ~12 digits.

On Nile (`σ²_ε = 15078`, `σ²_η = 1479`, `y₀ = 1120`) the first step is:

```
v = 1120 − 0        = 1120           a big surprise — but a surprise was expected
F = 1e6 + 15078     = 1,015,078
K = 1e6 / 1,015,078 = 0.985          ≈ 1: no opinion, so trust y₀
a = 0 + K·1120      = 1103.4         lands on the first observation
P = (1−K)·1e6       = 14,854         uncertainty collapses from a million
P = 14,854 + 1479   = 16,333         the transition regrows it for the next step
```

That 1103.4 is statsmodels' `filtered_state[0] = 1103.36`. Early `P` is large, so `K ≈ 1`
and the filter reacts hard; each update shrinks `P` and each transition regrows it, until
`K` converges to its steady state (Nile: 0.268).

The first few likelihood terms are meaningless as a result — their `F_t` is dominated by
that `1e6`. statsmodels drops the first `d`, where `d` is the number of diffuse states — 1
for local level, 2 for trend, `s` for seasonal(s) — and so must you, or `llf` disagrees by
a few nats. `ssm_utils.reference_fit()` returns it as `burn`.

If the numbers are still off, it is the state/time indexing: statsmodels'
`filtered_state[:, t]` is `a_{t|t}`, stored **before** the transition step.
