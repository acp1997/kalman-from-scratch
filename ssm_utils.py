"""Shared helpers for the state-space learning ladder.

These are NOT the learning content — they are fully implemented scaffolding:
  - data generators (with KNOWN true parameters, so stage 2 can check recovery)
  - a dataset loader (Nile — the classic local-level benchmark series)
  - a thin wrapper around statsmodels UnobservedComponents that returns the fitted
    params, the state-space matrices, the diffuse `burn`, and the reference outputs
    (filtered_state, smoothed_state, llf, forecast) to assert your numpy code against.

Everything you actually learn from lives in the stageNN_*.py files.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from statsmodels.datasets import nile

# statsmodels approximate-diffuse initial variance for nonstationary states.
KAPPA = 1e6

# Names of checks that failed this run; summary() reads it. A stage that leaves a blank
# unimplemented adds nothing here — "not attempted" is not the same as "failed".
_FAILED: list[str] = []
_SKIPPED: list[str] = []


# --------------------------------------------------------------------------- #
# Data generators — true parameters are known, so you can verify recovery.
# --------------------------------------------------------------------------- #
def simulate_local_level(n=100, s2_eps=1.0, s2_eta=0.1, seed=0):
    """y_t = μ_t + ε,  μ_t = μ_{t-1} + η.  Returns (y, true_level)."""
    rng = np.random.default_rng(seed)
    eta = rng.normal(0, np.sqrt(s2_eta), n)
    eps = rng.normal(0, np.sqrt(s2_eps), n)
    mu = 10.0 + np.cumsum(eta)
    return mu + eps, mu


def simulate_local_linear_trend(n=100, s2_eps=1.0, s2_level=0.05, s2_trend=0.01, seed=0):
    """Level + random-walk slope.  Returns (y, true_level, true_slope)."""
    rng = np.random.default_rng(seed)
    beta = np.cumsum(rng.normal(0, np.sqrt(s2_trend), n)) + 0.2
    mu = 10.0 + np.cumsum(beta + rng.normal(0, np.sqrt(s2_level), n))
    y = mu + rng.normal(0, np.sqrt(s2_eps), n)
    return y, mu, beta


def simulate_seasonal(n=96, period=12, s2_eps=1.0, s2_level=0.1, seed=0):
    """Local level + fixed-ish dummy seasonal.  Returns (y, true_level, season_pattern)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 5, period)
    base -= base.mean()                       # dummy seasonals sum to ~0
    season = np.tile(base, int(np.ceil(n / period)))[:n]
    mu = 50.0 + np.cumsum(rng.normal(0, np.sqrt(s2_level), n))
    y = mu + season + rng.normal(0, np.sqrt(s2_eps), n)
    return y, mu, base


# --------------------------------------------------------------------------- #
# Dataset loaders.
# --------------------------------------------------------------------------- #
def load_nile():
    """Annual Nile river flow, 1871-1970 (100 obs). The canonical local-level series."""
    return nile.load_pandas().data["volume"].to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# statsmodels reference.
# --------------------------------------------------------------------------- #
@dataclass
class Reference:
    """Everything you need to check a manual implementation against statsmodels."""
    params: np.ndarray          # fitted variances, in param_names order
    param_names: list
    llf: float
    burn: int                   # loglikelihood_burn (diffuse obs dropped from the sum)
    Z: np.ndarray               # (1, k) design
    T: np.ndarray               # (k, k) transition
    R: np.ndarray               # (k, r) selection
    Q: np.ndarray               # (r, r) state cov at fitted params
    H: float                    # irregular variance at fitted params
    filtered_state: np.ndarray  # (k, n)  a_{t|t}
    smoothed_state: np.ndarray  # (k, n)  a_{t|n}
    forecast: np.ndarray        # h-step point forecast
    result: object              # the raw statsmodels results object


def _mats(ssm, name):
    a = np.asarray(ssm[name])
    return a[..., 0] if a.ndim == 3 else a          # time-invariant → drop time axis


def reference_fit(y, *, level="local level", trend=False, seasonal=None,
                  stochastic_seasonal=True, h=6, params=None):
    """Fit statsmodels UnobservedComponents and return a Reference.

    Pass `params` to skip MLE and evaluate at fixed variances (useful in stage 1/3 where
    you supply known params and only test the filter/smoother, not the optimizer).
    """
    kw = {}
    if seasonal is not None:
        kw.update(seasonal=seasonal, stochastic_seasonal=stochastic_seasonal)
    lvl = "local linear trend" if trend else level
    model = sm.tsa.UnobservedComponents(y, level=lvl, **kw)

    res = model.smooth(params) if params is not None else model.fit(disp=False, maxiter=500)
    p = res.params
    Q = np.atleast_2d(_mats(model.ssm, "state_cov"))
    H = float(np.atleast_2d(_mats(model.ssm, "obs_cov"))[0, 0])
    return Reference(
        params=p, param_names=list(model.param_names), llf=float(res.llf),
        burn=int(model.ssm.loglikelihood_burn),
        Z=_mats(model.ssm, "design").reshape(1, -1),
        T=np.atleast_2d(_mats(model.ssm, "transition")),
        R=np.atleast_2d(_mats(model.ssm, "selection")),
        Q=Q, H=H,
        filtered_state=np.atleast_2d(res.filtered_state),
        smoothed_state=np.atleast_2d(res.smoothed_state),
        forecast=np.asarray(res.forecast(h), dtype=float),
        result=res,
    )


# --------------------------------------------------------------------------- #
# Test helpers.
# --------------------------------------------------------------------------- #
def check(name, mine, ref, atol=1e-6, rtol=1e-6):
    """Assert two arrays/scalars match; print a ✓/✗ line either way."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = np.allclose(mine, ref, atol=atol, rtol=rtol)
    if not ok:
        _FAILED.append(name)
    max_abs = float(np.max(np.abs(mine - ref))) if mine.shape == ref.shape else float("nan")
    print(f"  {'✓' if ok else '✗'} {name:<34} max|Δ|={max_abs:.3e}"
          + ("" if ok else f"   MISMATCH (atol={atol})"))
    if not ok and mine.shape != ref.shape:
        print(f"      shape mine={mine.shape} vs ref={ref.shape}")
    return ok


def check_true(name, ok, detail=""):
    """Like check(), but for a plain boolean condition rather than two arrays.

    Use it for sanity properties ("smoothed variance never exceeds filtered") so a
    violation prints a counted ✗ instead of raising a bare AssertionError.
    """
    ok = bool(ok)
    if not ok:
        _FAILED.append(name)
    print(f"  {'✓' if ok else '✗'} {name}" + (f"   {detail}" if detail and not ok else ""))
    return ok


def run_or_hint(fn, *, needs):
    """Run a self-test body; if a blank isn't implemented yet, print a hint instead of
    crashing. `needs` is a short human string naming what to implement."""
    try:
        fn()
    except NotImplementedError:
        _SKIPPED.append(needs)
        print(f"  … not run yet — implement {needs} in this file, then re-run.")


def summary():
    """Print a one-line verdict for the stage and exit nonzero if any check failed.

    Call it as the last statement of a stage's __main__. An unimplemented blank is not a
    failure — it printed its hint and added nothing to _FAILED — so a stage you have not
    started yet still exits 0.
    """
    if _FAILED:
        print(f"\nFAIL — {len(_FAILED)} check(s) failed: " + ", ".join(_FAILED))
        sys.exit(1)
    if _SKIPPED:
        print(f"\nNOT YET — {len(_SKIPPED)} test(s) skipped, no blank implemented here yet.")
        return
    print("\nPASS — all checks match statsmodels.")
