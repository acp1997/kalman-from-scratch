r"""
Stage 0 — Exponential smoothing: state-space intuition WITHOUT the Kalman filter.

Start here. These are the classic ETS models (Simple Exp. Smoothing, Holt's linear
trend). They need no Kalman filter, no covariance propagation, no likelihood — just a
fixed-gain recursion. They map one-to-one onto the Kalman stages, so everything you learn
here transfers:

    SES  ≙ Stage 1 local level         (level only)
    Holt ≙ Stage 4 local linear trend  (level + trend)

THE RECURSIONS (given smoothing constants; ℓ = level, b = trend):

  SES:   forecast one-step = ℓ_{t-1}
         ℓ_t = α·y_t + (1−α)·ℓ_{t-1}

  Holt:  forecast one-step = ℓ_{t-1} + b_{t-1}
         ℓ_t = α·y_t + (1−α)·(ℓ_{t-1} + b_{t-1})
         b_t = β·(ℓ_t − ℓ_{t-1}) + (1−β)·b_{t-1}
  Holt h-step forecast:  ŷ_{T+h} = ℓ_T + h·b_T     (a sloped line — like Stage 4)

THE BRIDGE, verified by _test_ses_equals_kalman() below: SES with smoothing constant α is
the local-level Kalman filter run at its steady state, with α = K, the steady-state gain.
Why that holds, and the q → p → K formula behind it: README → The gain. How α is actually
estimated, and why that estimate is an MLE: README → Appendix: how α is estimated.

The graded tests below supply α and β explicitly (statsmodels `optimized=False`), so the
recursions stay deterministic and comparable. demo_alpha_estimation() at the end does the
opposite — it sweeps α on Nile, plots the SSE curve, marks the statsmodels-optimized α*,
and marks the Kalman K_ss for contrast. It is a DEMO, not a graded exercise; it does not
touch the ses()/holt() blanks.
"""
from __future__ import annotations

import warnings

import numpy as np

import ssm_utils as U

warnings.filterwarnings("ignore")  # statsmodels holtwinters is chatty about convergence


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def ses(y, alpha, level0):
    """Simple Exponential Smoothing.

    Return (fitted, forecast_level) where `fitted[t]` is the one-step-ahead forecast made
    BEFORE seeing y[t] (so fitted[0] == level0), and `forecast_level` is the final level
    (the flat h-step forecast). No variance, no likelihood — just the recursion above.
    """

    level, fitted = np.zeros_like(y, dtype=float), np.zeros_like(y, dtype=float)
    level[0], fitted[0] = level0, level0
    for i in range(1, len(y)):
        fitted[i] = level[i-1]                             # one-step forecast = ℓ_{t-1}
        level[i] = alpha * y[i] + (1-alpha) * level[i-1]    # ℓ_t update

    return (fitted, level[-1])


def holt(y, alpha, beta, level0, trend0):
    """Holt's linear trend method.

    Return (fitted, level_T, trend_T). `fitted[t]` = one-step forecast ℓ_{t-1}+b_{t-1}
    made before seeing y[t]. Follow the two update lines above in order (ℓ then b).
    """
    fitted = np.zeros_like(y, dtype=float)
    level = level0
    trend = trend0

    for i in range(len(y)):
        fitted[i] = level + trend
        level_old = level
        level = alpha * y[i] + (1-alpha)*(level + trend)
        trend = beta * (level - level_old) + (1-beta)*trend

    return (fitted, level, trend)


def holt_forecast(level_T, trend_T, h):
    """h-step forecast for Holt: ℓ_T + h·b_T. Return a length-h array (h = 1..H)."""
    forecast = np.zeros(h)
    for i in range(h):
        forecast[i] = level_T + (1+i)*trend_T

    return forecast


# ======================================================================== #
# SELF-TEST
# ======================================================================== #
def _test_ses(name, y):
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing
    alpha = 0.3
    ref = SimpleExpSmoothing(y, initialization_method="known", initial_level=y[0]).fit(
        smoothing_level=alpha, optimized=False)

    def body():
        fitted, fc = ses(y, alpha, y[0])
        print(f"\n[SES {name}]  n={len(y)}  α={alpha}")
        U.check("SES fitted values", fitted, ref.fittedvalues, atol=1e-8)
        U.check("SES flat forecast", fc, ref.forecast(1)[0], atol=1e-8)

    U.run_or_hint(body, needs="ses")


def _test_ses_equals_kalman(y):
    """The punchline: SES(α = steady-state Kalman gain) == local-level KF flat forecast."""
    res = U.reference_fit(y, level="local level")
    s2_eps, s2_eta = res.params
    q = s2_eta / s2_eps
    p = (q + np.sqrt(q**2 + 4 * q)) / 2
    K_ss = p / (p + 1)

    def body():
        _, fc = ses(y, K_ss, y[0])
        print(f"\n[SES ≙ Kalman]  q={q:.4f}  steady-state gain K_ss={K_ss:.4f}")
        # SES(α=K_ss) forecast lands within a hair of the KF flat forecast (equal in the
        # long-flat limit; tiny gap because the KF's gain is time-varying near t=0).
        U.check("SES(K_ss) vs KF forecast", fc, res.forecast[0], rtol=0.02)
        print(f"      SES→{fc:.2f}   Kalman→{res.forecast[0]:.2f}   (α=K reproduces the EWMA)")

    U.run_or_hint(body, needs="ses")


def _test_holt(name, y, h=6):
    from statsmodels.tsa.holtwinters import Holt
    alpha, beta = 0.4, 0.2
    l0, b0 = y[0], y[1] - y[0]
    ref = Holt(y, initialization_method="known", initial_level=l0, initial_trend=b0).fit(
        smoothing_level=alpha, smoothing_trend=beta, optimized=False)

    def body():
        fitted, lT, bT = holt(y, alpha, beta, l0, b0)
        fc = holt_forecast(lT, bT, h)
        print(f"\n[Holt {name}]  n={len(y)}  α={alpha}  β={beta}")
        U.check("Holt fitted values", fitted, ref.fittedvalues, atol=1e-8)
        U.check("Holt h-step forecast", fc, ref.forecast(h), atol=1e-7)
        print(f"      final level={lT:.3f}  trend={bT:+.4f}/step")

    U.run_or_hint(body, needs="holt + holt_forecast")


# ======================================================================== #
# DEMO (not graded) — how α is estimated, and how the two routes compare.
#   Reuses your ses() so it stays in sync with your recursion; if ses() is still
#   a blank it just prints a hint. It does not modify or grade anything.
# ======================================================================== #
def demo_alpha_estimation(y=None, save_path="stage00_alpha_sse.png"):
    """Sweep α, show the one-step SSE curve, and compare three ways of getting α:
      1. grid-search minimum of the SSE curve (brute force),
      2. statsmodels' numerically-optimized α*  (nonlinear least squares == MLE here),
      3. the Kalman steady-state gain K_ss derived from σ²_level/σ²_irregular.
    Saves a plot to save_path. Everything is computed from YOUR ses()."""
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    if y is None:
        y = U.load_nile()

    def body():
        # --- 1) brute-force SSE curve using your recursion (init level fixed to y[0]) ---
        grid = np.linspace(0.001, 0.999, 999)
        sse = np.array([np.sum((y - ses(y, a, y[0])[0]) ** 2) for a in grid])
        a_grid = grid[int(np.argmin(sse))]

        # --- 2) statsmodels: let the optimizer FIND α by minimizing one-step SSE ---
        ref = SimpleExpSmoothing(y, initialization_method="known", initial_level=y[0]).fit(
            optimized=True)
        a_star = float(ref.params["smoothing_level"])

        # --- 3) the Kalman route: α = K_ss from the fitted variance ratio ---
        res = U.reference_fit(y, level="local level")
        s2_eps, s2_eta = res.params
        q = s2_eta / s2_eps
        p = (q + np.sqrt(q**2 + 4 * q)) / 2
        K_ss = p / (p + 1)

        print("\n" + "-" * 66)
        print("DEMO: how α is chosen (Nile, n=%d)" % len(y))
        print("-" * 66)
        print(f"  1. grid-search min of SSE(α)     α = {a_grid:.3f}   (brute force)")
        print(f"  2. statsmodels optimized α*      α = {a_star:.3f}   (nonlinear least squares = MLE)")
        print(f"  3. Kalman steady-state gain K_ss α = {K_ss:.3f}   (from σ²_level/σ²_irregular)")
        print("     → 1 and 2 agree (same objective); 3 is close but not identical")
        print("       (Kalman weights each error by its innovation variance, not plain SSE).")

        try:
            import matplotlib
            matplotlib.use("Agg")  # headless: save to file, no display needed
            import matplotlib.pyplot as plt
        except ImportError:
            print("  (plot skipped: matplotlib not installed)")
        else:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(grid, sse, color="#3b6ea5", lw=2, label="one-step SSE(α)")
            ax.axvline(a_star, color="#c0392b", ls="--", lw=1.5,
                       label=f"statsmodels α* = {a_star:.3f}")
            ax.axvline(K_ss, color="#27ae60", ls=":", lw=1.8,
                       label=f"Kalman K_ss = {K_ss:.3f}")
            ax.plot(a_grid, sse.min(), "o", color="#c0392b", ms=7)
            ax.set(xlabel="smoothing constant α", ylabel="Σ (one-step forecast error)²",
                   title="SES: α is found by minimizing one-step SSE (Nile)")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(save_path, dpi=120)
            plt.close(fig)
            print(f"  plot saved → {save_path}")

    U.run_or_hint(body, needs="ses")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 0: exponential smoothing (no Kalman filter) vs statsmodels")
    print("=" * 70)
    nile = U.load_nile()
    y_sim, _ = U.simulate_local_level(n=120, s2_eps=1.0, s2_eta=0.3, seed=1)
    _test_ses("nile", nile)
    _test_ses("synthetic", y_sim)
    _test_ses_equals_kalman(nile)
    _test_holt("nile", nile)
    demo_alpha_estimation(nile)   # not graded — see the three routes to α
    U.summary()
