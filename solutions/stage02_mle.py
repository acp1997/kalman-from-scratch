r"""
Stage 2 — Maximum likelihood: estimating σ²_ε and σ²_η.

In Stage 1 the variances were handed to you. Here you *estimate* them by maximizing the
log-likelihood the filter already computes. This is where UCM parameter estimation really
lives — and where the variance-degeneracy / pinned-σ² behaviour you'll sometimes see in
real fits comes from (the likelihood surface is flat or its maximum sits on a boundary
σ²→0).

METHOD:
  1. Reuse Stage 1's kalman_filter_local_level to get log L(σ²_ε, σ²_η) via the
     prediction-error decomposition it already computes.
  2. Minimize the NEGATIVE log-likelihood with scipy.optimize.minimize.
  3. Variances must be ≥ 0. Optimize in log-space (θ = log σ²) so the search is
     unconstrained and can't step negative:  σ² = exp(θ).

WHAT TO WATCH:
  - On synthetic data with known σ², your estimates should land near the truth (they
    won't be exact — MLE on one short sample is noisy; that's real, not a bug).
  - On Nile you should recover statsmodels' σ²_ε≈15078, σ²_η≈1479 to a few digits.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import ssm_utils as U
from stage01_local_level import kalman_filter_local_level


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def neg_loglike(log_params, y, burn=1):
    """Negative log-likelihood at σ² = exp(log_params).

    log_params = [log σ²_ε, log σ²_η]. Exponentiate, run the Stage 1 filter, return
    -llf. Return +inf (not NaN) on any non-finite llf so the optimizer backs off.
    """
    s2_eps = np.exp(log_params[0])
    s2_eta = np.exp(log_params[1])

    llf = kalman_filter_local_level(y, s2_eps, s2_eta, burn=burn)["llf"]

    if not np.isfinite(llf):
        return np.inf

    return -llf


def fit_mle(y, burn=1, init=(1.0, 1.0)):
    """Estimate (σ²_ε, σ²_η) by minimizing neg_loglike.

    Start from log(init), optimize (e.g. method='L-BFGS-B' or 'Nelder-Mead'), and return
    a dict: {"s2_eps", "s2_eta", "llf", "success", "n_iter"}. Remember to exp() back.
    """
    init = np.log(np.array(init))
    result = minimize(neg_loglike, args=(y,burn), method='L-BFGS-B', x0=init)

    if not result.success:
        # Not the same thing as an unimplemented blank — say so plainly, and still hand
        # back the best point found so the caller can inspect it.
        print(f"      ! optimizer did not converge: {result.message}")

    return {
        's2_eps': np.exp(result.x[0]),
        's2_eta': np.exp(result.x[1]),
        'llf': -result.fun,
        'n_iter': result.nit,
        'success': bool(result.success),
    }


# ======================================================================== #
# SELF-TEST
# ======================================================================== #
def _report(name, y, true=None):
    ref = U.reference_fit(y, level="local level")
    sm_eps, sm_eta = ref.params

    def body():
        fit = fit_mle(y, burn=ref.burn)
        print(f"\n[{name}]  n={len(y)}")
        if true is not None:
            print(f"      true:        σ²_ε={true[0]:.4g}   σ²_η={true[1]:.4g}")
        print(f"      mine (MLE):  σ²_ε={fit['s2_eps']:.4g}   σ²_η={fit['s2_eta']:.4g}   llf={fit['llf']:.4f}")
        print(f"      statsmodels: σ²_ε={sm_eps:.4g}   σ²_η={sm_eta:.4g}   llf={ref.llf:.4f}")
        # Loose on the params, tight on the llf: the likelihood is ~29x softer along σ²_η,
        # so on Nile a 1% gap there costs only 7.5e-5 of log-likelihood — and our optimum
        # sits at a slightly HIGHER llf than statsmodels' stopping point. Agreeing on the
        # llf is the real check; agreeing on the params is what the flat direction cannot
        # give.
        U.check("llf vs statsmodels", fit["llf"], ref.llf, atol=1e-2)
        U.check("σ²_ε vs statsmodels", fit["s2_eps"], sm_eps, rtol=1.5e-2, atol=1e-3)
        U.check("σ²_η vs statsmodels", fit["s2_eta"], sm_eta, rtol=1.5e-2, atol=1e-3)

    U.run_or_hint(body, needs="neg_loglike + fit_mle")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 2: MLE of the local-level variances vs statsmodels")
    print("=" * 70)
    true = (1.0, 0.15)
    y_sim, _ = U.simulate_local_level(n=200, s2_eps=true[0], s2_eta=true[1], seed=7)
    _report("synthetic (known σ²)", y_sim, true=true)
    _report("nile", U.load_nile())
    U.summary()
