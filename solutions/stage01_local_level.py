r"""
Stage 1 — the Local Level model and the scalar Kalman filter.

MODEL (a random walk observed through noise):
    y_t = μ_t + ε_t        ε_t ~ N(0, σ²_ε)      (observation / "irregular")
    μ_t = μ_{t-1} + η_t     η_t ~ N(0, σ²_η)      (state / "level")

Everything is scalar here, so you can see all 5 Kalman equations without any matrix
algebra. Given the prior a = μ_{t|t-1}, P = P_{t|t-1}:

    v = y_t − a                 prediction error (innovation)
    F = P + σ²_ε                its variance
    K = P / F                   Kalman gain   ∈ (0,1)
    a_{t|t} = a + K·v           filtered level  = (1−K)·a + K·y_t   ← an EWMA!
    P_{t|t} = (1 − K)·P
    a_{t+1|t} = a_{t|t}         (transition is identity for the level)
    P_{t+1|t} = P_{t|t} + σ²_η

Log-likelihood (skip the first `burn` terms — see "the diffuse start" in the README):
    log L = −½ Σ_t [ log(2π) + log F_t + v_t²/F_t ]

FORECAST: the h-step forecast is the last filtered level carried flat: ŷ_{T+h} = μ_{T|T}.

INITIALIZATION (to match statsmodels): a₀ = 0, P₀ = 1e6  (approximate diffuse).

This test prints the empirical steady-state K, which is the α of Stage 0.

What a, P, v, F and K mean, why the update is Gaussian Bayes (precisions add), why the
transition is what stops the filter going deaf, and why the likelihood term is v²/F:
README → The filter, The gain, The likelihood. The a₀ = 0, P₀ = 1e6 start and a worked
first step on Nile: README → Appendix: the diffuse start.
"""
from __future__ import annotations

import numpy as np

import ssm_utils as U


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def kalman_filter_local_level(y, s2_eps, s2_eta, a0=0.0, P0=U.KAPPA, burn=1):
    """Run the scalar local-level Kalman filter.

    Return a dict with numpy arrays (length n) and the total log-likelihood:
        {
          "a_filt": μ_{t|t}      filtered level, stored BEFORE the transition step,
          "P_filt": P_{t|t},
          "a_pred": μ_{t|t-1}    predicted level (a_pred[0] == a0),
          "P_pred": P_{t|t-1}    (P_pred[0] == P0),
          "v":      v_t,         innovations,
          "F":      F_t,         innovation variances,
          "llf":    float,       Σ over t >= burn of the Gaussian term above,
        }

    Storing a_pred/P_pred as well makes the Stage 3 smoother trivial to write.
    """
    a_filt = []
    P_filt = []
    a_pred = []
    P_pred = []
    v_t = []
    F_t = []
    llf = 0

    a_t = a0
    P_t = P0

    for i in range(len(y)):
        # prediction - before seeing y
        a_pred.append(a_t)
        P_pred.append(P_t)

        # fold in y[i]: the surprise v, its variance F, and the Kalman gain K
        # (K is the same trust ratio as Stage 0's α — see stage00 for that connection).
        v = y[i] - a_t
        F = P_t + s2_eps
        K = P_t / F
        a_t = a_t + K * v
        P_t = (1 - K) * P_t

        a_filt.append(a_t)
        P_filt.append(P_t)
        v_t.append(v)
        F_t.append(F)

        if i >= burn:
            llf += np.log(2*np.pi) + np.log(F) + v*v/F

        # update hidden states to just before t+1
        a_t = a_t
        P_t = P_t + s2_eta

    llf = -.5*llf

    return {
        "a_filt": np.array(a_filt),
        "P_filt": np.array(P_filt),
        "a_pred": np.array(a_pred),
        "P_pred": np.array(P_pred),
        "v":      np.array(v_t),
        "F":      np.array(F_t),
        "llf":    llf,
    }


def forecast_local_level(filt, h):
    """h-step point forecast from a completed filter dict. Local level ⇒ flat line at the
    last filtered level. Return a length-h numpy array."""

    return np.array( [filt['a_filt'][-1]] * h )


# ======================================================================== #
# SELF-TEST — matches statsmodels once the two functions above are done.
# ======================================================================== #
def _test_on(name, y, h=6):
    ref = U.reference_fit(y, level="local level", h=h)   # MLE fit by statsmodels
    s2_eps, s2_eta = ref.params                           # ['sigma2.irregular','sigma2.level']

    def body():
        filt = kalman_filter_local_level(y, s2_eps, s2_eta, burn=ref.burn)
        fc = forecast_local_level(filt, h)
        print(f"\n[{name}]  n={len(y)}  σ²_ε={s2_eps:.4g}  σ²_η={s2_eta:.4g}  burn={ref.burn}")
        U.check("filtered level a_{t|t}", filt["a_filt"], ref.filtered_state[0], atol=1e-5, rtol=1e-6)
        U.check("log-likelihood", filt["llf"], ref.llf, atol=1e-4)
        U.check("forecast (flat)", fc, ref.forecast, atol=1e-5, rtol=1e-6)
        # steady-state gain: connect to the (1-K)^n EWMA decay from Stage 0.
        K_ss = filt["P_pred"][-1] / (filt["P_pred"][-1] + s2_eps)
        print(f"      steady-state gain K≈{K_ss:.3f}  ⇒  level decay (1−K)≈{1-K_ss:.3f}/step")

    U.run_or_hint(body, needs="kalman_filter_local_level + forecast_local_level")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 1: local level scalar Kalman filter vs statsmodels")
    print("=" * 70)
    # (a) synthetic with KNOWN params — sanity that the recursion tracks a random walk.
    y_sim, _ = U.simulate_local_level(n=120, s2_eps=1.0, s2_eta=0.15, seed=1)
    _test_on("synthetic", y_sim)
    # (b) the canonical Nile series. Durbin & Koopman publish σ²_ε≈15099, σ²_η≈1469;
    #     statsmodels fits σ²_ε≈15078, σ²_η≈1479. Both are right — see the README's
    #     footnote on the three Nile parameter sets.
    _test_on("nile", U.load_nile())
    U.summary()
