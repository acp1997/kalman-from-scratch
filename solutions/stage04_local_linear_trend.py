r"""
Stage 4 — Local linear trend, and the GENERAL matrix-form Kalman filter.

Add a slope state β that itself random-walks. State is now a 2-vector x = [μ, β]:

    y_t = μ_t + ε_t                    ε ~ N(0, σ²_ε)
    μ_t = μ_{t-1} + β_{t-1} + η_t      η ~ N(0, σ²_level)
    β_t = β_{t-1} + ζ_t                ζ ~ N(0, σ²_trend)

In matrix form  y = Z x + ε,  x_t = T x_{t-1} + R η:

    Z = [1, 0]       T = [[1, 1],       R = I₂       Q = diag(σ²_level, σ²_trend)
                          [0, 1]]

FORECAST is a sloped line: ŷ_{T+h} = μ_{T|T} + h·β_{T|T}. Propagate the state forward
with T (no shocks): x_{T+h|T} = T^h x_{T|T}, then read off Z x.

This is the model behind `trend=True, stochastic_trend=True` in `statsmodels`'
`UnobservedComponents`. The general filter below also drives Stage 5 (seasonal) — you
write it once, matrix-shaped.

MATRIX Kalman filter (per step; a=x_{t|t-1}, P=P_{t|t-1}):
    v = y_t − Z a                 (scalar, since one observation)
    F = Z P Zᵀ + H                (scalar)
    K = P Zᵀ / F                  (k-vector)
    x_{t|t} = a + K v             P_{t|t} = P − K (Z P)
    x_{t+1|t} = T x_{t|t}         P_{t+1|t} = T P_{t|t} Tᵀ + R Q Rᵀ

INIT to match statsmodels: a₀ = 0-vector, P₀ = 1e6·I_k (approximate diffuse).
"""
from __future__ import annotations

import numpy as np

import ssm_utils as U


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def kalman_filter(y, Z, T, R, Q, H, a0=None, P0=None, burn=0):
    """General univariate-observation matrix Kalman filter.

    Shapes: Z (1,k), T (k,k), R (k,r), Q (r,r), H scalar. Default a0 = zeros(k),
    P0 = 1e6·I_k. `burn` prediction-error terms are dropped from the llf sum.

    Return dict of arrays (leading axis = time, length n):
        "a_filt" (n,k), "P_filt" (n,k,k),
        "a_pred" (n,k), "P_pred" (n,k,k),     # predicted x_{t|t-1}, P_{t|t-1}
        "v" (n,), "F" (n,), "llf" float.
    Precompute RQRᵀ once outside the loop. Keep v and F scalar (.item()).
    """

    a_filt = []
    a_pred = []
    P_filt = []
    P_pred = []
    v = []
    F = []
    llf = 0.0

    n = T.shape[0]
    if a0 is None:
        a0 = np.zeros(n)
    if P0 is None:
        P0 = np.eye(n) * U.KAPPA

    a_t = a0
    P_t = P0
    for t in range(len(y)):
        # predicted state a_{t|t-1}, P_{t|t-1} — store before updating
        a_pred.append(a_t)
        P_pred.append(P_t)

        # fold in y[t]: surprise, its variance, and the (vector) Kalman gain
        v_t = y[t] - (Z @ a_t).item()
        F_t = (Z @ P_t @ Z.T).item() + H
        K_t = (P_t @ Z.T).ravel() / F_t        # (k,) vector, one gain per state

        if t >= burn:
            llf += np.log(2*np.pi) + np.log(F_t) + v_t**2 / F_t

        a_t = a_t + K_t * v_t                   # (k,) + (k,) = (k,)
        P_t = P_t - np.outer(K_t, Z @ P_t)      # P − K·(ZP), stays (k,k)

        a_filt.append(a_t)
        P_filt.append(P_t)
        v.append(v_t)
        F.append(F_t)

        # transition to t+1
        a_t = T @ a_t
        P_t = T @ P_t @ T.T + R @ Q @ R.T

    llf = -.5 * llf

    res = {
        'a_filt': np.array(a_filt),
        'a_pred': np.array(a_pred),
        'P_filt': np.array(P_filt),
        'P_pred': np.array(P_pred),
        'v': np.array(v),
        'F': np.array(F),
        'llf': llf
    }

    return res


def build_local_linear_trend(s2_level, s2_trend, s2_eps):
    """Return (Z, T, R, Q, H) for the local linear trend model. See the matrices above."""
    return (
        np.array([[1, 0]]),
        np.array([[1, 1], [0, 1]]),
        np.eye(2),
        np.array([[s2_level, 0], [0, s2_trend]]),
        s2_eps
    )


def forecast_state_space(filt, T, Z, h):
    """h-step point forecast for any linear-Gaussian SSM: propagate the last filtered
    state with T (no shocks) and read Z x each step. Return a length-h numpy array."""

    x = filt["a_filt"][-1]
    out = []
    for _ in range(h):
        x = T @ x
        out.append((Z @ x).item())
    return np.array(out)


# ======================================================================== #
# SELF-TEST
# ======================================================================== #
def _test_on(name, y, h=6):
    ref = U.reference_fit(y, trend=True, h=h)
    # param order for local linear trend: [irregular, level, trend]
    s2_eps, s2_level, s2_trend = ref.params

    def body():
        Z, T, R, Q, H = build_local_linear_trend(s2_level, s2_trend, s2_eps)
        filt = kalman_filter(y, Z, T, R, Q, H, burn=ref.burn)
        fc = forecast_state_space(filt, T, Z, h)
        print(f"\n[{name}]  n={len(y)}  σ²_ε={s2_eps:.4g}  σ²_lvl={s2_level:.4g}  "
              f"σ²_tr={s2_trend:.4g}  burn={ref.burn}")
        # a_filt is (n,k); statsmodels filtered_state is (k,n)
        U.check("filtered level μ_{t|t}", filt["a_filt"][:, 0], ref.filtered_state[0], atol=1e-4, rtol=1e-6)
        U.check("filtered slope β_{t|t}", filt["a_filt"][:, 1], ref.filtered_state[1], atol=1e-4, rtol=1e-6)
        U.check("log-likelihood", filt["llf"], ref.llf, atol=1e-4)
        U.check("forecast (sloped)", fc, ref.forecast, atol=1e-4, rtol=1e-6)
        print(f"      last slope β_T={filt['a_filt'][-1, 1]:+.4g}/step  "
              f"⇒ drift over h={h}: {h * filt['a_filt'][-1, 1]:+.4g}")

    U.run_or_hint(body, needs="kalman_filter + build_local_linear_trend + forecast_state_space")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 4: local linear trend + general matrix filter vs statsmodels")
    print("=" * 70)
    y_sim, _, _ = U.simulate_local_linear_trend(n=150, s2_eps=1.0, s2_level=0.05, s2_trend=0.02, seed=3)
    _test_on("synthetic", y_sim)
    _test_on("nile", U.load_nile())
    U.summary()
