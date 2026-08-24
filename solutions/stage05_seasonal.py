r"""
Stage 5 — Adding a seasonal component (dummy-variable form).

Final rung: local level + a dummy seasonal of period s. This is a common production-style
spec (`level + seasonal=12`). No cycle component — we stop here, as planned.

The seasonal is modelled by s−1 states γ. The "dummy" (statsmodels) form constrains the
s seasonal effects to sum to ~0, which gives this transition on the seasonal block:

    γ₁,t = −(γ₁ + γ₂ + … + γ_{s-1})_{t-1} + ω_t     ω ~ N(0, σ²_seasonal)
    γ_{j,t} = γ_{j-1, t-1}        for j = 2..s-1     (just shifts the history along)

Full state x = [μ, γ₁, γ₂, …, γ_{s-1}], dimension k = s. Only the level and γ₁ get their
own shocks; the other γ states are pure shifts, so they get no row in R. The five matrices
are specified on `build_level_seasonal` below — that is the one thing you write here.

burn = s (statsmodels drops the first `s` diffuse observations).

You already wrote the general `kalman_filter` and `forecast_state_space` in Stage 4 — the
ONLY new thing here is building the matrices. Reuse everything else.
"""
from __future__ import annotations

import numpy as np

import ssm_utils as U
from stage04_local_linear_trend import kalman_filter, forecast_state_space


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def build_level_seasonal(s2_level, s2_seasonal, s2_eps, period):
    """Return (Z, T, R, Q, H) for local level + dummy seasonal(period).

    k = period states: index 0 is the level, indices 1..period-1 are the seasonal γ's.
      Z: (1, k) = [1, 1, 0, …, 0]
      T: (k, k) — level=1 at [0,0]; row 1 (γ₁) is 0 then −1 repeated (period−1) times;
         rows 2..k-1 form a shifted identity (T[i, i-1] = 1).
      R: (k, 2) — column 0 injects the level shock at state 0, column 1 the seasonal
         shock at state 1.
      Q: diag(s2_level, s2_seasonal);  H: s2_eps.
    """
    Z = np.zeros((1, period))
    Z[0, [0, 1]] = 1

    T = np.zeros((period, period))
    T[0, 0] = 1
    T[1, 1:] = -1
    np.fill_diagonal(T[2:, 1:], 1)             # rows 2.. are a shifted identity

    R = np.zeros((period, 2))
    R[0, 0] = 1
    R[1, 1] = 1

    Q = np.zeros((2, 2))
    Q[0, 0] = s2_level
    Q[1, 1] = s2_seasonal

    return (Z, T, R, Q, s2_eps)


# ======================================================================== #
# SELF-TEST
# ======================================================================== #
def _test_on(name, y, period, h=12):
    ref = U.reference_fit(y, level="local level", seasonal=period, h=h)
    # param order: [irregular, level, seasonal]
    s2_eps, s2_level, s2_seasonal = ref.params

    def body():
        Z, T, R, Q, H = build_level_seasonal(s2_level, s2_seasonal, s2_eps, period)
        # cross-check your matrices against the ones statsmodels actually built:
        U.check("Z matrix", Z, ref.Z, atol=0, rtol=0)
        U.check("T matrix", T, ref.T, atol=0, rtol=0)
        U.check("R matrix", R, ref.R, atol=0, rtol=0)
        filt = kalman_filter(y, Z, T, R, Q, H, burn=ref.burn)
        fc = forecast_state_space(filt, T, Z, h)
        print(f"\n[{name}]  n={len(y)}  period={period}  σ²_ε={s2_eps:.4g}  "
              f"σ²_lvl={s2_level:.4g}  σ²_seas={s2_seasonal:.4g}  burn={ref.burn}")
        U.check("filtered level μ_{t|t}", filt["a_filt"][:, 0], ref.filtered_state[0], atol=1e-4, rtol=1e-5)
        U.check("filtered γ₁_{t|t}", filt["a_filt"][:, 1], ref.filtered_state[1], atol=1e-4, rtol=1e-5)
        U.check("log-likelihood", filt["llf"], ref.llf, atol=1e-3)
        U.check("forecast (level+season)", fc, ref.forecast, atol=1e-4, rtol=1e-5)

    U.run_or_hint(body, needs="build_level_seasonal (Stage 4 filter reused)")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 5: local level + seasonal vs statsmodels")
    print("=" * 70)
    # synthetic monthly-ish, period 12
    y_sim, _, _ = U.simulate_seasonal(n=96, period=12, s2_eps=1.0, s2_level=0.1, seed=5)
    _test_on("synthetic period=12", y_sim, period=12)
    U.summary()
