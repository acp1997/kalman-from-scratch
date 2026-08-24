r"""
Stage 3 — Smoothing: using the WHOLE series to estimate each state.

RTS (Rauch–Tung–Striebel) fixed-interval smoother, SCALAR form for the local level
(T = 1, so the gain is a plain ratio). After a forward filter that stored a_{t|t},
P_{t|t}, a_{t+1|t}, P_{t+1|t}, seed with the last filtered value (a_{n|n}, P_{n|n}) and
run BACKWARD from t = n-2 down to 0:

    G_t     = P_{t|t} / P_{t+1|t}                    (P_{t+1|t} = P_{t|t} + σ²_η)
    a_{t|n} = a_{t|t} + G_t·(a_{t+1|n} − a_{t+1|t})
    P_{t|n} = P_{t|t} + G_t²·(P_{t+1|n} − P_{t+1|t})

In code: a_{t|t} = a_filt[t], P_{t|t} = P_filt[t], a_{t+1|t} = a_pred[t+1],
P_{t+1|t} = P_pred[t+1]. With T = 1 the level predicts itself, so a_pred[t+1] == a_filt[t]
and the correction term is literally (a_{t+1|n} − a_{t|t}).

What μ_{t|n} is and why it is what you plot, the smoother gain G_t as the same trust ratio
asked backward, the Markov argument for going one step at a time, and why smoothing can
only sharpen the estimate: README → The smoother.
"""
from __future__ import annotations

import numpy as np

import ssm_utils as U
from stage01_local_level import kalman_filter_local_level


# ======================================================================== #
# IMPLEMENT ME
# ======================================================================== #
def rts_smoother_local_level(filt):
    """Scalar RTS smoother for the local level model.

    Input: the dict from kalman_filter_local_level (needs a_filt, P_filt, a_pred, P_pred).
    Recall a_pred[t+1] = a_{t+1|t}, P_pred[t+1] = P_{t+1|t}.

    Return {"a_smooth": μ_{t|n}, "P_smooth": P_{t|n}} as length-n numpy arrays.
    """
    a_filt = filt['a_filt']
    P_filt = filt['P_filt']
    a_pred = filt['a_pred']
    P_pred = filt['P_pred']
    a_smooth = np.copy(a_filt)
    P_smooth = np.copy(P_filt)

    for i in range(len(a_smooth)-2, -1, -1):
        G = P_filt[i]/ P_pred[i+1]
        a_smooth[i] = a_filt[i] + G * (a_smooth[i+1] - a_pred[i+1])
        P_smooth[i] = P_filt[i] + G**2 * (P_smooth[i+1] - P_pred[i+1])

    return {
        "a_smooth": a_smooth, "P_smooth": P_smooth
    }


# ======================================================================== #
# SELF-TEST
# ======================================================================== #
def _test_on(name, y):
    ref = U.reference_fit(y, level="local level")
    s2_eps, s2_eta = ref.params

    def body():
        filt = kalman_filter_local_level(y, s2_eps, s2_eta, burn=ref.burn)
        sm = rts_smoother_local_level(filt)
        print(f"\n[{name}]  n={len(y)}")
        U.check("smoothed level a_{t|n}", sm["a_smooth"], ref.smoothed_state[0], atol=1e-4, rtol=1e-6)
        # sanity: smoothed variance ≤ filtered variance everywhere (more data ⇒ less unsure)
        U.check_true("smoothed var ≤ filtered var",
                     np.all(sm["P_smooth"] <= filt["P_filt"] + 1e-6),
                     detail="smoothing should never widen the interval")

    U.run_or_hint(body, needs="rts_smoother_local_level (and Stage 1 filter)")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 3: RTS smoother vs statsmodels smoothed_state")
    print("=" * 70)
    y_sim, _ = U.simulate_local_level(n=120, s2_eps=1.0, s2_eta=0.15, seed=1)
    _test_on("synthetic", y_sim)
    _test_on("nile", U.load_nile())
    U.summary()
