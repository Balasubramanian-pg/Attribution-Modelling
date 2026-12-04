"""Synthetic pharma omnichannel simulator with ground-truth incrementality.

Unit: HCP-week. Outcome: first Rx (NBRx) per HCP, hazard model with adstock.
Targeting bias: reps/samples go to high-potential HCPs (confounding).
Ground truth: counterfactual re-run with the same random draws, one channel zeroed.
"""
import numpy as np
import pandas as pd

CHANNELS = ["rep_visit", "email", "webinar", "sample", "congress", "paid_digital"]
TRUE_BETA = np.array([0.35, 0.05, 0.50, 0.60, 0.40, 0.08])   # logit lift per adstocked touch
TOUCH_BASE = np.array([0.10, 0.15, 0.03, 0.05, 0.01, 0.20])  # weekly touch prob
TARGETED = np.array([1, 0, 0, 1, 0, 0], dtype=bool)          # biased toward high-potential HCPs
DECAY = 0.6
B0, B_Z = -6.0, 0.9


def simulate(n_hcp=40000, n_weeks=52, seed=7):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n_hcp)                        # latent potential
    decile_obs = z + rng.normal(scale=0.7, size=n_hcp)  # noisy observed proxy (e.g. prior Rx volume)
    tgt = 1 / (1 + np.exp(-1.5 * z))                  # 0..1
    C = len(CHANNELS)
    p_touch = np.where(TARGETED[None, :], TOUCH_BASE[None, :] * (0.2 + 1.6 * tgt[:, None]),
                       TOUCH_BASE[None, :] * np.ones((n_hcp, 1)))
    T = (rng.random((n_hcp, n_weeks, C)) < p_touch[:, None, :]).astype(np.float32)
    U = rng.random((n_hcp, n_weeks))
    A = np.zeros_like(T)
    for w in range(n_weeks):
        A[:, w] = T[:, w] + (DECAY * A[:, w - 1] if w else 0)

    def conv_week(beta):
        logit = B0 + B_Z * z[:, None] + A @ beta
        hit = U < 1 / (1 + np.exp(-logit))
        cw = np.where(hit.any(1), hit.argmax(1), -1)
        return cw

    cw = conv_week(TRUE_BETA)
    base_conv = (cw >= 0).sum()
    truth = {}
    for i, c in enumerate(CHANNELS):
        b = TRUE_BETA.copy(); b[i] = 0
        truth[c] = base_conv - (conv_week(b) >= 0).sum()
    truth = pd.Series(truth, name="truth_incremental")
    return dict(z=z, decile_obs=decile_obs, T=T, A=A, cw=cw, truth=truth, n_weeks=n_weeks)


def to_touch_table(sim, lookback=12):
    """Long touch table limited to `lookback` weeks before conversion / end of window."""
    T, cw, W = sim["T"], sim["cw"], sim["n_weeks"]
    end = np.where(cw >= 0, cw, W - 1)
    h, w, c = np.nonzero(T)
    keep = (w <= end[h]) & (w >= end[h] - lookback)
    df = pd.DataFrame({"hcp": h[keep], "week": w[keep], "ch": c[keep]})
    df["end"] = end[df.hcp]
    df["converted"] = (cw[df.hcp] >= 0)
    return df.sort_values(["hcp", "week", "ch"]).reset_index(drop=True)


def to_panel(sim):
    """HCP-week person-period panel up to and including conversion week."""
    A, cw, W = sim["A"], sim["cw"], sim["n_weeks"]
    n = len(cw)
    last = np.where(cw >= 0, cw, W - 1)
    h, w = np.nonzero(np.arange(W)[None, :] <= last[:, None])
    X = A[h, w]
    y = (cw[h] == w).astype(int)
    return X, sim["decile_obs"][h], y
