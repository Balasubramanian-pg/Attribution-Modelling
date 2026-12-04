"""Attribution models. Each returns a Series of attributed conversions per channel."""
import itertools
from math import factorial
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from simulate import CHANNELS

C = len(CHANNELS)


def _by_ch(df, w):
    return df.assign(w=w).groupby("ch")["w"].sum().reindex(range(C), fill_value=0).set_axis(CHANNELS)


def rule_based(touches, kind, half_life=4):
    t = touches[touches.converted]
    g = t.groupby("hcp")
    if kind == "first":
        w = (g.cumcount() == 0).astype(float)
    elif kind == "last":
        w = (g.cumcount(ascending=False) == 0).astype(float)
    elif kind == "linear":
        w = 1 / g["ch"].transform("size")
    elif kind == "time_decay":
        raw = 0.5 ** ((t.end - t.week) / half_life)
        w = raw / raw.groupby(t.hcp).transform("sum")
    else:
        raise ValueError(kind)
    return _by_ch(t, w)


def markov(touches):
    """First-order Markov chain, removal-effect attribution (includes non-converters)."""
    S, CONV, NULL = C, C + 1, C + 2           # channels 0..C-1, then absorbing states; START separate
    counts = np.zeros((C + 1, C + 3))         # rows: channels + START(row C)
    n_conv = 0
    for _, g in touches.groupby("hcp", sort=False):
        path = [k for k, _ in itertools.groupby(g.ch.values)]  # collapse repeats
        counts[C, path[0]] += 1
        for a, b in zip(path[:-1], path[1:]):
            counts[a, b] += 1
        counts[path[-1], CONV if g.converted.iat[0] else NULL] += 1
        n_conv += bool(g.converted.iat[0])
    P = counts / counts.sum(1, keepdims=True).clip(min=1)

    def p_conv(P):
        Q, R = P[:, :C + 1], P[:, C + 1]      # transient->transient, transient->CONV
        return np.linalg.solve(np.eye(C + 1) - Q, R)[C]

    base = p_conv(P)
    re = np.zeros(C)
    for c in range(C):
        Pc = P.copy()
        Pc[:, NULL] += Pc[:, c]; Pc[:, c] = 0
        re[c] = 1 - p_conv(Pc) / base
    return pd.Series(re / re.sum() * n_conv, index=CHANNELS)


def shapley(touches):
    """Exact Shapley; v(S) = conversions whose channel set is a subset of S."""
    t = touches[touches.converted]
    sets = t.groupby("hcp")["ch"].apply(lambda s: sum(1 << int(c) for c in set(s)))
    cnt = sets.value_counts()
    masks, vals = cnt.index.values, cnt.values
    v = lambda S: vals[(masks & ~S) == 0].sum()
    phi = np.zeros(C)
    for c in range(C):
        others = [i for i in range(C) if i != c]
        for r in range(C):
            wgt = factorial(r) * factorial(C - r - 1) / factorial(C)
            for sub in itertools.combinations(others, r):
                S = sum(1 << i for i in sub)
                phi[c] += wgt * (v(S | (1 << c)) - v(S))
    return pd.Series(phi, index=CHANNELS)


def logit_incremental(X, dec, y):
    """Discrete-time hazard logit w/ adstocked channels + observed potential proxy.
    Incremental conversions = sum(p) - sum(p with channel zeroed)."""
    F = np.column_stack([X, dec])
    m = LogisticRegression(C=1e6, solver="newton-cg", max_iter=200, tol=1e-8).fit(F, y)
    p0 = m.predict_proba(F)[:, 1].sum()
    out = {}
    for i, c in enumerate(CHANNELS):
        F2 = F.copy(); F2[:, i] = 0
        out[c] = p0 - m.predict_proba(F2)[:, 1].sum()
    return pd.Series(out), pd.Series(m.coef_[0][:C], index=CHANNELS)
