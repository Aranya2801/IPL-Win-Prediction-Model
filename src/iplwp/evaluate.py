import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .features import add_derived

EPS = 1e-6


def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    """Expected calibration error, equal-width bins."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def summary(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {"log_loss": log_loss(y, p), "brier": brier(y, p),
            "auc": float(roc_auc_score(y, p)), "ece": ece(y, p),
            "accuracy": float(((p > 0.5) == y).mean())}


def reliability(y, p, bins=10):
    idx = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    df = pd.DataFrame({"bin": idx, "y": y, "p": p})
    return df.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index()


def match_bootstrap(match_ids, y, preds, n_boot=2000, seed=0):
    """Bootstrap CIs that resample whole matches.

    States from one match are heavily correlated, so resampling individual
    balls gives intervals that are far too narrow. `preds` is a dict
    name -> prob array. Returns mean / 2.5% / 97.5% for log loss and Brier
    of each model, plus the paired difference to the first model.
    """
    rng = np.random.default_rng(seed)
    match_ids = np.asarray(match_ids)
    y = np.asarray(y, dtype=float)
    codes, uniq = pd.factorize(match_ids)
    n_m = len(uniq)
    counts = np.bincount(codes, minlength=n_m)

    per_match = {}
    for name, p in preds.items():
        p = np.clip(np.asarray(p), EPS, 1 - EPS)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        br = (p - y) ** 2
        per_match[name] = (np.bincount(codes, ll, n_m), np.bincount(codes, br, n_m))

    draws = rng.integers(0, n_m, size=(n_boot, n_m))
    w = np.zeros((n_boot, n_m))
    for i in range(n_boot):
        w[i] = np.bincount(draws[i], minlength=n_m)
    denom = w @ counts

    names = list(preds)
    ref = names[0]
    rows = []
    for name in names:
        ll = (w @ per_match[name][0]) / denom
        br = (w @ per_match[name][1]) / denom
        ll_ref = (w @ per_match[ref][0]) / denom
        rows.append({
            "model": name,
            "log_loss": ll.mean(), "ll_lo": np.percentile(ll, 2.5), "ll_hi": np.percentile(ll, 97.5),
            "brier": br.mean(), "br_lo": np.percentile(br, 2.5), "br_hi": np.percentile(br, 97.5),
            "d_ll_vs_" + ref: (ll - ll_ref).mean(),
            "d_lo": np.percentile(ll - ll_ref, 2.5), "d_hi": np.percentile(ll - ll_ref, 97.5),
        })
    return pd.DataFrame(rows)


def monotonicity_violations(model, X, feature, step, R, n=3000, seed=0):
    """Share of sampled states where making the chase harder by `step`
    (e.g. runs_left +1, wickets_left -1) *raises* the predicted probability
    by more than 0.5 pp. Derived features are recomputed after the nudge."""
    rng = np.random.default_rng(seed)
    S = X.iloc[rng.choice(len(X), size=min(n, len(X)), replace=False)].copy()
    p0 = model.predict_proba(S)
    S2 = S.copy()
    S2[feature] = S2[feature] + step
    S2 = add_derived(S2, R)
    # every step we test makes the chase harder, so p should not go up
    p1 = model.predict_proba(S2)
    return float((p1 - p0 > 0.005).mean())
