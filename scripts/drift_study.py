"""How well does a chase model hold up from one season to the next, and what
happened after the Impact Player rule (2023)?

For every season S from 2015 on, three ways of producing predictions:
  frozen   train once on 2008-2022 and never update (what most deployed
           hobby models do)
  rolling  retrain before each season on everything before it
  recency  same as rolling but with sample weights halving every 3 seasons

each with raw and era-normalised features. Uses the GAM from the main
comparison with its settings fixed (no per-season tuning).

    python scripts/drift_study.py
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iplwp import config
from iplwp import evaluate as ev
from iplwp.models import GAM
from iplwp.features import ERA_FEATURES, RAW_FEATURES

log = logging.getLogger("drift")
HALF_LIFE = 3.0
FIRST_EVAL = 2015


def fit(df, feats, weights=None):
    return GAM(feats).fit(df, df["chase_won"], sample_weight=weights)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    st = pd.read_parquet(config.PROC_DIR / "chase_states.parquet")
    st = st[~st["terminal"]]
    seasons = sorted(st["season"].unique())

    rows, start_rows = [], []
    frozen = {k: fit(st[st.season <= config.TRAIN_END], f)
              for k, f in [("raw", RAW_FEATURES), ("era", ERA_FEATURES)]}

    for S in [s for s in seasons if s >= FIRST_EVAL]:
        past = st[st.season < S]
        cur = st[st.season == S]
        w = 0.5 ** ((S - 1 - past["season"]) / HALF_LIFE)
        for fk, feats in [("raw", RAW_FEATURES), ("era", ERA_FEATURES)]:
            variants = {
                "rolling": fit(past, feats),
                "recency": fit(past, feats, weights=w.values),
            }
            if S > config.TRAIN_END:
                variants["frozen"] = frozen[fk]
            for vk, m in variants.items():
                p = m.predict_proba(cur)
                r = ev.summary(cur["chase_won"], p)
                rows.append({"season": S, "features": fk, "scheme": vk, **r,
                             "mean_pred": float(p.mean()), "mean_obs": float(cur["chase_won"].mean())})
                # the pre-match (ball 0) prediction is a nice summary of bias
                m0 = (cur["k"] == 0).values
                start_rows.append({"season": S, "features": fk, "scheme": vk,
                                   "start_pred": float(p[m0].mean()),
                                   "chase_win_rate": float(cur["chase_won"].values[m0].mean())})
        log.info("season %d done", S)

    res = pd.DataFrame(rows)
    res.to_csv(config.REPORT_DIR / "drift_by_season.csv", index=False)
    pd.DataFrame(start_rows).to_csv(config.REPORT_DIR / "drift_start_of_chase.csv", index=False)

    plot(res)
    write_md(res)


def plot(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    style = {("raw", "rolling"): ("tab:grey", "-"), ("era", "rolling"): ("tab:blue", "-"),
             ("raw", "frozen"): ("tab:grey", ":"), ("era", "frozen"): ("tab:blue", ":"),
             ("era", "recency"): ("tab:orange", "-")}
    for (fk, vk), (c, ls) in style.items():
        d = res[(res.features == fk) & (res.scheme == vk)]
        axes[0].plot(d.season, d.log_loss, color=c, ls=ls, marker="o", ms=3, label=f"{fk} / {vk}")
        axes[1].plot(d.season, d.mean_pred - d.mean_obs, color=c, ls=ls, marker="o", ms=3)
    for ax in axes:
        ax.axvline(config.IMPACT_PLAYER_FROM - 0.5, color="red", lw=0.8, alpha=0.6)
        ax.set_xlabel("season")
    axes[0].set_ylabel("log loss (lower is better)")
    axes[1].set_ylabel("mean predicted - observed")
    axes[1].axhline(0, color="black", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Season-ahead log loss")
    axes[1].set_title("Bias (negative = chasers underrated)")
    axes[0].text(config.IMPACT_PLAYER_FROM - 0.4, axes[0].get_ylim()[1] * 0.98, "impact player rule",
                 fontsize=7, color="red", va="top")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "drift_by_season.png", dpi=150)
    plt.close(fig)


def write_md(res):
    L = ["# Season-ahead drift study (GAM)\n",
         "Each season is predicted by a model that has only seen earlier seasons.\n"]
    piv = res.pivot_table(index="season", columns=["features", "scheme"], values="log_loss")
    cols = [("raw", "rolling"), ("era", "rolling"), ("era", "recency"), ("raw", "frozen"), ("era", "frozen")]
    L.append("| season | " + " | ".join(f"{a}/{b}" for a, b in cols) + " | chase win % |")
    L.append("|---" * (len(cols) + 2) + "|")
    obs = res.groupby("season")["mean_obs"].first()
    for s, r in piv.iterrows():
        vals = [("" if pd.isna(r.get(c)) else f"{r[c]:.3f}") for c in cols]
        L.append(f"| {s} | " + " | ".join(vals) + f" | {obs[s]:.0%} |")

    def avg(fk, vk, lo, hi):
        d = res[(res.features == fk) & (res.scheme == vk) & res.season.between(lo, hi)]
        return d.log_loss.mean()
    L.append("\nAverage season-ahead log loss:\n")
    L.append("| | 2015-2022 | 2023-2026 |")
    L.append("|---|---|---|")
    for fk, vk in cols[:3]:
        L.append(f"| {fk}/{vk} | {avg(fk, vk, 2015, 2022):.3f} | {avg(fk, vk, 2023, 2026):.3f} |")
    (config.REPORT_DIR / "results_drift.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
