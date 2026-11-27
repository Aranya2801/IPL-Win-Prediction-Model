"""Main comparison: train on 2008-2022, tune/early-stop on 2023, test on 2024-2026.

Writes reports/results_main.md + csv files and a couple of figures.

    python scripts/run_experiments.py
"""
import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iplwp import config
from iplwp import evaluate as ev
from iplwp.features import ERA_FEATURES
from iplwp.models import GAM, GBM, all_models, attach_names, split

log = logging.getLogger("experiments")

ABLATIONS = {
    "full": ERA_FEATURES,
    "no_elo_toss": [f for f in ERA_FEATURES if f not in ("elo_diff", "chaser_won_toss")],
    "no_momentum": [f for f in ERA_FEATURES if f not in
                    ("runs_last_12_rel", "wkts_last_12", "runs_last_30_rel", "wkts_last_30", "balls_since_wkt")],
    "no_resources": [f for f in ERA_FEATURES if f not in ("need_ratio", "resources")],
}
# the app ships the era-normalised GAM (best validation and test log loss)
FINAL = "gam_era"


def fmt(x, d=4):
    return f"{x:.{d}f}"


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    states = pd.read_parquet(config.PROC_DIR / "chase_states.parquet")
    matches = pd.read_csv(config.PROC_DIR / "matches.csv")
    states = attach_names(states, matches)
    R = np.loadtxt(config.MODEL_DIR / "resource_table.csv", delimiter=",")

    tr, va, te = split(states, config.TRAIN_END, config.VAL_SEASON, config.TEST_START)
    log.info("train %d states (%d matches), val %d, test %d (%d matches)",
             len(tr), tr.match_id.nunique(), len(va), len(te), te.match_id.nunique())

    preds, fitted = {}, {}
    rows = []
    for m in all_models():
        m.fit(tr, tr["chase_won"], va, va["chase_won"])
        p = m.predict_proba(te)
        preds[m.name] = p
        fitted[m.name] = m
        r = {"model": m.name, **ev.summary(te["chase_won"], p)}
        if hasattr(m, "best_iter"):
            r["trees"] = m.best_iter
        rows.append(r)
        log.info("%-12s %s", m.name, {k: round(v, 4) for k, v in r.items() if k != "model"})
    res = pd.DataFrame(rows)

    boot = ev.match_bootstrap(te["match_id"], te["chase_won"], preds)
    # the comparison the project is really about: same model, raw vs era features
    era_vs_raw = []
    for a, b in [("lr_raw", "lr_era"), ("gbm_raw", "gbm_era_mono"), ("gam_raw", "gam_era")]:
        bb = ev.match_bootstrap(te["match_id"], te["chase_won"], {a: preds[a], b: preds[b]})
        r = bb.iloc[1]
        era_vs_raw.append((a, b, r["d_ll_vs_" + a], r["d_lo"], r["d_hi"]))

    # by phase
    phase_rows = []
    for ph in ["powerplay", "middle", "death"]:
        mask = (te["phase"] == ph).values
        for name, p in preds.items():
            phase_rows.append({"phase": ph, "model": name,
                               **ev.summary(te["chase_won"].values[mask], p[mask])})
    by_phase = pd.DataFrame(phase_rows)

    # does the model respect cricket common sense?
    mono = []
    for name in ["lr_raw", "gbm_raw", "gam_raw", "lr_era", "gbm_era", "gbm_era_mono", "gam_era"]:
        mono.append({
            "model": name,
            "runs_left+1": ev.monotonicity_violations(fitted[name], te, "runs_left", 1, R),
            "wickets_left-1": ev.monotonicity_violations(fitted[name], te[te.wickets_left > 1], "wickets_left", -1, R),
            "balls_left-1": ev.monotonicity_violations(fitted[name], te[te.balls_left > 1], "balls_left", -1, R),
        })
    mono = pd.DataFrame(mono)

    # feature-group ablations on the monotone GBM
    abl = []
    abl_preds = {}
    for tag, feats in ABLATIONS.items():
        g = GAM(feats, name=tag).fit(tr, tr["chase_won"], va, va["chase_won"])
        p = g.predict_proba(te)
        abl_preds[tag] = p
        abl.append({"features": tag, "n_features": len(feats), **ev.summary(te["chase_won"], p)})
    abl = pd.DataFrame(abl)
    abl_boot = ev.match_bootstrap(te["match_id"], te["chase_won"], abl_preds)
    abl = abl.merge(abl_boot[["model", "d_ll_vs_full", "d_lo", "d_hi"]].rename(columns={"model": "features"}),
                    on="features")

    # ---- save ---------------------------------------------------------
    out = config.REPORT_DIR
    out.mkdir(exist_ok=True)
    config.FIG_DIR.mkdir(exist_ok=True)
    res.to_csv(out / "main_test_metrics.csv", index=False)
    boot.to_csv(out / "main_bootstrap.csv", index=False)
    by_phase.to_csv(out / "main_by_phase.csv", index=False)
    mono.to_csv(out / "monotonicity.csv", index=False)
    abl.to_csv(out / "ablation.csv", index=False)

    te_out = te[["match_id", "k", "season", "chase_won", "phase"]].copy()
    for name, p in preds.items():
        te_out["p_" + name] = p
    te_out.to_parquet(out / "test_predictions.parquet", index=False)

    reliability_plot(te["chase_won"].values, preds, config.FIG_DIR / "reliability_test.png")

    # final model for the app: same recipe, refit on every season we have
    live = states[~states.terminal]
    final = GAM(ERA_FEATURES, name=FINAL).fit(live, live["chase_won"])
    config.MODEL_DIR.mkdir(exist_ok=True)
    # stored as plain numbers rather than a pickle, so it loads on any
    # scipy / sklearn version (a pickled SplineTransformer doesn't)
    save_gam_json(final.pipe, ERA_FEATURES, config.MODEL_DIR / "gam_era.json",
                  trained_on=f"{int(live.season.min())}-{int(live.season.max())}")

    write_markdown(res, boot, by_phase, mono, abl, tr, va, te, era_vs_raw)
    log.info("done")


def save_gam_json(pipe, feats, path, trained_on):
    sc = pipe.named_steps["standardscaler"]
    spl = pipe.named_steps["splinetransformer"]
    lr = pipe.named_steps["logisticregression"]
    deg = spl.degree
    knots = np.array([b.t[deg:-deg] for b in spl.bsplines_]).T   # (n_knots, n_features)
    with open(path, "w") as f:
        json.dump({
            "model": FINAL, "features": feats, "trained_on": trained_on,
            "data_commit": config.DATA_COMMIT,
            "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
            "spline_degree": deg, "spline_knots": knots.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
        }, f)


def reliability_plot(y, preds, path):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    labels = {"tutorial_lr": "tutorial LR (teams + city)", "gbm_raw": "GBM, raw features",
              "gbm_era_mono": "GBM, era-normalised + monotone", "gam_era": "GAM, era-normalised"}
    for name in labels:
        r = ev.reliability(y, preds[name], bins=10)
        ax.plot(r["pred"], r["obs"], marker="o", ms=4, label=labels[name])
    ax.set_xlabel("predicted chase win probability")
    ax.set_ylabel("observed chase win rate")
    ax.set_title("Reliability on 2024-2026 (held out)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_markdown(res, boot, by_phase, mono, abl, tr, va, te, era_vs_raw):
    L = []
    L.append("# Main results\n")
    L.append(f"Train: {tr.season.min()}-{tr.season.max()} ({tr.match_id.nunique()} matches, {len(tr):,} states). "
             f"Validation: {va.season.min()} ({va.match_id.nunique()} matches). "
             f"Test: {te.season.min()}-{te.season.max()} ({te.match_id.nunique()} matches, {len(te):,} states).\n")
    L.append("## Test set (2024-2026)\n")
    L.append("| model | log loss (95% CI) | Brier (95% CI) | AUC | ECE | acc |")
    L.append("|---|---|---|---|---|---|")
    b = boot.set_index("model")
    for r in res.itertuples():
        bb = b.loc[r.model]
        L.append(f"| {r.model} | {fmt(r.log_loss)} ({fmt(bb.ll_lo)}-{fmt(bb.ll_hi)}) | "
                 f"{fmt(r.brier)} ({fmt(bb.br_lo)}-{fmt(bb.br_hi)}) | {fmt(r.auc,3)} | {fmt(r.ece,3)} | {fmt(r.accuracy,3)} |")
    L.append("\nCIs from 2000 bootstrap resamples of whole matches.\n")
    ref = boot.columns[[c.startswith("d_ll_vs_") for c in boot.columns]][0]
    L.append(f"Paired log-loss difference vs `{ref[8:]}` (negative = better):\n")
    for r in boot.itertuples():
        if r.model == ref[8:]:
            continue
        L.append(f"- {r.model}: {getattr(r, ref):+.4f} ({r.d_lo:+.4f} to {r.d_hi:+.4f})")
    L.append("\nRaw vs era-normalised features, same model class:\n")
    for a, b, d, lo, hi in era_vs_raw:
        L.append(f"- {b} vs {a}: {d:+.4f} ({lo:+.4f} to {hi:+.4f})")
    L.append("\n## By phase of the chase (log loss)\n")
    pv = by_phase.pivot(index="model", columns="phase", values="log_loss")[["powerplay", "middle", "death"]]
    L.append("| model | powerplay | middle | death |")
    L.append("|---|---|---|---|")
    for m, r in pv.iterrows():
        L.append(f"| {m} | {fmt(r.powerplay)} | {fmt(r.middle)} | {fmt(r.death)} |")
    L.append("\n## Monotonicity check\n")
    L.append("Share of test states where making the chase *harder* (one more run needed, "
             "one fewer wicket, one fewer ball) increased the predicted probability by >0.5pp.\n")
    L.append("| model | +1 run needed | -1 wicket | -1 ball |")
    L.append("|---|---|---|---|")
    for r in mono.itertuples(index=False):
        L.append(f"| {r[0]} | {r[1]:.1%} | {r[2]:.1%} | {r[3]:.1%} |")
    L.append("\n## Feature ablation (era GAM)\n")
    L.append("| features | n | log loss | Brier | AUC | Δ log loss vs full (95% CI) |")
    L.append("|---|---|---|---|---|---|")
    for r in abl.itertuples():
        L.append(f"| {r.features} | {r.n_features} | {fmt(r.log_loss)} | {fmt(r.brier)} | {fmt(r.auc,3)} | "
                 f"{r.d_ll_vs_full:+.4f} ({r.d_lo:+.4f} to {r.d_hi:+.4f}) |")
    (config.REPORT_DIR / "results_main.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
