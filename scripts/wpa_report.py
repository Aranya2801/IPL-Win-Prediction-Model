"""Win probability added for 2024-2026 chases + a few worm charts.

Each season is scored with a model trained only on earlier seasons
(the era-normalised GAM, same as the drift study).

    python scripts/wpa_report.py
"""
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iplwp import config, wpa
from iplwp.models import GAM
from iplwp.features import ERA_FEATURES

log = logging.getLogger("wpa")
SEASONS = [2024, 2025, 2026]


def oos_probs(states):
    out = []
    for S in SEASONS:
        past = states[(states.season < S) & ~states.terminal]
        cur = states[states.season == S].sort_values(["match_id", "k"])
        m = GAM(ERA_FEATURES).fit(past, past["chase_won"])
        live = ~cur["terminal"].values
        p = wpa.probabilities_with_terminal(cur, m.predict_proba(cur.loc[live]))
        out.append(cur.assign(p=p))
    return pd.concat(out)


def fmt_p(p):
    if p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{p:.1%}"


def worm(df, title, path):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = 120 - df["balls_left"]
    ax.plot(x / 6, df["p"], color="tab:blue", lw=1.6)
    wk = df[df["ball_wicket"] == True]
    ax.scatter((120 - wk["balls_left"]) / 6, wk["p"], color="tab:red", s=18, zorder=3, label="wicket")
    ax.axhline(0.5, color="grey", lw=0.6, ls="--")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 20)
    ax.set_xlabel("overs into the chase")
    ax.set_ylabel("P(chasing side wins)")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    states = pd.read_parquet(config.PROC_DIR / "chase_states.parquet")
    matches = pd.read_csv(config.PROC_DIR / "matches.csv", parse_dates=["date"])

    sc = oos_probs(states)
    w = wpa.ball_wpa(sc, sc["p"].values)
    w.to_parquet(config.REPORT_DIR / "wpa_balls_2024_2026.parquet", index=False)

    bat = wpa.player_table(w, "batter", min_balls=120)
    bowl = wpa.player_table(w, "bowler", min_balls=120)
    won, lost = wpa.comebacks(w, matches)
    bat.to_csv(config.REPORT_DIR / "wpa_batters.csv")
    bowl.to_csv(config.REPORT_DIR / "wpa_bowlers.csv")

    # worm charts: the latest final + the biggest successful comeback
    last = matches[matches.usable].sort_values("date").iloc[-1]
    d = sc[sc.match_id == last.match_id]
    worm(d, f"{last.date:%d %b %Y}: {last.chasing_team} chasing {int(last.target)} v {last.batting_first}",
         config.FIG_DIR / "worm_latest_final.png")
    cb = won.index[0]
    cm = matches.set_index("match_id").loc[cb]
    worm(sc[sc.match_id == cb], f"{cm.date:%d %b %Y}: {cm.chasing_team} chasing {int(cm.target)} v {cm.batting_first} "
         f"(lowest point {won.loc[cb, 'min_p']:.0%})", config.FIG_DIR / "worm_biggest_comeback.png")

    L = ["# Win probability added, chases in 2024-2026\n",
         "Out-of-sample: every season scored by a model trained on earlier seasons only. "
         "Batters / bowlers with at least 120 balls in chases.\n",
         "## Batters (chasing side)\n", "| batter | WPA | matches | balls | runs |", "|---|---|---|---|---|"]
    for name, r in bat.head(15).iterrows():
        L.append(f"| {name} | {r.wpa:+.2f} | {r.matches} | {r.balls} | {int(r.runs)} |")
    L.append("\nBottom five:\n")
    L.append("| batter | WPA | matches | balls | runs |")
    L.append("|---|---|---|---|---|")
    for name, r in bat.tail(5).iterrows():
        L.append(f"| {name} | {r.wpa:+.2f} | {r.matches} | {r.balls} | {int(r.runs)} |")
    L += ["\n## Bowlers (defending side)\n", "| bowler | WPA | matches | balls | wickets |", "|---|---|---|---|---|"]
    for name, r in bowl.head(15).iterrows():
        L.append(f"| {name} | {r.wpa:+.2f} | {r.matches} | {r.balls} | {int(r.wickets)} |")
    L += ["\n## Biggest comebacks (chase won from lowest probability)\n",
          "| date | chasing | v | target | lowest P(win) |", "|---|---|---|---|---|"]
    for mid, r in won.iterrows():
        L.append(f"| {r.date:%Y-%m-%d} | {r.chasing_team} | {r.batting_first} | {int(r.target)} | {fmt_p(r.min_p)} |")
    L += ["\n## Biggest collapses (chase lost from highest probability)\n",
          "| date | chasing | v | target | highest P(win) |", "|---|---|---|---|---|"]
    for mid, r in lost.iterrows():
        L.append(f"| {r.date:%Y-%m-%d} | {r.chasing_team} | {r.batting_first} | {int(r.target)} | {fmt_p(r.max_p)} |")
    (config.REPORT_DIR / "results_wpa.md").write_text("\n".join(L) + "\n")
    log.info("done")


if __name__ == "__main__":
    main()
