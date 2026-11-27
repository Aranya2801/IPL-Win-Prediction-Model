"""Win probability added (WPA) for chases.

For each delivery, WPA = P(chase win after the ball) - P(before the ball).
The batter on strike gets +WPA, the bowler gets -WPA. Extras and run-outs
are charged the same way, which is a simplification (a wide isn't really
the batter's doing), but it's the standard one.

Predictions must be out-of-sample, otherwise the model has already "seen"
the matches it's scoring.
"""
import numpy as np
import pandas as pd


def probabilities_with_terminal(states, p_nonterminal):
    """Full probability path per match: model probability for live states,
    the actual result (1/0) once the chase is decided."""
    p = np.where(states["terminal"].values, states["chase_won"].values.astype(float), np.nan)
    p[~states["terminal"].values] = p_nonterminal
    return p


def ball_wpa(states, p):
    s = states[["match_id", "k", "season", "batter", "bowler", "ball_runs", "ball_wicket",
                "chase_won", "runs_left", "balls_left", "wickets_left"]].copy()
    s["p"] = p
    s = s.sort_values(["match_id", "k"])
    s["p_before"] = s.groupby("match_id")["p"].shift(1)
    s = s[s["k"] > 0].copy()
    s["wpa"] = s["p"] - s["p_before"]
    return s


def player_table(w, role, min_balls=60):
    col = "batter" if role == "batter" else "bowler"
    sign = 1 if role == "batter" else -1
    g = w.groupby(col)
    t = pd.DataFrame({
        "wpa": g["wpa"].sum() * sign,
        "balls": g.size(),
        "matches": g["match_id"].nunique(),
        "runs": g["ball_runs"].sum(),
        "wickets": g["ball_wicket"].sum(),
    })
    t = t[t["balls"] >= min_balls]
    t["wpa_per_match"] = t["wpa"] / t["matches"]
    return t.sort_values("wpa", ascending=False)


def comebacks(w, matches, n=10):
    """Chases that were won from the lowest point, and lost from the highest."""
    g = w.groupby("match_id").agg(min_p=("p", "min"), max_p=("p", "max"),
                                  won=("chase_won", "first"), season=("season", "first"))
    g = g.join(matches.set_index("match_id")[["date", "chasing_team", "batting_first", "target"]])
    won = g[g.won == 1].sort_values("min_p").head(n)
    lost = g[g.won == 0].sort_values("max_p", ascending=False).head(n)
    return won, lost
