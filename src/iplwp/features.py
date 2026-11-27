"""Feature construction for the second-innings (chase) model.

Every feature here has to be something you'd know at that point in the
match. In particular team strength, par score and venue effect are all
computed with expanding windows over *earlier* matches only. The original
version of this repo computed averages over the full dataset, which leaks
future results into the past.
"""
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# team strength: plain Elo, updated match by match
# --------------------------------------------------------------------------
ELO_START = 1500.0
ELO_K = 24.0
ELO_SEASON_REGRESS = 0.3   # pull ratings 30% back to 1500 each new season


def elo_ratings(matches):
    """Return pre-match Elo for team1 / team2 for every match.

    `matches` must be sorted by date. Ties count as half a win, no results
    don't change anything.
    """
    ratings = {}
    season = None
    pre1, pre2 = [], []
    for row in matches.itertuples(index=False):
        if row.season != season:
            season = row.season
            ratings = {t: ELO_START + (1 - ELO_SEASON_REGRESS) * (r - ELO_START)
                       for t, r in ratings.items()}
        r1 = ratings.get(row.team1, ELO_START)
        r2 = ratings.get(row.team2, ELO_START)
        pre1.append(r1)
        pre2.append(r2)

        if row.result == "Win" and isinstance(row.winner, str):
            s1 = 1.0 if row.winner == row.team1 else 0.0
        elif row.result == "tie":
            s1 = 0.5
        else:
            continue
        e1 = 1.0 / (1.0 + 10 ** ((r2 - r1) / 400))
        ratings[row.team1] = r1 + ELO_K * (s1 - e1)
        ratings[row.team2] = r2 - ELO_K * (s1 - e1)

    out = matches[["match_id"]].copy()
    out["elo_team1"] = pre1
    out["elo_team2"] = pre2
    out.attrs["final_ratings"] = ratings
    return out


# --------------------------------------------------------------------------
# par score and venue effect
# --------------------------------------------------------------------------
PAR_WINDOW = 70      # roughly one season of matches
VENUE_SHRINK = 8     # pseudo-matches pulling a venue's effect towards 0


def par_and_venue(mt):
    """League par (rolling mean of recent full first innings) and a shrunk
    venue effect, both using only matches before the current one.

    Par matters a lot here: an average first-innings total was ~155 in 2010
    and ~190 in 2025, so "target = 180" means very different things.
    """
    mt = mt.sort_values(["date", "match_id"]).reset_index(drop=True)
    full = (mt["first_innings_balls"] >= 120) | (mt["first_innings_wkts"] >= 10)
    scores = mt["first_innings_runs"].where(full)

    par = scores.shift(1).rolling(PAR_WINDOW, min_periods=20).mean()
    par = par.bfill()  # first few matches of 2008 have no history

    resid = scores - par
    venue_sum, venue_n = {}, {}
    venue_eff = []
    for v, r in zip(mt["venue"], resid):
        n = venue_n.get(v, 0)
        venue_eff.append(venue_sum.get(v, 0.0) / (n + VENUE_SHRINK))
        if not np.isnan(r):
            venue_sum[v] = venue_sum.get(v, 0.0) + r
            venue_n[v] = n + 1

    return pd.DataFrame({"match_id": mt["match_id"], "par_score": par.values,
                         "venue_effect": venue_eff})


def current_context(mt):
    """Ratings / par / venue effects as of after the last match in the data.
    Used by the app so it doesn't need the full dataset."""
    mt = mt.sort_values(["date", "match_id"]).reset_index(drop=True)
    ratings = elo_ratings(mt).attrs["final_ratings"]
    full = (mt["first_innings_balls"] >= 120) | (mt["first_innings_wkts"] >= 10)
    scores = mt.loc[full, "first_innings_runs"]
    par = float(scores.tail(PAR_WINDOW).mean())
    pv = par_and_venue(mt)
    resid = mt["first_innings_runs"].where(full) - pv["par_score"].values
    tmp = pd.DataFrame({"venue": mt["venue"], "r": resid}).dropna()
    g = tmp.groupby("venue")["r"].agg(["sum", "size"])
    venues = (g["sum"] / (g["size"] + VENUE_SHRINK)).round(2)
    venues = venues[g["size"] >= 5]
    recent = set(mt[mt["season"] >= mt["season"].max() - 1][["team1", "team2"]].values.ravel())
    return {
        "as_of": str(mt["date"].max())[:10],
        "par_score": round(par, 1),
        "elo": {t: round(r, 1) for t, r in sorted(ratings.items()) if t in recent},
        "venue_effect": venues.to_dict(),
    }


def add_match_context(mt):
    """Attach Elo / par / venue to the match table and express everything
    from the chasing side's point of view."""
    mt = mt.sort_values(["date", "match_id"]).reset_index(drop=True)
    mt = mt.merge(elo_ratings(mt), on="match_id").merge(par_and_venue(mt), on="match_id")
    chaser_is_t1 = mt["chasing_team"] == mt["team1"]
    mt["elo_chase"] = np.where(chaser_is_t1, mt["elo_team1"], mt["elo_team2"])
    mt["elo_defend"] = np.where(chaser_is_t1, mt["elo_team2"], mt["elo_team1"])
    mt["elo_diff"] = mt["elo_chase"] - mt["elo_defend"]
    mt["chaser_won_toss"] = (mt["toss_winner"] == mt["chasing_team"]).astype(int)
    # how big the target is relative to what's normal right now, at this ground
    mt["target_vs_par"] = mt["target"] - (mt["par_score"] + mt["venue_effect"])
    return mt


# --------------------------------------------------------------------------
# resource table (DLS-style)
# --------------------------------------------------------------------------
def resource_table(balls, mt, seasons, min_count=40):
    """Average share of a full innings' runs still to come, given balls left
    and wickets in hand. Estimated from *first* innings only (no target to
    distort how teams bat) of the given seasons.

    Returns a (121, 11) array R[balls_left, wickets_left], with R[120, 10] = 1.
    Same idea as the Duckworth-Lewis resource table, just estimated
    empirically instead of with their curve.
    """
    ok = mt[mt["season"].isin(seasons) &
            ((mt["first_innings_balls"] >= 120) | (mt["first_innings_wkts"] >= 10))]["match_id"]
    b = balls[(balls["innings"] == 1) & balls["match_id"].isin(ok)].sort_values(["match_id", "seq"])
    g = b.groupby("match_id")
    # state *before* each delivery
    legal_before = g["legal"].cumsum() - b["legal"]
    wk_before = g["wicket"].cumsum() - b["wicket"]
    runs_to_come = g["runs"].transform("sum") - (g["runs"].cumsum() - b["runs"])
    d = pd.DataFrame({"bl": 120 - legal_before, "wl": 10 - wk_before, "r": runs_to_come})
    d = d[d["wl"] > 0]
    full_total = d.loc[(d.bl == 120) & (d.wl == 10), "r"].mean()

    agg = d.groupby(["bl", "wl"])["r"].agg(["mean", "size"])
    R = np.full((121, 11), np.nan)
    for (bl, wl), row in agg.iterrows():
        if row["size"] >= min_count:
            R[int(bl), int(wl)] = row["mean"] / full_total
    R[0, :] = 0.0
    R[:, 0] = 0.0
    # fill sparse cells (e.g. 100 balls left, 3 wickets) and force the
    # obvious ordering: more balls / more wickets never means fewer resources
    for w in range(1, 11):
        col = pd.Series(R[:, w]).interpolate(limit_direction="both").values
        R[:, w] = np.maximum.accumulate(np.nan_to_num(col, nan=0.0))
    for bl in range(121):
        R[bl, :] = np.maximum.accumulate(R[bl, :])
    R[120, 10] = 1.0
    return np.clip(R, 0, 1)


# --------------------------------------------------------------------------
# ball-by-ball chase states
# --------------------------------------------------------------------------
MOMENTUM = ["runs_last_12", "wkts_last_12", "runs_last_30", "wkts_last_30", "balls_since_wkt"]
STATE_FEATURES = ["runs_left", "balls_left", "wickets_left", "target",
                  "crr", "rrr", "rr_gap"] + MOMENTUM
CONTEXT_FEATURES = ["elo_diff", "target_vs_par", "venue_effect", "chaser_won_toss"]
RAW_FEATURES = STATE_FEATURES + CONTEXT_FEATURES

# era-normalised version: everything that is measured in runs is divided by
# what a team would normally score from here *in the current era*.
ERA_FEATURES = ["need_ratio", "rrr_rel", "crr_rel", "target_rel", "resources",
                "balls_left", "wickets_left", "runs_last_12_rel", "wkts_last_12",
                "runs_last_30_rel", "wkts_last_30", "balls_since_wkt",
                "elo_diff", "chaser_won_toss"]
FEATURES = ERA_FEATURES


def add_derived(df, R):
    """Everything computable from runs_left / balls_left / wickets_left /
    target / par. Kept in one place so the app and the monotonicity check
    derive features exactly the same way as training."""
    df = df.copy()
    bl = df["balls_left"].astype(int).clip(0, 120)
    wl = df["wickets_left"].astype(int).clip(0, 10)
    bowled = 120 - df["balls_left"]
    scored = df["target"] - df["runs_left"]
    df["crr"] = np.where(bowled > 0, scored * 6 / bowled.clip(lower=1), 0.0)
    # rrr blows up near the end; cap it so the models don't see infinities
    df["rrr"] = np.where(df["balls_left"] > 0, df["runs_left"] * 6 / df["balls_left"].clip(lower=1), 36.0)
    df["rrr"] = df["rrr"].clip(-36, 36)
    df["rr_gap"] = df["rrr"] - df["crr"]

    par = df["par_score"] + df["venue_effect"]       # expected 1st-inns total here, now
    par_rate = par / 20                               # runs per over
    df["resources"] = R[bl.values, wl.values]
    exp_runs = (df["resources"] * par).clip(lower=1)
    df["need_ratio"] = (df["runs_left"] / exp_runs).clip(-1, 6)
    df["rrr_rel"] = df["rrr"] / par_rate
    df["crr_rel"] = df["crr"] / par_rate
    df["target_rel"] = df["target"] / par
    df["runs_last_12_rel"] = df["runs_last_12"] / (par_rate * 2)
    df["runs_last_30_rel"] = df["runs_last_30"] / (par_rate * 5)
    return df


def chase_states(balls, mt, R):
    """One row per chase state: the state *after* k deliveries, k = 0..n.

    k = 0 is the state before the first ball. Rows also carry the batter /
    bowler of delivery k so we can do win-probability-added later. `terminal`
    marks states where the result is already decided.
    """
    ctx_cols = ["match_id", "season", "date", "target", "chase_won",
                "chasing_team", "batting_first", "par_score"] + CONTEXT_FEATURES
    b = balls[balls["innings"] == 2].merge(mt[ctx_cols], on="match_id", how="inner")
    b = b.sort_values(["match_id", "seq"])

    g = b.groupby("match_id")
    b["cum_runs"] = g["runs"].cumsum()
    b["cum_wkts"] = g["wicket"].cumsum()
    b["cum_legal"] = g["legal"].cumsum()
    b["k"] = g.cumcount() + 1

    for w in (12, 30):
        b[f"runs_last_{w}"] = g["runs"].transform(lambda x: x.rolling(w, min_periods=1).sum())
        b[f"wkts_last_{w}"] = g["wicket"].transform(lambda x: x.rolling(w, min_periods=1).sum())

    # deliveries since the last wicket (proxy for "set" batters)
    def since_last(x):
        out, c = [], 0
        for w in x:
            c = 0 if w else c + 1
            out.append(c)
        return out
    b["balls_since_wkt"] = g["wicket"].transform(lambda x: pd.Series(since_last(x.values), index=x.index))

    post = pd.DataFrame({
        "match_id": b["match_id"].values, "k": b["k"].values,
        "season": b["season"].values, "date": b["date"].values,
        "target": b["target"].values, "chase_won": b["chase_won"].values,
        "runs_left": (b["target"] - b["cum_runs"]).values,
        "balls_left": (120 - b["cum_legal"]).values,
        "wickets_left": (10 - b["cum_wkts"]).values,
        "runs_last_12": b["runs_last_12"].values, "wkts_last_12": b["wkts_last_12"].values,
        "runs_last_30": b["runs_last_30"].values, "wkts_last_30": b["wkts_last_30"].values,
        "balls_since_wkt": b["balls_since_wkt"].values,
        "batter": b["batter"].values, "bowler": b["bowler"].values,
        "ball_runs": b["runs"].values, "ball_wicket": b["wicket"].values,
        "over": b["over"].values,
    })
    for c in CONTEXT_FEATURES + ["par_score"]:
        post[c] = b[c].values

    first = mt[mt["match_id"].isin(post["match_id"].unique())][ctx_cols].copy()
    first["k"] = 0
    first["runs_left"] = first["target"]
    first["balls_left"] = 120
    first["wickets_left"] = 10
    for c in ["runs_last_12", "wkts_last_12", "runs_last_30", "wkts_last_30", "balls_since_wkt", "over"]:
        first[c] = 0
    first = first.drop(columns=["chasing_team", "batting_first"])

    st = pd.concat([first, post], ignore_index=True).sort_values(["match_id", "k"])
    st = add_derived(st.reset_index(drop=True), R)
    st["terminal"] = (st["runs_left"] <= 0) | (st["wickets_left"] <= 0) | (st["balls_left"] <= 0)
    st["phase"] = pd.cut(120 - st["balls_left"], [-1, 36, 90, 120],
                         labels=["powerplay", "middle", "death"])
    return st
