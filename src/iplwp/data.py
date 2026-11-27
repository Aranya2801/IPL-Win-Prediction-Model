"""Loading and cleaning the raw Cricsheet-derived IPL data.

Two files are used:
  Match_Info.csv               one row per match
  Ball_By_Ball_Match_Data.csv  one row per delivery

Most of the work here is boring but important: franchise renames, venue
spelling variants, and throwing out matches where the chase wasn't a normal
20-over chase (rain / DLS, ties, no results).
"""
import logging
import urllib.request

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

# franchises that changed name but are the same team
TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# venue names in cricsheet are inconsistent ("Wankhede Stadium" vs
# "Wankhede Stadium, Mumbai"). Strip the city suffix first, then fix the
# grounds that were renamed.
VENUE_ALIASES = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium": "ACA-VDCA Stadium",
    "Dr DY Patil Sports Academy": "DY Patil Stadium",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
}

NOT_A_WICKET = {"retired hurt"}  # batter can come back, so not a resource lost


def download(force=False):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in config.DATA_FILES:
        dest = config.RAW_DIR / name
        if dest.exists() and not force:
            log.info("%s already present, skipping", name)
            continue
        url = f"{config.DATA_BASE_URL}/{name}"
        log.info("downloading %s", url)
        urllib.request.urlretrieve(url, dest)


def clean_venue(v):
    if pd.isna(v):
        return v
    v = v.split(",")[0].strip()
    return VENUE_ALIASES.get(v, v)


def load_raw(raw_dir=None):
    raw_dir = raw_dir or config.RAW_DIR
    matches = pd.read_csv(raw_dir / "Match_Info.csv")
    balls = pd.read_csv(raw_dir / "Ball_By_Ball_Match_Data.csv", low_memory=False)
    return matches, balls


def prepare_matches(matches):
    m = matches.rename(columns={"match_number": "match_id"}).copy()
    m["date"] = pd.to_datetime(m["match_date"])
    m["season"] = m["date"].dt.year
    for c in ["team1", "team2", "toss_winner", "winner", "eliminator"]:
        m[c] = m[c].replace(TEAM_ALIASES)
    m["venue"] = m["venue"].map(clean_venue)
    keep = ["match_id", "date", "season", "team1", "team2", "toss_winner",
            "toss_decision", "result", "winner", "eliminator", "venue", "city"]
    return m[keep].sort_values(["date", "match_id"]).reset_index(drop=True)


def prepare_balls(balls):
    b = balls.rename(columns={
        "ID": "match_id", "Innings": "innings", "Overs": "over",
        "BallNumber": "ball_in_over", "Batter": "batter", "Bowler": "bowler",
        "ExtraType": "extra_type", "BatsmanRun": "batter_runs",
        "ExtrasRun": "extra_runs", "TotalRun": "runs",
        "IsWicketDelivery": "is_wicket_delivery", "PlayerOut": "player_out",
        "Kind": "wicket_kind", "BattingTeam": "batting_team",
    }).copy()
    b["batting_team"] = b["batting_team"].replace(TEAM_ALIASES)
    et = b["extra_type"].fillna("")
    # wides and no-balls have to be re-bowled, so they don't use up a ball
    b["legal"] = ~(et.str.contains("wides") | et.str.contains("noballs"))
    b["wicket"] = (b["is_wicket_delivery"] == 1) & ~b["wicket_kind"].isin(NOT_A_WICKET)
    b = b[b["innings"].isin([1, 2])]  # drop super overs
    # file order is the delivery order; keep a stable sequence number
    b["seq"] = b.groupby(["match_id", "innings"]).cumcount()
    return b


def innings_summary(balls):
    g = balls.groupby(["match_id", "innings"])
    s = pd.DataFrame({
        "runs": g["runs"].sum(),
        "wickets": g["wicket"].sum(),
        "legal_balls": g["legal"].sum(),
        "batting_team": g["batting_team"].first(),
    }).reset_index()
    return s.pivot(index="match_id", columns="innings")


def build_match_table(matches, balls):
    """One row per match with first-innings score, chasing side and outcome.

    Adds a `usable` flag. A match is usable for the chase model only if
    both innings were full-length (or bowled out) and the result agrees with
    the scores, which is how DLS games get filtered (the dataset has no
    revised-target column).
    """
    s = innings_summary(balls)
    t = pd.DataFrame({
        "match_id": s.index,
        "first_innings_runs": s[("runs", 1)].values,
        "first_innings_wkts": s[("wickets", 1)].values,
        "first_innings_balls": s[("legal_balls", 1)].values,
        "batting_first": s[("batting_team", 1)].values,
        "chasing_team": s[("batting_team", 2)].values,
        "chase_runs": s[("runs", 2)].values,
        "chase_wkts": s[("wickets", 2)].values,
        "chase_balls": s[("legal_balls", 2)].values,
    })
    t = matches.merge(t, on="match_id", how="inner")
    t["target"] = t["first_innings_runs"] + 1
    t["chase_won"] = (t["winner"] == t["chasing_team"]).astype(int)

    full_first = (t["first_innings_balls"] >= 120) | (t["first_innings_wkts"] >= 10)
    chase_done = (t["chase_balls"] >= 120) | (t["chase_wkts"] >= 10)
    consistent = np.where(
        t["chase_won"] == 1,
        t["chase_runs"] >= t["target"],
        chase_done & (t["chase_runs"] < t["first_innings_runs"]),
    )
    t["usable"] = (
        (t["result"] == "Win") & t["winner"].notna() & full_first & consistent
        & t["chasing_team"].notna()
    )
    dropped = (~t["usable"]).sum()
    log.info("matches: %d total, %d usable, %d dropped (ties / NR / DLS)",
             len(t), t["usable"].sum(), dropped)
    return t
