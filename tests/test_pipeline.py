import numpy as np
import pandas as pd
import pytest

from iplwp import config, data, features
from iplwp import evaluate as ev


def _delivery(mid, inn, over, ball, team, runs=1, extra=None, wicket=0, kind=None):
    return {"ID": mid, "Innings": inn, "Overs": over, "BallNumber": ball, "Batter": "A",
            "Bowler": "B", "NonStriker": "C", "ExtraType": extra, "BatsmanRun": runs,
            "ExtrasRun": 0, "TotalRun": runs, "IsWicketDelivery": wicket,
            "PlayerOut": "A" if wicket else None, "Kind": kind, "FieldersInvolved": None,
            "BattingTeam": team}


def _full_innings(mid, inn, team, runs_per_ball):
    return [_delivery(mid, inn, o, b, team, runs_per_ball) for o in range(20) for b in range(1, 7)]


def _match_row(mid, date, t1, t2, winner, result="Win"):
    return {"match_number": mid, "team1": t1, "team2": t2, "match_date": date,
            "toss_winner": t1, "toss_decision": "bat", "result": result, "eliminator": None,
            "winner": winner, "player_of_match": None, "venue": "Wankhede Stadium, Mumbai",
            "city": "Mumbai", "team1_players": "", "team2_players": ""}


@pytest.fixture
def tiny():
    # match 1: normal chase, 120 set, chased down
    # match 2: rain-shortened chase (lost after 60 balls) -> must be dropped
    balls = (_full_innings(1, 1, "Kings XI Punjab", 1)
             + _full_innings(1, 2, "Mumbai Indians", 1)[:115]
             + [_delivery(1, 2, 19, 2, "Mumbai Indians", 6)]
             + _full_innings(2, 1, "Mumbai Indians", 1)
             + _full_innings(2, 2, "Kings XI Punjab", 1)[:60])
    matches = [_match_row(1, "2020-04-01", "Kings XI Punjab", "Mumbai Indians", "Mumbai Indians"),
               _match_row(2, "2020-04-03", "Mumbai Indians", "Kings XI Punjab", "Mumbai Indians")]
    return pd.DataFrame(matches), pd.DataFrame(balls)


def test_team_aliases_and_venue(tiny):
    m, _ = tiny
    pm = data.prepare_matches(m)
    assert "Punjab Kings" in set(pm.team1)
    assert pm.venue.iloc[0] == "Wankhede Stadium"


def test_wides_are_not_legal_and_retired_hurt_not_a_wicket():
    b = pd.DataFrame([_delivery(1, 1, 0, 1, "X", extra="wides"),
                      _delivery(1, 1, 0, 2, "X", extra="legbyes"),
                      _delivery(1, 1, 0, 3, "X", wicket=1, kind="retired hurt"),
                      _delivery(1, 1, 0, 4, "X", wicket=1, kind="caught")])
    pb = data.prepare_balls(b)
    assert pb.legal.tolist() == [False, True, True, True]
    assert pb.wicket.tolist() == [False, False, False, True]


def test_rain_affected_match_is_dropped(tiny):
    m, b = tiny
    mt = data.build_match_table(data.prepare_matches(m), data.prepare_balls(b))
    mt = mt.set_index("match_id")
    assert mt.loc[1, "usable"]
    assert mt.loc[1, "chase_won"] == 1
    assert not mt.loc[2, "usable"]


def test_chase_states_start_and_end(tiny):
    m, b = tiny
    pb = data.prepare_balls(b)
    mt = features.add_match_context(data.build_match_table(data.prepare_matches(m), pb))
    R = np.ones((121, 11))
    R[0, :] = 0
    st = features.chase_states(pb, mt[mt.usable], R)
    first = st[st.k == 0].iloc[0]
    assert first.runs_left == 121 and first.balls_left == 120 and first.wickets_left == 10
    assert st.terminal.sum() == 1          # only the winning six is terminal
    assert st[st.terminal].iloc[0].runs_left <= 0


def test_elo_is_zero_sum():
    m = pd.DataFrame({"match_id": [1, 2, 3], "season": [2020] * 3,
                      "team1": ["A", "A", "B"], "team2": ["B", "C", "C"],
                      "result": ["Win", "Win", "tie"], "winner": ["A", "C", None]})
    out = features.elo_ratings(m)
    final = out.attrs["final_ratings"]
    assert sum(final.values()) == pytest.approx(1500 * 3)
    assert out.elo_team1.iloc[0] == 1500


def test_par_does_not_see_the_current_match():
    rng = np.random.default_rng(0)
    n = 60
    mt = pd.DataFrame({"match_id": range(n), "date": pd.date_range("2020-01-01", periods=n),
                       "venue": rng.choice(["X", "Y"], n),
                       "first_innings_runs": rng.integers(140, 200, n),
                       "first_innings_balls": 120, "first_innings_wkts": 6})
    a = features.par_and_venue(mt)
    mt2 = mt.copy()
    mt2.loc[40, "first_innings_runs"] = 400          # change one match's score
    b = features.par_and_venue(mt2)
    # matches up to and including 40 must be unaffected
    pd.testing.assert_frame_equal(a.iloc[:41], b.iloc[:41])
    assert not a.iloc[41:].equals(b.iloc[41:])


def test_ece_and_bootstrap_sanity():
    y = np.array([0, 1] * 50, dtype=float)
    p = np.where(y == 1, 0.8, 0.2)
    assert ev.ece(y, np.full(100, 0.5)) == pytest.approx(0.0)
    bt = ev.match_bootstrap(np.repeat(np.arange(20), 5), y, {"a": p, "b": p}, n_boot=50)
    assert bt.iloc[1]["d_ll_vs_a"] == pytest.approx(0.0)


@pytest.mark.skipif(not (config.MODEL_DIR / "gam_era.joblib").exists(), reason="no trained model")
class TestShippedModel:
    def setup_method(self):
        from iplwp.predict import WinPredictor
        self.wp = WinPredictor()

    def test_resource_table_shape(self):
        R = self.wp.R
        assert R.shape == (121, 11)
        assert R[120, 10] == 1.0
        assert (np.diff(R, axis=0) >= -1e-9).all() and (np.diff(R, axis=1) >= -1e-9).all()

    def test_terminal_states(self):
        assert self.wp.predict(180, 180, 19.2, 4) == 1.0
        assert self.wp.predict(180, 170, 18.0, 10) == 0.0
        assert self.wp.predict(180, 170, 20.0, 5) == 0.0

    def test_common_sense_direction(self):
        base = self.wp.predict(190, 100, 12.0, 3)
        assert self.wp.predict(190, 95, 12.0, 3) < base       # fewer runs scored
        assert self.wp.predict(190, 100, 12.0, 5) < base      # more wickets down
        assert self.wp.predict(190, 100, 13.0, 3) < base      # fewer balls left
        assert 0.05 < self.wp.predict(190, 0, 0.0, 0) < 0.95

    def test_bad_overs(self):
        from iplwp.predict import overs_to_balls
        assert overs_to_balls(14.3) == 87
        with pytest.raises(ValueError):
            overs_to_balls(14.7)
