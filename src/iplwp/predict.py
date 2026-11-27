"""Load the shipped model and score a single match situation.

    >>> from iplwp.predict import WinPredictor
    >>> wp = WinPredictor()
    >>> wp.predict(target=190, score=120, overs=14.0, wickets=4)
"""
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer

from . import config
from .features import add_derived


def overs_to_balls(overs):
    """14.3 -> 87 balls. Cricket notation, so .6 and above isn't valid."""
    whole = int(overs)
    part = round((overs - whole) * 10)
    if part > 5:
        raise ValueError(f"invalid overs value {overs}")
    return whole * 6 + part


class WinPredictor:
    def __init__(self, model_dir=None):
        d = model_dir or config.MODEL_DIR
        with open(d / "gam_era.json") as f:
            self.info = json.load(f)
        with open(d / "context.json") as f:
            self.context = json.load(f)
        self.features = self.info["features"]
        self._build(self.info)
        self.R = np.loadtxt(d / "resource_table.csv", delimiter=",")

    def _build(self, m):
        # rebuild the fitted pipeline from its numbers: fixed knots mean
        # SplineTransformer.fit doesn't learn anything from the dummy X
        knots = np.asarray(m["spline_knots"])
        self.mean = np.asarray(m["scaler_mean"])
        self.scale = np.asarray(m["scaler_scale"])
        self.spline = SplineTransformer(knots=knots, degree=m["spline_degree"],
                                        extrapolation="linear").fit(knots)
        self.coef = np.asarray(m["coef"])
        self.intercept = m["intercept"]

    def _proba(self, df):
        z = (df[self.features].to_numpy(dtype=float) - self.mean) / self.scale
        logit = self.spline.transform(z) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-logit))

    def state_frame(self, target, score, overs, wickets, chasing=None, defending=None,
                    venue=None, runs_last_2=None, runs_last_5=None, wkts_last_2=0,
                    wkts_last_5=0, balls_since_wkt=None, chaser_won_toss=0, par_score=None):
        balls = overs_to_balls(overs)
        elo = self.context["elo"]
        par = par_score if par_score is not None else self.context["par_score"]
        crr_ball = score / balls if balls else par / 120
        # if the user doesn't give recent scoring, assume they've been going at
        # their average rate so far (or par rate before the first ball)
        r12 = runs_last_2 if runs_last_2 is not None else crr_ball * min(balls, 12)
        r30 = runs_last_5 if runs_last_5 is not None else crr_ball * min(balls, 30)
        row = {
            "target": target, "runs_left": target - score, "balls_left": 120 - balls,
            "wickets_left": 10 - wickets, "par_score": par,
            "venue_effect": self.context["venue_effect"].get(venue, 0.0) if venue else 0.0,
            "elo_diff": elo.get(chasing, 1500) - elo.get(defending, 1500) if chasing and defending else 0.0,
            "chaser_won_toss": int(chaser_won_toss),
            "runs_last_12": r12, "runs_last_30": r30,
            "wkts_last_12": wkts_last_2, "wkts_last_30": wkts_last_5,
            "balls_since_wkt": balls_since_wkt if balls_since_wkt is not None else min(balls, 18),
        }
        return add_derived(pd.DataFrame([row]), self.R)

    def predict(self, target, score, overs, wickets, **kw):
        if score >= target:
            return 1.0
        if wickets >= 10 or overs_to_balls(overs) >= 120:
            return 0.0
        return float(self._proba(self.state_frame(target, score, overs, wickets, **kw))[0])

    def predict_states(self, states):
        """Score a dataframe of chase states built by features.chase_states."""
        return self._proba(states)
