"""Models compared in the study.

  tutorial_lr  the setup most IPL win-predictor tutorials use: one-hot teams
               + city, plus runs/balls/wickets left, target, CRR, RRR.
               This is basically what v1 of this repo did.
  lr_raw       logistic regression on raw match-state features (no team ids)
  gbm_raw      LightGBM on the same raw features
  lr_era       logistic regression on era-normalised features
  gbm_era      LightGBM on era-normalised features
  gbm_era_mono same, with monotone constraints on the obvious features
               (more runs needed -> lower prob, more balls/wickets -> higher)
  gam_raw /
  gam_era      logistic regression on cubic-spline expansions of the era
               features, i.e. an additive model. Knots / C picked on the
               2023 validation season from {4, 6} x {0.1, 1}.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from .config import SEED
from .features import ERA_FEATURES, FEATURES, RAW_FEATURES

TUTORIAL_NUM = ["runs_left", "balls_left", "wickets_left", "target", "crr", "rrr"]
TUTORIAL_CAT = ["chasing_team", "batting_first", "city"]

MONOTONE = {"runs_left": -1, "balls_left": 1, "wickets_left": 1, "rrr": -1,
            "need_ratio": -1, "rrr_rel": -1, "resources": 1, "elo_diff": 1}

GBM_PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    n_estimators=3000, random_state=SEED, verbose=-1,
)


class TutorialLR:
    name = "tutorial_lr"

    def fit(self, X, y, X_val=None, y_val=None):
        ct = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), TUTORIAL_CAT),
            ("num", StandardScaler(), TUTORIAL_NUM),
        ])
        self.pipe = make_pipeline(ct, LogisticRegression(max_iter=2000, C=1.0))
        self.pipe.fit(X[TUTORIAL_CAT + TUTORIAL_NUM], y)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X[TUTORIAL_CAT + TUTORIAL_NUM])[:, 1]


class LR:
    def __init__(self, features=FEATURES, name="lr"):
        self.features = list(features)
        self.name = name

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        self.pipe.fit(X[self.features], y, logisticregression__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X[self.features])[:, 1]


class GAM:
    def __init__(self, features=FEATURES, name="gam", n_knots=6, C=0.1):
        self.features = list(features)
        self.name = name
        self.n_knots = n_knots
        self.C = C

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        self.pipe = make_pipeline(
            StandardScaler(),
            SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="linear"),
            LogisticRegression(C=self.C, max_iter=3000),
        )
        self.pipe.fit(X[self.features], y, logisticregression__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X[self.features])[:, 1]


class GBM:
    def __init__(self, features=FEATURES, monotone=False, n_estimators=None, name=None):
        self.features = list(features)
        self.monotone = monotone
        self.name = name or ("gbm_mono" if monotone else "gbm")
        self.n_estimators = n_estimators   # if None, early-stop on val

    def fit(self, X, y, X_val=None, y_val=None):
        params = dict(GBM_PARAMS)
        if self.monotone:
            params["monotone_constraints"] = [MONOTONE.get(f, 0) for f in self.features]
            params["monotone_constraints_method"] = "advanced"
        if self.n_estimators is not None:
            params["n_estimators"] = self.n_estimators
            self.model = lgb.LGBMClassifier(**params).fit(X[self.features], y)
        else:
            self.model = lgb.LGBMClassifier(**params)
            self.model.fit(X[self.features], y,
                           eval_set=[(X_val[self.features], y_val)],
                           callbacks=[lgb.early_stopping(100, verbose=False)])
        self.best_iter = self.model.best_iteration_ or params["n_estimators"]
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.features])[:, 1]


def all_models():
    return [
        TutorialLR(),
        LR(RAW_FEATURES, name="lr_raw"),
        GBM(RAW_FEATURES, name="gbm_raw"),
        LR(ERA_FEATURES, name="lr_era"),
        GBM(ERA_FEATURES, name="gbm_era"),
        GBM(ERA_FEATURES, monotone=True, name="gbm_era_mono"),
        GAM(RAW_FEATURES, name="gam_raw"),
        GAM(ERA_FEATURES, name="gam_era"),
    ]


def split(states, train_end, val_season, test_start, test_end=None):
    s = states[~states["terminal"]]
    tr = s[s["season"] <= train_end]
    va = s[s["season"] == val_season]
    te = s[s["season"] >= test_start]
    if test_end is not None:
        te = te[te["season"] <= test_end]
    return tr, va, te


def attach_names(states, matches):
    """The tutorial baseline needs team names and city on each row."""
    cols = matches[["match_id", "chasing_team", "batting_first", "city"]]
    out = states.merge(cols, on="match_id", how="left")
    out["city"] = out["city"].fillna("unknown")
    return out
