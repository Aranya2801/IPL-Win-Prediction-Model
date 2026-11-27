# IPL chase win probability

Ball-by-ball win probability for the team batting second in the IPL, trained on every match from
2008 to 2026 (Cricsheet data).

I started this as the usual "IPL win predictor" project (one-hot teams + city + runs/balls/wickets
left, logistic regression), and when I evaluated it properly on recent seasons it fell apart.
Since 2023 the impact player rule has pushed par scores from about 170 to about 195, and a model
trained on older seasons thinks every 200 chase is close to hopeless. Most of this repo is about
that problem: how to evaluate these models honestly, and how to build features that survive
the game changing underneath them.

![drift](reports/figures/drift_by_season.png)

## What's in here

- A cleaned chase dataset: 1,177 matches, 137k ball states. Rain-affected games, ties and no results
  are removed, along with super overs. Franchise and venue renames are merged.
  See [data/README.md](data/README.md).
- **Era-normalised features.** Runs needed is expressed relative to what a side would normally score
  from that position *in the current era*. That uses a DLS-style resource table estimated from first
  innings plus a rolling par score. All of it is computed from earlier matches only.
- A comparison of 8 models on a strict time split (train 2008-22, validate 2023, test 2024-26),
  with bootstrap confidence intervals that resample whole matches.
- A season-by-season drift study: frozen vs retrained models, raw vs era-normalised features.
- Win probability added (WPA) for 2024-26 players, plus the biggest comebacks and collapses.
- A Streamlit app for live "what's the chance from here" estimates and match replays.

The longer write-up is in [docs/report.md](docs/report.md).

## Main results

Held-out seasons 2024-2026 (208 matches, 24,022 ball states). Lower is better for log loss / Brier / ECE.

| model | features | log loss | Brier | AUC | ECE |
|---|---|---|---|---|---|
| tutorial-style LR (team + city one-hot) | raw | 0.559 | 0.174 | 0.868 | 0.134 |
| logistic regression | raw | 0.398 | 0.129 | 0.913 | 0.081 |
| LightGBM | raw | 0.427 | 0.135 | 0.908 | 0.093 |
| GAM (spline logistic) | raw | 0.395 | 0.126 | 0.920 | 0.092 |
| logistic regression | era | 0.375 | 0.118 | 0.919 | 0.051 |
| LightGBM, monotone | era | 0.386 | 0.121 | 0.915 | 0.061 |
| **GAM (spline logistic)** | **era** | **0.366** | **0.115** | **0.922** | **0.048** |

Full table with CIs: [reports/results_main.md](reports/results_main.md).

Things I found that I didn't expect:

1. **Team identity hurts.** The tutorial-style model is the worst by a wide margin. One-hot team
   names memorise which franchises were good in 2010-2020, which doesn't carry over.
2. **Gradient boosting doesn't win.** Trees can't extrapolate to run totals they've rarely seen, which
   is exactly the situation after 2023. Era normalisation helps the GBM the most
   (-0.041 log loss, 95% CI -0.074 to -0.009). For the linear and GAM models the gain is smaller
   and the CI touches zero.
3. **Frozen era-normalised models don't decay.** Trained once on 2008-22, the era GAM is as good in 2026
   as one retrained every season (0.308 vs 0.308). The raw-feature model degrades to 0.397. At the
   first ball of a 2026 chase the raw model said 36% on average, while chasers actually won 64%.
   ([reports/results_drift.md](reports/results_drift.md))
4. **Elo, toss and "momentum" (runs/wickets in the last 2 and 5 overs) add basically nothing** once the
   match state is known. All ablation CIs include zero.

Reliability on the test seasons:

<img src="reports/figures/reliability_test.png" width="420">

## WPA, 2024-2026 chases

Each season is scored by a model that only saw earlier seasons. Top of the tables
([full tables](reports/results_wpa.md)):

| batters | WPA | | bowlers | WPA |
|---|---|---|---|---|
| SS Iyer | +2.31 | | JJ Bumrah | +3.08 |
| Ashutosh Sharma | +2.06 | | SP Narine | +2.43 |
| Abhishek Sharma | +1.99 | | Rashid Khan | +1.31 |
| V Kohli | +1.72 | | M Prasidh Krishna | +1.31 |
| JC Buttler | +1.69 | | JR Hazlewood | +1.14 |

One WPA point is roughly one match swung. Ashutosh Sharma gets there in only 213 balls, and +1.30 of it
comes from a single game: DC vs LSG in 2025, which is also the biggest comeback in the period
(DC were at 2%):

![comeback](reports/figures/worm_biggest_comeback.png)

## Running it

Python 3.10+.

```bash
pip install -e ".[app,dev]"
make all     # download data, build features, run all three studies (~1 min)
make test
make app     # streamlit
```

Or step by step:

```bash
python scripts/build_dataset.py     # downloads Cricsheet CSVs (pinned commit) -> data/processed
python scripts/run_experiments.py   # main comparison, ablation, trains the shipped model
python scripts/drift_study.py
python scripts/wpa_report.py
```

The trained model (`models/gam_era.json`, just the knots and coefficients, no pickle) and the small
context file it needs are committed, so the
calculator in the app works without downloading anything. From Python:

```python
from iplwp.predict import WinPredictor

wp = WinPredictor()
wp.predict(target=201, score=120, overs=14.0, wickets=4,
           chasing="Mumbai Indians", defending="Chennai Super Kings", venue="Wankhede Stadium")
```

## Layout

```
src/iplwp/
  data.py         loading, cleaning, DLS/tie filtering
  features.py     Elo, par score, venue effect, resource table, chase states
  models.py       the 8 models compared
  evaluate.py     metrics, ECE, match-level bootstrap, monotonicity check
  wpa.py          win probability added
  predict.py      load the shipped model and score one situation
scripts/          one script per study, each writes into reports/
app/              streamlit app
notebooks/        EDA
reports/          results tables (markdown + csv) and figures
tests/
```

## Limitations

- Second innings only. A first-innings model needs a projected-score component, which I haven't done yet.
- Player quality isn't modelled. "4 down" means the same thing whether the next batter in is a
  finisher or a number 9. This is the biggest gap. A per-batter "remaining batting strength" feature
  from the playing XI would probably help most.
- Extras, run-outs and dropped catches are all charged to the batter/bowler in WPA.
- No dew / day-night / pitch information. Venue is a single shrunk number.
- 2026 looks like an unusually good year for chasing (64% won) and every model underrates chasers
  in it. Whether that's a trend or noise needs another season to tell.

## Changelog

The first version of this repo had a lot of scaffolding (Docker, Redis, Grafana, an API) around a
model that was never actually trained, and the folder names had trailing spaces, so none of the
imports worked. Its evaluation also shuffled individual balls into CV folds, so balls from the same
match ended up in train and test. I removed all of that and rebuilt it around the questions above.
v0.3 is the current version.

## Data

Cricsheet (https://cricsheet.org), via the CSV conversion at
[ritesh-ojha/IPL-DATASET](https://github.com/ritesh-ojha/IPL-DATASET). Cricsheet data is under ODC-By.

## License

MIT
