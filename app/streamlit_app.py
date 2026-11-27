"""Streamlit front end.

    streamlit run app/streamlit_app.py

The calculator only needs the files in models/. The match replay tab needs
data/processed (run scripts/build_dataset.py first).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from iplwp import config
from iplwp.predict import WinPredictor, overs_to_balls

st.set_page_config(page_title="IPL chase win probability", layout="centered")


@st.cache_resource
def load_model():
    return WinPredictor()


@st.cache_data
def load_history():
    p = config.PROC_DIR / "chase_states.parquet"
    if not p.exists():
        return None, None
    states = pd.read_parquet(p)
    matches = pd.read_csv(config.PROC_DIR / "matches.csv", parse_dates=["date"])
    return states, matches


wp = load_model()
ctx = wp.context
teams = sorted(ctx["elo"])
venues = ["(neutral / unknown)"] + sorted(ctx["venue_effect"])

st.title("IPL chase win probability")
st.caption(f"Additive logistic model (GAM) on era-normalised features, trained on IPL 2008 to {ctx['as_of'][:4]}. "
           f"Current par first-innings score: {ctx['par_score']:.0f}.")

tab_calc, tab_replay = st.tabs(["Calculator", "Replay a chase"])

with tab_calc:
    c1, c2 = st.columns(2)
    chasing = c1.selectbox("Chasing team", teams, index=0)
    defending = c2.selectbox("Defending team", [t for t in teams if t != chasing], index=0)
    venue = st.selectbox("Venue", venues)

    c1, c2, c3, c4 = st.columns(4)
    target = c1.number_input("Target", 50, 320, 190)
    score = c2.number_input("Score", 0, 320, 95)
    overs = c3.number_input("Overs", 0.0, 19.5, 10.0, step=0.1, format="%.1f")
    wickets = c4.number_input("Wickets down", 0, 9, 3)

    with st.expander("Recent overs (optional)"):
        c1, c2, c3 = st.columns(3)
        r2 = c1.number_input("Runs in last 2 overs", 0, 80, value=None, placeholder="auto")
        r5 = c2.number_input("Runs in last 5 overs", 0, 150, value=None, placeholder="auto")
        w5 = c3.number_input("Wickets in last 5 overs", 0, 9, 0)

    try:
        overs_to_balls(overs)
        valid = True
    except ValueError:
        st.error("Overs should look like 12.3 (the part after the dot goes 0-5).")
        valid = False

    if valid:
        v = None if venue.startswith("(") else venue
        p = wp.predict(target, score, overs, wickets, chasing=chasing, defending=defending,
                       venue=v, runs_last_2=r2, runs_last_5=r5, wkts_last_5=w5,
                       wkts_last_2=min(w5, 2))
        balls_left = 120 - overs_to_balls(overs)
        need = target - score
        st.metric(f"{chasing} win probability", f"{p:.0%}")
        st.write(f"Need **{need}** off **{balls_left}** balls with **{10 - wickets}** wickets in hand"
                 + (f" (required rate {need * 6 / balls_left:.2f})" if balls_left else ""))
        st.progress(p)

        # how the probability would move with the next ball
        if 0 < need and balls_left > 1:
            outcomes = {"dot": (0, 0), "single": (1, 0), "four": (4, 0), "six": (6, 0), "wicket": (0, 1)}
            b = overs_to_balls(overs) + 1
            nxt = f"{b // 6}.{b % 6}"
            rows = []
            for k, (r, w) in outcomes.items():
                if wickets + w > 9:
                    continue
                q = wp.predict(target, score + r, float(nxt), wickets + w, chasing=chasing,
                               defending=defending, venue=v)
                rows.append({"next ball": k, "win prob": f"{q:.0%}", "change": f"{(q - p) * 100:+.1f} pp"})
            st.write("If the next ball is a...")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_replay:
    states, matches = load_history()
    if states is None:
        st.info("Run `python scripts/build_dataset.py` to enable match replays.")
    else:
        st.caption("Uses the final model, which has seen these matches in training. "
                   "For honest out-of-sample curves see reports/results_wpa.md.")
        um = matches[matches["usable"]].copy()
        season = st.selectbox("Season", sorted(um["season"].unique(), reverse=True))
        sm = um[um["season"] == season].sort_values("date", ascending=False)
        labels = {r.match_id: f"{r.date:%d %b} - {r.chasing_team} chasing {int(r.target)} v {r.batting_first}"
                  for r in sm.itertuples()}
        mid = st.selectbox("Match", list(labels), format_func=labels.get)
        d = states[states["match_id"] == mid].sort_values("k")
        p = np.where(d["terminal"], d["chase_won"], wp.predict_states(d))
        x = (120 - d["balls_left"]) / 6
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(x, p, lw=1.6)
        wk = d["ball_wicket"] == True
        ax.scatter(x[wk], p[wk.values], color="tab:red", s=16, zorder=3, label="wicket")
        ax.axhline(0.5, color="grey", lw=0.6, ls="--")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 20)
        ax.set_xlabel("overs")
        ax.set_ylabel("P(chasing side wins)")
        ax.legend(frameon=False, fontsize=8)
        st.pyplot(fig)
        r = um.set_index("match_id").loc[mid]
        st.write(f"Result: **{r['winner']}** won.")
