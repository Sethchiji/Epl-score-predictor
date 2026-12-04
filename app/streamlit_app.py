"""EPL Score Predictor: Streamlit app (Phase 2 version: reads data straight from football-data.co.uk).

In a later phase this will read predictions from BigQuery instead.
Run locally/Colab:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))  # so "src" can be imported
from src.data import BIG_SIX, load_fixtures, load_recent  # noqa: E402
from src.evaluate import summarize, walk_forward  # noqa: E402
from src.model import fit_poisson  # noqa: E402

st.set_page_config(page_title="EPL Score Predictor", page_icon="⚽", layout="wide")


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading match data...")
def get_matches(n_seasons: int) -> pd.DataFrame:
    return load_recent(n_seasons)


@st.cache_data(ttl=3 * 60 * 60, show_spinner="Checking upcoming fixtures...")
def get_fixtures() -> pd.DataFrame:
    return load_fixtures()


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Replaying past matchdays...")
def get_tracker(n_seasons: int, xi: float, shrinkage: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return walk_forward(get_matches(n_seasons), start, end, xi=xi, shrinkage=shrinkage)


@st.cache_resource(show_spinner="Fitting the model...")
def get_model(n_seasons: int, xi: float, shrinkage: float):
    return fit_poisson(get_matches(n_seasons), xi=xi, shrinkage=shrinkage)


st.title("⚽ Premier League Score Predictor")
st.caption("Poisson goals model with time-weighted, shrinkage-regularised team attack/defense strengths. "
           "Trained on all Premier League matches, focused on the Big Six.")

with st.sidebar:
    st.header("Model settings")
    n_seasons = st.slider("Seasons of history", 2, 6, 4)
    half_life = st.slider("Form half-life (days)", 90, 730, 365, step=15,
                          help="How fast old matches lose influence. 365 = a match from a year ago counts half.")
    xi = 0.6931 / half_life
    shrinkage = st.slider("Shrinkage", 0.5, 30.0, 5.0, step=0.5,
                          help="Pulls teams with little data (e.g. newly promoted) toward average. Higher = more cautious.")

matches = get_matches(n_seasons)
model = get_model(n_seasons, xi, shrinkage)
st.sidebar.write(f"Trained on **{len(matches):,}** matches up to **{model.as_of:%d %b %Y}**")
st.sidebar.write(f"Home advantage: **{model.home_advantage:.2f}×** goals")

big_six = [t for t in BIG_SIX if t in model.teams]
tab0, tab1, tab2, tab3 = st.tabs(["Upcoming fixtures", "Results tracker", "Match predictor", "Team ratings"])

with tab0:
    st.subheader("Next Premier League fixtures")
    try:
        fx = get_fixtures()
    except Exception as exc:  # site down or format changed: don't break the rest of the app
        fx = None
        st.warning(f"Couldn't load the fixtures file right now ({exc}). The other tabs still work.")
    if fx is not None and fx.empty:
        st.info("No Premier League fixtures in the upcoming-fixtures file yet. It only covers the next few days "
                "of matches, so the next round appears shortly before matchday. Meanwhile, use the "
                "**Match predictor** tab for any matchup.")
    elif fx is not None:
        known = fx["HomeTeam"].isin(model.teams) & fx["AwayTeam"].isin(model.teams)
        preds = model.predict_fixtures(fx[known]).set_index(fx[known].index)
        table = pd.concat([fx[known][["Date"] + (["Time"] if "Time" in fx.columns else [])], preds], axis=1)
        if {"B365H", "B365D", "B365A"}.issubset(fx.columns):
            inv = 1 / fx.loc[known, ["B365H", "B365D", "B365A"]].astype(float)
            table["bookie_home"] = (inv["B365H"] / inv.sum(axis=1)).values
        if {"B365>2.5", "B365<2.5"}.issubset(fx.columns):
            inv_o = 1 / fx.loc[known, "B365>2.5"].astype(float)
            inv_u = 1 / fx.loc[known, "B365<2.5"].astype(float)
            table["bookie_over"] = (inv_o / (inv_o + inv_u)).values
        table["big_six"] = table["home_team"].isin(BIG_SIX) | table["away_team"].isin(BIG_SIX)
        only_big6 = st.toggle("Big Six matches only", value=False)
        if only_big6:
            table = table[table["big_six"]]
        cols = ["Date"] + (["Time"] if "Time" in table.columns else []) + [
            "home_team", "away_team", "p_home", "p_draw", "p_away", "p_over_2_5", "p_btts", "predicted_score"]
        labels = {"home_team": "Home", "away_team": "Away", "p_home": "Home win", "p_draw": "Draw",
                  "p_away": "Away win", "p_over_2_5": "Over 2.5", "p_btts": "BTTS",
                  "predicted_score": "Predicted score"}
        for extra in ("bookie_home", "bookie_over"):
            if extra in table.columns:
                cols.append(extra)
        fmt = {c: "{:.0%}" for c in ["p_home", "p_draw", "p_away", "p_over_2_5", "p_btts",
                                     "bookie_home", "bookie_over"] if c in cols}
        fmt["Date"] = lambda d: d.strftime("%a %d %b")
        st.dataframe(
            table[cols].style.format(fmt).apply(
                lambda r: ["font-weight: bold" if table.loc[r.name, "big_six"] else "" for _ in r], axis=1),
            width="stretch", hide_index=True,
            column_config={**{k: st.column_config.Column(v) for k, v in labels.items()},
                           "bookie_home": st.column_config.Column("Bet365 home %",
                           help="Bet365's home-win probability (margin removed), for comparison"),
                           "bookie_over": st.column_config.Column("Bet365 over 2.5 %",
                           help="Bet365's over 2.5 goals probability (margin removed), for comparison")},
        )
        st.caption("**Bold** = Big Six involved. Predicted score = the most likely scoreline for the most likely "
                   "result. The Bet365 columns show the bookmaker's implied chances (margin removed) for comparison.")
        if (~known).any():
            st.caption("Skipped (team not in training data): " +
                       ", ".join(f"{h} vs {a}" for h, a in zip(fx.loc[~known, "HomeTeam"], fx.loc[~known, "AwayTeam"])))

with tab1:
    st.subheader("How did the model do?")
    st.caption("For every past matchday, the model is refit using only matches played before that day, "
               "so each prediction uses exactly what was known before kickoff. Then it's compared with the real result.")
    c1, c2 = st.columns([2, 1])
    period = c1.radio("Period", ["Last 7 days", "Last 30 days", "Season to date", "Custom"], horizontal=True)
    last_result = matches["Date"].max()
    if period == "Custom":
        rng = c1.date_input("Date range", value=(last_result - pd.Timedelta(days=14), last_result),
                            max_value=last_result)
        if isinstance(rng, (tuple, list)):   # while picking, only the first date may be chosen yet
            start, end = (rng[0], rng[-1]) if rng else (last_result, last_result)
        else:
            start, end = rng, rng
    elif period == "Season to date":
        season_start = matches.loc[matches["season"] == matches["season"].max(), "Date"].min()
        start, end = season_start, last_result
    else:
        days = 7 if period == "Last 7 days" else 30
        start, end = last_result - pd.Timedelta(days=days - 1), last_result
    only_big6_t = c2.toggle("Big Six matches only", value=False, key="tracker_big6")
    st.caption(f"Results available up to **{last_result:%a %d %b %Y}** (football-data.co.uk usually adds "
               "results within a day or two).")

    tracked = get_tracker(n_seasons, xi, shrinkage, pd.Timestamp(start), pd.Timestamp(end))
    if not tracked.empty and only_big6_t:
        tracked = tracked[tracked["home_team"].isin(BIG_SIX) | tracked["away_team"].isin(BIG_SIX)]
    if tracked.empty:
        st.info("No completed matches in this period yet. Try a longer period.")
    else:
        sm = summarize(tracked)
        n = sm["matches"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Results correct", f"{sm['result_correct']}/{n}", f"{sm['result_correct'] / n:.0%}", delta_color="off")
        k2.metric("Exact score correct", f"{sm['score_correct']}/{n}", f"{sm['score_correct'] / n:.0%}", delta_color="off")
        k3.metric("Over/under 2.5 correct", f"{sm['over_2_5_correct']}/{n}", f"{sm['over_2_5_correct'] / n:.0%}",
                  delta_color="off")
        k4.metric("BTTS correct", f"{sm['btts_correct']}/{n}", f"{sm['btts_correct'] / n:.0%}", delta_color="off")

        notes = [f"If the model's probabilities are accurate, it should get about **{sm['expected_result_correct']:.1f}** "
                 f"of these {n} results right, so compare that with **{sm['result_correct']}**."]
        if sm.get("bookie_matches"):
            notes.append(f"**Benchmark:** backing Bet365's favourite got **{sm['bookie_result_correct']}/{sm['bookie_matches']}** "
                         f"right (model: {sm['model_result_correct_same']}/{sm['bookie_matches']} on the same matches). "
                         f"Log loss, which scores the probabilities themselves (lower is better): model "
                         f"**{sm['model_log_loss_same']:.3f}** vs Bet365 **{sm['bookie_log_loss']:.3f}**.")
        for note in notes:
            st.markdown(note)

        tick = lambda ok: "✅" if ok else "❌"  # noqa: E731
        res_name = {"H": "Home", "D": "Draw", "A": "Away"}
        view = pd.DataFrame({
            "Date": tracked["Date"].dt.strftime("%a %d %b"),
            "Home": tracked["home_team"],
            "Away": tracked["away_team"],
            "Prediction": [f"{res_name[r]} {max(h, d, a):.0%}" for r, h, d, a in
                           zip(tracked["predicted_result"], tracked["p_home"], tracked["p_draw"], tracked["p_away"])],
            "Predicted score": tracked["predicted_score"],
            "Actual score": tracked["actual_score"],
            "Result": tracked["result_correct"].map(tick),
            "Score": tracked["score_correct"].map(tick),
            "Over 2.5": [f"{'Over' if p > 0.5 else 'Under'} {max(p, 1 - p):.0%} {tick(ok)}"
                         for p, ok in zip(tracked["p_over_2_5"], tracked["over_2_5_correct"])],
            "BTTS": [f"{'Yes' if p > 0.5 else 'No'} {max(p, 1 - p):.0%} {tick(ok)}"
                     for p, ok in zip(tracked["p_btts"], tracked["btts_correct"])],
        })
        st.dataframe(view.iloc[::-1], width="stretch", hide_index=True)

        if tracked["Date"].nunique() > 3:
            weekly = (tracked.assign(week=tracked["Date"].dt.to_period("W").dt.start_time)
                      .groupby("week")["result_correct"].agg(correct="sum", total="size").reset_index())
            weekly["wrong"] = weekly["total"] - weekly["correct"]
            fig = px.bar(weekly, x="week", y=["correct", "wrong"], barmode="stack",
                         labels={"week": "Week starting", "value": "Matches", "variable": ""},
                         color_discrete_map={"correct": "#2e9e5b", "wrong": "#c94c4c"},
                         title="Results predicted correctly, by week")
            st.plotly_chart(fig, width="stretch")
        st.caption("Why draws are usually ❌: a draw is rarely the single most likely result (it tops out around "
                   "25-30%), so the model, like the bookmakers, almost never picks it, even though about a quarter "
                   "of matches end level.")

with tab2:
    st.subheader("Predict any match")
    c1, c2 = st.columns(2)
    default_home = model.teams.index(big_six[0]) if big_six else 0
    home = c1.selectbox("Home team", model.teams, index=default_home)
    away_options = [t for t in model.teams if t != home]
    away = c2.selectbox("Away team", away_options,
                        index=away_options.index(big_six[1]) if len(big_six) > 1 and big_six[1] in away_options else 0)
    p = model.predict_match(home, away)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{home} win", f"{p['p_home']:.0%}")
    m2.metric("Draw", f"{p['p_draw']:.0%}")
    m3.metric(f"{away} win", f"{p['p_away']:.0%}")
    m4.metric("Predicted score", p["predicted_score"], f"{p['p_predicted_score']:.0%} chance", delta_color="off")
    st.caption(f"Single most likely exact score: **{p['most_likely_score']}** ({p['p_most_likely_score']:.0%}). "
               "The predicted score is the most likely scoreline for the most likely result.")

    mat = model.score_matrix(home, away, max_goals=5)
    fig = px.imshow(mat, text_auto=".1%", color_continuous_scale="Greens", aspect="auto",
                    labels={"x": f"{away} goals", "y": f"{home} goals", "color": "Probability"})
    st.plotly_chart(fig, width="stretch")

    st.markdown("##### Goals markets")
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Both teams score", f"{p['p_btts']:.0%}")
    g2.metric("Over 2.5 goals", f"{p['p_over_2_5']:.0%}")
    g3.metric("Expected total goals", f"{p['exp_total_goals']:.2f}")
    g4.metric("Double chance (home or draw)", f"{p['p_home_or_draw']:.0%}")
    markets = pd.DataFrame({
        "Market": ["Over 1.5 goals", "Over 2.5 goals", "Over 3.5 goals", "Both teams to score",
                   f"{home} to score", f"{home} 2+ goals", f"{home} clean sheet",
                   f"{away} to score", f"{away} 2+ goals", f"{away} clean sheet",
                   f"{home} or draw", f"{away} or draw"],
        "Probability": [p["p_over_1_5"], p["p_over_2_5"], p["p_over_3_5"], p["p_btts"],
                        p["p_home_over_0_5"], p["p_home_over_1_5"], p["p_home_clean_sheet"],
                        p["p_away_over_0_5"], p["p_away_over_1_5"], p["p_away_clean_sheet"],
                        p["p_home_or_draw"], p["p_away_or_draw"]],
    })
    markets["Fair odds"] = 1 / markets["Probability"]
    st.dataframe(markets.style.format({"Probability": "{:.0%}", "Fair odds": "{:.2f}"}),
                 width="stretch", hide_index=True)
    st.caption("Fair odds = 1 / probability, with no bookmaker margin. These are model estimates, not betting advice: "
               "see the README for how the model compares with bookmaker odds.")

with tab3:
    st.subheader("Team strength ratings")
    st.caption("Attack: goals scored vs. an average team (higher is better). "
               "Defense: goals conceded vs. average (lower is better).")
    ratings = model.team_ratings()
    st.dataframe(ratings.rename(columns={"attack": "Attack", "defense": "Defense", "net_rating": "Net rating"}),
                 width="stretch")
    fig = px.scatter(ratings.reset_index(names="team"), x="attack", y="defense", text="team",
                     labels={"attack": "Attack (higher = better)", "defense": "Defense (lower = better)"})
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, width="stretch")

st.caption("Data: football-data.co.uk · Model: time-weighted Poisson with ridge shrinkage")
