"""Courtside AI dashboard. Run with `courtside dashboard` or `streamlit run dashboard/app.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from courtside import config, db  # noqa: E402

st.set_page_config(page_title="Courtside AI", page_icon="🏀", layout="wide")


@st.cache_data(ttl=300)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = db.connect(read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


if not config.db_path().exists():
    st.error("No warehouse found. Run `courtside run-all` (or `courtside run-all --sample`) first.")
    st.stop()

seasons = q("SELECT DISTINCT season FROM core.games ORDER BY season DESC")["season"].tolist()
st.sidebar.title("🏀 Courtside AI")
season = st.sidebar.selectbox("Season", seasons)
st.sidebar.caption(f"Warehouse: `{config.db_path().name}`")

tab_overview, tab_quality, tab_model, tab_players, tab_scout = st.tabs(
    ["Overview", "Data quality (StatGuard)", "Forecaster", "Players", "Ask Scout"])

# ---------------- Overview ----------------
with tab_overview:
    g = q("SELECT count(*) n, avg(home_pts + away_pts) total, avg(home_won::INT) home FROM core.games WHERE season = ?", (season,))
    p = q("SELECT count(DISTINCT player_id) n FROM core.player_games WHERE season = ?", (season,))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Games", f"{int(g.n[0]):,}")
    c2.metric("Players", f"{int(p.n[0]):,}")
    c3.metric("Avg total points", f"{g.total[0]:.1f}")
    c4.metric("Home win rate", f"{g.home[0]:.1%}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Standings")
        st.dataframe(q("SELECT team_abbr AS team, wins, losses, win_pct, avg_margin FROM mart.standings "
                       "WHERE season = ? ORDER BY win_pct DESC", (season,)), hide_index=True, height=420)
    with right:
        st.subheader("Elo through the season")
        teams = q("SELECT team_abbr FROM mart.standings WHERE season = ? ORDER BY win_pct DESC", (season,))["team_abbr"].tolist()
        pick = st.multiselect("Teams", teams, default=teams[:4])
        elo = q("""SELECT g.game_date, t.team_abbr, e.elo_post AS elo FROM mart.elo e
                   JOIN core.games g USING (game_id) JOIN core.teams t USING (team_id)
                   WHERE g.season = ? ORDER BY g.game_date""", (season,))
        if pick:
            st.plotly_chart(px.line(elo[elo.team_abbr.isin(pick)], x="game_date", y="elo", color="team_abbr",
                                    labels={"game_date": "", "elo": "Elo", "team_abbr": "Team"}), width="stretch")

# ---------------- Data quality ----------------
with tab_quality:
    runs = q("SELECT * FROM ops.validation_runs ORDER BY run_at DESC")
    if runs.empty:
        st.info("No validation runs yet. Run `courtside validate`.")
    else:
        last = runs.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rules checked", int(last.rules_total))
        c2.metric("Errors", int(last.errors))
        c3.metric("Warnings", int(last.warnings))
        c4.metric("Rows checked", f"{int(last.rows_checked):,}")
        res = q("SELECT rule, category, severity, failing_rows, passed, description, sample_json "
                "FROM ops.validation_results WHERE run_id = ? ORDER BY passed, severity, rule", (last.run_id,))
        res["status"] = res.apply(lambda r: "✅ pass" if r.passed else ("⛔ error" if r.severity == "error" else "⚠️ warn"), axis=1)
        st.dataframe(res[["status", "rule", "category", "failing_rows", "description"]], hide_index=True, width="stretch")
        failing = res[~res.passed]
        if not failing.empty:
            st.subheader("Failing rows")
            rule = st.selectbox("Rule", failing.rule.tolist())
            sample = json.loads(failing.set_index("rule").loc[rule, "sample_json"])
            st.dataframe(pd.DataFrame(sample), hide_index=True, width="stretch")
        by_cat = res.groupby("category").agg(rules=("rule", "count"), failing=("passed", lambda s: int((~s).sum()))).reset_index()
        st.plotly_chart(px.bar(by_cat, x="category", y=["rules", "failing"], barmode="group",
                               labels={"value": "Rules", "category": "", "variable": ""}), width="stretch")
        if len(runs) > 1:
            st.subheader("Run history")
            st.dataframe(runs, hide_index=True)

# ---------------- Forecaster ----------------
with tab_model:
    pred = q("SELECT * FROM ops.predictions WHERE season = ?", (season,))
    if pred.empty:
        st.info("No predictions for this season. Run `courtside backtest`.")
    else:
        pred["correct"] = (pred.p_home_win > 0.5) == pred.home_won
        y = pred.home_won.astype(int)
        pred["brier"] = (pred.p_home_win - y) ** 2
        summary = pred.groupby("model").agg(games=("game_id", "count"), accuracy=("correct", "mean"),
                                            brier=("brier", "mean")).reset_index().sort_values("brier")
        st.subheader("Walk-forward backtest")
        st.dataframe(summary.style.format({"accuracy": "{:.1%}", "brier": "{:.3f}"}), hide_index=True)

        lg = pred[pred.model == "margin_v2"].copy()
        lg["bucket"] = (lg.p_home_win * 10).clip(0, 9.999).astype(int) / 10 + 0.05
        cal = lg.groupby("bucket").agg(predicted=("p_home_win", "mean"), actual=("home_won", "mean"), games=("game_id", "count")).reset_index()
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line=dict(dash="dash", color="gray")))
            fig.add_trace(go.Scatter(x=cal.predicted, y=cal.actual, mode="markers+lines", name="margin_v2 (main)",
                                     marker=dict(size=cal.games.clip(upper=400) / 15 + 5)))
            fig.update_layout(title="Calibration", xaxis_title="Predicted home win %", yaxis_title="Actual home win %")
            st.plotly_chart(fig, width="stretch")
        with right:
            roll = pred.sort_values("game_date").copy()
            roll["rolling_acc"] = roll.groupby("model")["correct"].transform(lambda s: s.rolling(100, min_periods=30).mean())
            st.plotly_chart(px.line(roll, x="game_date", y="rolling_acc", color="model",
                                    title="Rolling accuracy (last 100 games)",
                                    labels={"rolling_acc": "Accuracy", "game_date": ""}), width="stretch")
        st.subheader("Biggest misses")
        miss = lg.assign(miss=(lg.p_home_win - y.loc[lg.index]).abs()).nlargest(10, "miss")
        st.dataframe(miss[["game_date", "away_team", "home_team", "p_home_win", "home_won"]], hide_index=True)

# ---------------- Players ----------------
with tab_players:
    leaders = q("SELECT player_name, team_abbr, games, pts, reb, ast, stl, blk, fg3_pct, fantasy_pts "
                "FROM mart.player_season WHERE season = ? AND games >= 15 ORDER BY fantasy_pts DESC", (season,))
    st.subheader("Fantasy leaders")
    st.dataframe(leaders.head(50), hide_index=True, width="stretch")
    name = st.selectbox("Player", leaders.player_name.tolist())
    if name:
        form = q("SELECT game_date, opp_abbr, pts, reb, ast, fantasy_pts, fantasy_l10 FROM mart.player_form "
                 "WHERE player_name = ? AND season = ? ORDER BY game_date", (name, season))
        fig = go.Figure()
        fig.add_trace(go.Bar(x=form.game_date, y=form.fantasy_pts, name="Fantasy points", opacity=0.45))
        fig.add_trace(go.Scatter(x=form.game_date, y=form.fantasy_l10, name="10-game average", mode="lines"))
        fig.update_layout(title=f"{name}: game-by-game fantasy points", xaxis_title="", yaxis_title="Fantasy points")
        st.plotly_chart(fig, width="stretch")

# ---------------- Ask Scout ----------------
with tab_scout:
    st.subheader("Ask Courtside Scout")
    st.caption("Multi-agent assistant built with Google ADK + Gemini: stats analyst (text-to-SQL), "
               "matchup analyst, and news scout (Google Search).")
    if not config.has_gemini_key():
        st.warning("Set GOOGLE_API_KEY in your .env to chat with the agents.")
    else:
        from courtside.scout import agent as scout_agent
        from courtside.scout import chat

        if "history" not in st.session_state:
            st.session_state.history = []
        for role, text in st.session_state.history:
            st.chat_message(role).markdown(text)
        if prompt := st.chat_input("e.g. Who are the best bench scorers over the last 10 games?"):
            st.chat_message("user").markdown(prompt)
            with st.spinner("Scouting..."):
                answer = chat.ask(scout_agent.build_agents(), prompt)
            st.chat_message("assistant").markdown(answer)
            st.session_state.history += [("user", prompt), ("assistant", answer)]
