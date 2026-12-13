"""`courtside` command-line interface."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from courtside import config, db, pipeline

app = typer.Typer(help="Courtside AI: agentic NBA analytics.", no_args_is_help=True)
console = Console()
def _default_seasons(n: int = 4) -> list[str]:
    import datetime as dt
    today = dt.date.today()
    start = today.year if today.month >= 10 else today.year - 1  # current season's start year
    return [f"{y}-{str(y + 1)[2:]}" for y in range(start - n + 1, start + 1)]


DEFAULT_SEASONS = _default_seasons()


def _table(df, title: str) -> None:
    t = Table(title=title, show_lines=False)
    for c in df.columns:
        t.add_column(str(c))
    for row in df.itertuples(index=False):
        t.add_row(*[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row])
    console.print(t)


@app.command()
def ingest(
    season: Optional[List[str]] = typer.Option(None, "--season", "-s", help="Season like 2024-25 (repeatable)."),
    sample: bool = typer.Option(False, help="Generate an offline synthetic league instead of calling nba_api."),
    no_cache: bool = typer.Option(False, help="Ignore cached API responses."),
):
    """Load raw data into the warehouse."""
    seasons = season or DEFAULT_SEASONS
    with db.session() as con:
        if sample:
            n_p, n_t = pipeline.ingest_sample(con, seasons)
        else:
            console.print(f"Fetching {', '.join(seasons)} from stats.nba.com ...")
            n_p, n_t = pipeline.ingest_nba(con, seasons, use_cache=not no_cache)
    console.print(f"[green]Loaded {n_p:,} player rows and {n_t:,} team rows into raw.*[/green] ({config.db_path()})")


@app.command()
def validate(explain: bool = typer.Option(False, help="Ask Gemini to explain failing rules.")):
    """Run StatGuard, quarantine bad games, and rebuild core/mart tables."""
    with db.session() as con:
        report, counts = pipeline.validate_and_build(con)
    s = report.summary_frame()
    _table(s[["rule", "category", "severity", "failing_rows", "passed"]], f"StatGuard run {report.run_id}")
    q = report.quarantined_games()
    console.print(f"Rules: {len(s)} | errors: {len(report.errors)} | warnings: {len(report.warnings)} | "
                  f"rows checked: {report.rows_checked:,} | quarantined games: {len(q)}")
    console.print("Built: " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))
    if explain:
        from courtside.statguard import explain as ex
        for rule, text in ex.explain(report).items():
            console.print(f"\n[bold]{rule}[/bold]\n{text}")


@app.command()
def inject(per_type: int = typer.Option(5, help="Errors planted per corruption type."), seed: int = 0):
    """Plant known errors in a copy of the data and measure StatGuard's catch rate."""
    from courtside.statguard import inject as inj

    with db.session(read_only=True) as con:
        rep = inj.evaluate(con, per_type=per_type, seed=seed)
    _table(rep.by_type, "Error injection results")
    console.print(f"Recall: [bold]{rep.recall:.0%}[/bold] | false-positive games: {rep.false_positive_games} "
                  f"(of {rep.clean_games:,} clean games)")


@app.command()
def backtest():
    """Walk-forward backtest of the game model vs baselines."""
    from courtside.forecaster import model

    with db.session() as con:
        res = model.backtest(con)
    _table(res.metrics, "Walk-forward backtest (lower Brier / log loss is better)")
    _table(res.calibration, "Calibration: margin_v2 (main model)")


@app.command()
def experiment():
    """Compare feature sets and models on the same walk-forward test games (last two seasons)."""
    from courtside.forecaster import experiments

    with db.session() as con:
        with console.status("Running experiments (retrains weekly for every candidate)..."):
            df = experiments.compare(con)
    _table(df, "Model experiments: same test games for every candidate")


@app.command()
def tune():
    """Re-derive every forecaster parameter from 2021-22 to 2024-25 data (prints the working; edits nothing)."""
    from courtside.forecaster import tune as t

    with db.session(read_only=True) as con:
        with console.status("Fitting Elo by maximum likelihood..."):
            fit = t.fit_elo(con)
        _table(fit.head(5), "Elo: K, home edge, carryover (lowest log loss)")
        s = t.estimate_shrinkage(con)
        console.print(f"Team rating shrinkage k = {s.team_sigma2:.1f} / {s.team_tau2:.1f} = [bold]{s.team_k:.1f}[/] games")
        console.print(f"Player prior = {s.prior_games:.1f} games; newcomers count after {s.min_games} games; "
                      f"previous season used after {s.min_prev_games} games")
        _table(t.rest_effects(con), "Rest: points vs 2 days off (controlling for Elo and home court)")
        with console.status("Walk-forward cross-validation on 2023-24 and 2024-25..."):
            res = t.cross_validate(con, s)
        for name, (tab, pick) in res.items():
            _table(tab.map(lambda v: f"{v:.5f}" if isinstance(v, float) else str(v)), f"{name}: chosen = {pick}")


@app.command()
def predict(home: str, away: str):
    """Win probability for HOME vs AWAY, e.g. `courtside predict BOS NYK`."""
    from courtside.forecaster import model

    with db.session(read_only=True) as con:
        r = model.predict_matchup(con, home, away)
    console.print(f"[bold]{r['away']} @ {r['home']}[/bold]: home win probability {r['p_home_win']:.0%}, "
                  f"projected margin {r['projected_margin']:+.1f} "
                  f"(Elo only {r['p_elo_only']:.0%}; Elo {r['home_elo']} vs {r['away_elo']})")


@app.command()
def slate(date: Optional[str] = typer.Option(None, help="YYYY-MM-DD (default: today)")):
    """Predict every game on a day's real NBA schedule."""
    import datetime as dt

    import pandas as pd

    from courtside.forecaster import slate as sl

    day = dt.date.fromisoformat(date) if date else dt.date.today()
    with db.session() as con:
        rows = sl.predict(con, day)
        saved = sl.save_picks(con, day, rows)
    if not rows:
        console.print(f"No NBA games on {day}.")
        return
    df = pd.DataFrame(rows)
    df["matchup"] = df["away"] + " @ " + df["home"]
    df["pick"] = df.apply(lambda r: f"{r.favorite} {max(r.p_home_win, 1 - r.p_home_win):.0%}", axis=1)
    df["margin"] = df["projected_margin"].map(lambda m: f"{m:+.1f}")
    df["rest (H/A)"] = df.apply(lambda r: f"{r.home_rest_days}/{r.away_rest_days}", axis=1)
    _table(df[["matchup", "status", "pick", "margin", "rest (H/A)"]], f"Courtside picks for {day}")
    if saved:
        console.print(f"Saved {saved} pre-game picks; run `courtside track` after the games to grade them.")


@app.command()
def track():
    """Grade saved pre-game picks against final results (refresh data first with `courtside run-all`)."""
    from courtside.forecaster import slate as sl

    with db.session(read_only=True) as con:
        df = sl.grade(con)
    if df.empty:
        console.print("No graded picks yet: run `courtside slate` before games, then refresh data after.")
        return
    _table(df, "Live picks: graded")
    console.print(f"Record: [bold]{int(df.correct.sum())}-{int((~df.correct).sum())}[/bold] ({df.correct.mean():.0%})")


@app.command()
def report(out: Optional[Path] = typer.Option(None, help="Also write the recap to this Markdown file.")):
    """Weekly model recap (written by Gemini when GOOGLE_API_KEY is set)."""
    from courtside.forecaster import report as rep

    with db.session(read_only=True) as con:
        text = rep.weekly(con)
    console.print(Markdown(text))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)


@app.command()
def ask(question: str):
    """Ask Courtside Scout a question (needs GOOGLE_API_KEY)."""
    from courtside.scout import agent, chat

    with console.status("Scouting..."):
        answer = chat.ask(agent.build_agents(), question)
    console.print(Markdown(answer))


@app.command("eval")
def eval_agent(limit: Optional[int] = typer.Option(None, help="Only run the first N questions.")):
    """Score the stats analyst's text-to-SQL on the benchmark (needs GOOGLE_API_KEY)."""
    from courtside.scout import evaluate

    with console.status("Running benchmark..."):
        df = evaluate.run(limit)
    _table(df[["id", "type", "correct", "sql_calls", "error"]], "Text-to-SQL execution accuracy")
    console.print(f"Accuracy: [bold]{df['correct'].mean():.0%}[/bold] ({int(df['correct'].sum())}/{len(df)})")
    console.print(df.groupby("type")["correct"].mean().to_string())


@app.command("run-all")
def run_all(
    season: Optional[List[str]] = typer.Option(None, "--season", "-s"),
    sample: bool = typer.Option(False, help="Use the offline synthetic league."),
):
    """Ingest, validate, build, and backtest in one go."""
    ingest(season=season, sample=sample, no_cache=False)
    validate(explain=False)
    backtest()


@app.command()
def dashboard():
    """Launch the Streamlit dashboard."""
    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


if __name__ == "__main__":
    app()
