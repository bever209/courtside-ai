# 🏀 Courtside AI

**Agentic NBA analytics: Google ADK scouting agents, SQL data validation, and game forecasting.**

Courtside AI is three connected projects that share one SQL warehouse:

| Project | What it does | Built with |
| --- | --- | --- |
| **Courtside Scout** | Multi-agent assistant that answers NBA and fantasy questions in plain English | Google ADK, Gemini, Google Search grounding, text-to-SQL |
| **StatGuard** | Validates every data load with 21 SQL rules; quarantines bad games; measures itself with error injection | DuckDB SQL, Python, YAML rule engine |
| **Game Forecaster** | Predicts game winners from pre-game info; walk-forward backtest; Gemini-written weekly recap | Elo, scikit-learn, SQL window functions |

![Architecture](docs/images/architecture.png)

---

## Results on real NBA data (2021-22 through 2024-25 regular seasons)

Data: 104,640 player box-score rows and 9,840 team-game rows from two separate `stats.nba.com` endpoints.

**StatGuard**

- 21 rules over 114,480 rows: **0 errors, 3 warning types**.
- Error injection (8 corruption types × 5 games): **100% recall (40/40), 0 false positives** across 2,450 clean games.
- Real things it found in NBA data:
  - **5 neutral-site games** where the NBA lists both teams as away: the Mexico City game (WAS–MIA), the two Paris games (IND–SAS), and the NBA Cup semifinals in Las Vegas. These were first quarantined by a strict home/away rule; they are now recognised as neutral-site games, and Elo applies no home-court advantage to them.
  - **Team turnovers:** the team game log counts team turnovers (e.g. shot-clock violations) that no player is charged with, so team TOV exceeds the player sum in about half of games. The cross-source rule checks `team TOV ≥ player TOV` instead of equality.
  - **3 games** where player minutes add up to 244 instead of 240, and **2 games** where player plus-minus doesn't add up to 5× the team margin. These are real inconsistencies between the NBA's own endpoints.

**Game Forecaster**: every candidate is retrained weekly and scored on the *same* 2,460 games (2023-24 and 2024-25), training on all earlier games (`courtside experiment`).

| Model | Accuracy | Brier score | Log loss |
| --- | --- | --- | --- |
| **v2: margin model + availability + season-to-date rating** | **68.2%** | **0.206** | **0.598** |
| Logistic, all features | 67.2% | 0.206 | 0.598 |
| v1: logistic on Elo + rolling form + rest | 66.4% | 0.210 | 0.606 |
| Gradient boosting, all features | 67.2% | 0.211 | 0.611 |
| Elo only | 65.5% | 0.212 | 0.610 |

What moved the needle, from v1 to v2:

1. **Player availability (+1.0 pt accuracy):** each team's value is the sum of its active players' season-to-date game scores, compared with the team's healthy top-9. This captures injuries and rest (on the final day of 2024-25, several teams played with under 50% of their usual talent). Player values use only earlier games; which players suit up is treated as known at tip-off, since lineups and injury reports are public.
2. **Predicting the margin instead of win/loss (+0.8 pt):** ridge regression on the final point margin, turned into a probability with a normal CDF. The margin carries more information than a binary result.
3. **More history and tuned Elo:** four seasons instead of two, and home-court advantage tuned from 100 to 60 Elo points. The classic 100 overstates today's home edge (home teams win about 54%).
4. **Gradient boosting did not beat the linear models**, which is expected with about 5,000 games and a mostly linear signal.
5. **Tried and rejected: opponent-adjusted ratings** (weekly time-decayed ridge, with half-lives of 30, 60 and 120 days) gave no gain over v2. Elo plus season-to-date rating already carry that signal, and the remaining differences (±0.3 pts) are below the ~0.9-pt standard error on 2,460 games.

The model is well calibrated: across all 4,722 backtested games, games it gives 70–80% are won 77% of the time.

**Courtside Scout:** run `courtside eval` with a Gemini key to score the stats agent on the 20-question text-to-SQL benchmark (execution accuracy).

| | |
| --- | --- |
| ![Overview](docs/images/overview.jpg) | ![StatGuard](docs/images/statguard.jpg) |
| ![Forecaster](docs/images/forecaster.jpg) | |

---

## Quick start

```bash
git clone <this repo> && cd courtside-ai
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,dev]"

# Option A: real NBA data (about a minute; responses are cached in data/cache)
courtside run-all --season 2023-24 --season 2024-25

# Option B: fully offline synthetic league
courtside run-all --sample

courtside dashboard            # Streamlit dashboard
```

To use the agents, get a free Gemini key at <https://aistudio.google.com/apikey>:

```bash
cp .env.example .env           # then paste your key into GOOGLE_API_KEY
courtside ask "Who are the best bench scorers per 36 minutes over the last 10 games?"
courtside ask "Should I start Jalen Brunson or Tyrese Haliburton tonight?"
adk web agents                 # Google ADK's built-in dev UI
courtside eval                 # text-to-SQL benchmark
```

### All commands

| Command | What it does |
| --- | --- |
| `courtside ingest [--season S] [--sample]` | Load raw data (nba_api or synthetic) |
| `courtside validate [--explain]` | Run StatGuard, quarantine bad games, rebuild core/mart tables; `--explain` asks Gemini why rules failed |
| `courtside inject [--per-type N]` | Plant known errors in a copy of the data and report StatGuard's catch rate |
| `courtside backtest` | Walk-forward backtest vs baselines, with calibration |
| `courtside experiment` | Compare feature sets and models on identical test games |
| `courtside predict HOME AWAY` | Win probability for a matchup, e.g. `courtside predict BOS NYK` |
| `courtside report [--out FILE]` | Weekly model recap (Gemini, with a template fallback) |
| `courtside ask "..."` | Ask the multi-agent Scout |
| `courtside eval [--limit N]` | Text-to-SQL execution accuracy |
| `courtside run-all` | ingest → validate → backtest |
| `courtside dashboard` | Launch Streamlit |

---

## How it works

### Warehouse layers (DuckDB)

| Layer | Tables | Purpose |
| --- | --- | --- |
| `raw` | `player_box`, `team_games` | Data exactly as ingested, from two independent endpoints |
| `ops` | `validation_runs`, `validation_results`, `quarantine`, `predictions` | Pipeline bookkeeping |
| `core` | `games`, `team_games`, `player_games`, `players`, `teams` | Validated data: quarantined games are excluded |
| `mart` | `player_form`, `player_season`, `team_form`, `defense_allowed`, `defense_rankings`, `standings`, `elo`, `elo_latest` | Analysis-ready tables built with window functions |

### StatGuard

Rules live in [`courtside/statguard/rules.yaml`](courtside/statguard/rules.yaml). Each rule is a SQL query that returns the rows that break it. Adding a check means adding one YAML entry.

- **Accounting identities:** `PTS = 2·FGM + 3PM + FTM`, `OREB + DREB = REB`, makes ≤ attempts, team plus-minus = margin.
- **Ranges:** no negative stats, ≤ 6 fouls, minutes fit the game length (48 + 5 per OT).
- **Keys and consistency:** one row per player per game, exactly two teams per game, one winner who scored more.
- **Cross-source:** player sums vs. the separate team log for points, FG, 3P, FT, REB, AST, minutes, and plus-minus (sum = 5 × margin, since five players are on the court).
- **Severity:** `error` quarantines the game so it never reaches `core.*`; `warn` reports only.
- **Self-measurement:** `courtside inject` copies the data, plants 8 kinds of known errors (negative rebounds, duplicate rows, point typos, missing team rows, flipped results, makes > attempts, wrong team IDs, and a subtle one-assist drift), and reports recall and false positives.

### Courtside Scout (Google ADK)

```
scout_coordinator  (root agent: routes the question, writes the answer)
 ├─ stats_analyst    text-to-SQL      → describe_schema, run_sql, find_player
 ├─ matchup_analyst  start/sit, games → player_recent_form, matchup_report, predict_game
 ├─ news_scout       injuries/news    → google_search (Gemini grounding)
 └─ data_quality_summary (StatGuard results)
```

- Specialists are wrapped as `AgentTool`s, so the coordinator can call several of them for one question. For example, start/sit combines matchup data with injury news.
- `news_scout` is its own agent because ADK's built-in `google_search` tool can't share an agent with other tools.
- **Fewer LLM round trips:** the stats agent's instructions include a compact schema of about 780 tokens, so most questions go straight to `run_sql` without a `describe_schema` call first.
- **SQL guardrails ([`sql_guard.py`](courtside/scout/sql_guard.py)):** `sqlglot` parses each query and allows only one `SELECT` over `core`/`mart`. It blocks DDL/DML, `ATTACH`/`COPY`/`PRAGMA`, file-reading table functions (`read_csv`, `'file.csv'`) and `getenv`. The agent's DuckDB connection is also read-only with `enable_external_access = false`, and results are capped at 200 rows.
- **Evaluation ([`eval_questions.yaml`](courtside/scout/eval_questions.yaml)):** 20 questions with gold SQL (lookups, aggregates, joins, window functions such as the longest win streak). Scoring is by *execution*: the agent's last successful query and the gold query are both run, and every gold column must appear in the agent's result.

### Game Forecaster

- **Elo:** FiveThirtyEight-style, with K = 20, home court = 60 (tuned), a margin-of-victory multiplier, 25% regression to the mean between seasons, and no home bonus at neutral sites.
- **Features (SQL):** Elo difference, 10-game rolling offensive/defensive/net rating, season-to-date net rating (shrunk for small samples), rest days, back-to-backs, win %, and **player availability** (`mart.player_value`, `mart.team_availability`). Window frames end one game early (`... AND 1 PRECEDING`), so no game sees its own result. Tests check this.
- **Main model (v2):** ridge regression on point margin, with P(home win) = Φ(margin / σ). v1 (logistic), Elo-only and home-team baselines are kept for comparison.
- **Backtest:** walk forward one week at a time, training on all earlier games, scored with accuracy, Brier score, log loss and calibration.

---

## Project layout

```
courtside/
  config.py, db.py, llm.py, transform.py, pipeline.py, cli.py
  ingest/      nba.py (nba_api + cache), sample.py (synthetic league), common.py
  statguard/   rules.yaml, runner.py, inject.py, explain.py
  forecaster/  elo.py, features.py, model.py, report.py
  scout/       agent.py, tools.py, sql_guard.py, chat.py, evaluate.py, eval_questions.yaml
agents/courtside_scout/   ADK entry point (`adk web agents`)
dashboard/app.py          Streamlit
tests/                    46 tests on synthetic data (no network or API key)
```

## Testing

```bash
pytest -q
```

The tests cover the SQL guard (allowed and blocked queries), every StatGuard rule on clean data, error injection recall, quarantine and neutral-site handling, Elo math, leakage in rolling features, the backtest beating the baseline, all agent tools, the eval comparator, and the agent tree. GitHub Actions runs them on every push.

## Built with AI coding tools

This project was built with AI pair-programming (vibe coding) for scaffolding, boilerplate and the dashboard. The design, the validation rules and the real-data investigations were reviewed by hand. The tests and the real-data results above are the checks that the generated code does what it claims.

## Ideas for next steps

- Move the warehouse to **BigQuery** and deploy Scout on **Vertex AI Agent Engine**.
- Add an injury-report feed so availability is known before lineups are announced.
- Add player positions so matchup analysis can use fantasy points allowed *by position*.
- Schedule a daily in-season refresh with freshness checks and alerts.
- Add play-by-play data for lineup-level analysis.

*Data from stats.nba.com via [`nba_api`](https://github.com/swar/nba_api). For forecasting and analytics, not betting.*
