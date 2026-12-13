#  Courtside AI

**Agentic NBA analytics: Google ADK scouting agents, SQL data validation, and game forecasting.**

**At a glance**

- **Data validation:** 21 SQL rules over 150K real NBA rows caught 40/40 planted errors with 0 false positives, and found real feed errors (a 168-minute game, 11 neutral-site games).
- **Forecasting:** 69.7% accuracy and 0.196 Brier score on a full held-out season (1,230 games), beating an Elo baseline (69.0%, 0.204). Every model parameter is derived from data (maximum likelihood, empirical Bayes, or cross-validation), never from the holdout.
- **Agents:** a Google ADK multi-agent assistant with text-to-SQL behind a parsed, read-only SQL guard.

Courtside AI is three connected projects that share one SQL warehouse:

| Project | What it does | Built with |
| --- | --- | --- |
| **Courtside Scout** | Multi-agent assistant that answers NBA and fantasy questions in plain English | Google ADK, Gemini, Google Search grounding, text-to-SQL |
| **StatGuard** | Validates every data load with 21 SQL rules; quarantines bad games; measures itself with error injection | DuckDB SQL, Python, YAML rule engine |
| **Game Forecaster** | Predicts game winners from pre-game info; walk-forward backtest; Gemini-written weekly recap | Elo, scikit-learn, SQL window functions |

![Architecture](docs/images/architecture.png)

---

## Results on real NBA data (2021-22 through 2026-27 to date)

Data: 137,557 player box-score rows and 12,862 team-game rows (six seasons, current through November 2026) from two separate `stats.nba.com` endpoints. Finished seasons are cached; the in-progress season is always re-fetched.

**StatGuard:**

- 21 rules over 150,419 rows: **0 errors**, 5 warning types.
- Error injection (8 corruption types × 5 games): **100% recall (40/40), 0 false positives** across 6,393 clean games.
- Real things it found in NBA data:
  - **11 neutral-site games** where the NBA lists both teams as away: Mexico City, Paris, Berlin/London (MEM–ORL, Jan 2026) and the NBA Cup semifinals in Las Vegas. These were first quarantined by a strict home/away rule; they are now recognised as neutral-site games, and Elo applies no home-court advantage to them.
  - **A live-season feed error:** Denver's 2026-11-14 game is logged with **168 team minutes** (a game is at least 240), while the player box score sums to 242 and the opponent's row says 240. `core.team_games` **repairs** it from the opponent's row (both teams play the same length) and flags it with `min_repaired`, instead of dropping the game.
  - **Team turnovers:** the team log counts team turnovers (e.g. shot-clock violations) that no player is charged with, so team TOV exceeds the player sum in about half of games. The rule checks `team TOV ≥ player TOV`.
  - **31 games** where player plus-minus doesn't sum to 5× the team margin, 28 of them in 2021–23. The NBA's older data is noticeably messier.

**Game Forecaster:** every candidate is retrained weekly on all earlier games and scored on the *same* test games (`courtside experiment`). 2025-26 is held out: every parameter is tuned on 2021-22 to 2024-25 only, and the main model was chosen on 2023-25.

| Model | 2025-26 holdout (1,230 games) | | 2023-25 (2,460 games) | | 2026-27 to date (281 games) | |
| --- | --- | --- | --- | --- | --- | --- |
| | Accuracy | Brier | Accuracy | Brier | Accuracy | Brier |
| **v2: margin model + availability + season-to-date rating + player ridge rating** | **69.7%** | **0.196** | **67.3%** | **0.203** | 67.3% | 0.207 |
| Logistic, all features | 70.0% | 0.196 | 67.5% | 0.203 | 67.3% | 0.204 |
| v2 without the player ridge rating (previous main model) | 69.7% | 0.198 | 66.9% | 0.205 | 65.5% | 0.212 |
| v1: logistic on Elo + rolling form + rest | 67.9% | 0.204 | 66.6% | 0.209 | 65.5% | 0.210 |
| Elo only | 69.0% | 0.204 | 65.3% | 0.212 | 65.5% | 0.212 |
| Home team always wins | | | | | | 0.248 (all games) |

On the holdout, logistic regression with the same features ties the main model (0.196); the margin model stays the main model because it scored best on the 2023-25 tuning seasons.

Brier score is the metric being optimised: it rewards well-calibrated probabilities. Accuracy only checks which side of 50% a pick falls on, so it moves ±1 pt from noise alone (standard error ≈ 0.9 pt on 2,460 games, ≈ 2.9 pts on 281).

What moved the needle:

1. **Player availability:** each team's value is the sum of its active players' game scores, compared with its full healthy roster. This captures injuries and rest (on the last day of 2024-25, several teams played with under 50% of their usual talent). Values use only earlier games; which players suit up is treated as known at tip-off, since lineups and injury reports are public.
2. **Previous-season priors:** player values used to reset every October, so availability was noise early in a season. Each player's value now starts from last season's average (worth 7.7 games, an empirical-Bayes estimate) and blends toward this season's. When it was added, it cut 2026-27 Brier from 0.219 to 0.212.
3. **Predicting the margin instead of win/loss:** ridge regression on point margin, turned into a probability with a normal CDF.
4. **Player ridge rating (adjusted plus-minus at the game level):** a ridge regression learns every player's contribution to the point margin from who played how many minutes in each game, adjusted for teammates and opponents (`mart.player_rating`). Unlike game score, it credits defense. It is refit every week on earlier games only, and a team's pre-game strength is the sum of the ratings of the players who suit up, weighted by their recent minutes. It improved Brier in all three test periods: −0.0020 ± 0.0012 on the 2025-26 holdout, −0.0023 ± 0.0007 on 2023-25 and −0.0045 ± 0.0022 on 2026-27 (paired standard errors). Also tried in the same round, with no gain: travel distance, time zones, altitude, exponentially weighted form, Platt / t-distribution calibration, and capping blowout margins.
5. **More history and fitted Elo:** six seasons, and Elo's K, home edge and carryover fit by maximum likelihood (home edge 45 points, not the classic 100; home teams win about 55%).
6. **Tried and rejected:** gradient boosting (worse Brier than the linear models with about 6,000 games), opponent-adjusted ratings (time-decayed ridge with half-lives of 30, 60 and 120 days: no gain), and a v2 + logistic ensemble (always landed between the two, within 0.002 Brier).

**Live picks:** `courtside slate` predicts every game on today's real NBA schedule (ScoreboardV3), using actual rest days and back-to-backs, and saves the pre-game picks. `courtside track` grades them against final scores after the next data refresh. That makes it a forward test with no possible leakage.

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

# Option A: real NBA data, the last four seasons including the current one (about a minute)
courtside run-all

# Option B: fully offline synthetic league
courtside run-all --sample

courtside dashboard            # Streamlit dashboard
```

The results above use six seasons. To match them, ingest them explicitly: `courtside ingest -s 2021-22 -s 2022-23 -s 2023-24 -s 2024-25 -s 2025-26 -s 2026-27`, then `courtside validate` and `courtside experiment`.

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
| `courtside tune` | Re-derive every model parameter from 2021-25 data and print the working (changes nothing) |
| `courtside predict HOME AWAY` | Win probability for a matchup, e.g. `courtside predict BOS NYK` |
| `courtside slate [--date D]` | Predict every game on a day's real NBA schedule and save the pre-game picks |
| `courtside track` | Grade saved picks against final scores |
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
| `ops` | `validation_runs`, `validation_results`, `quarantine`, `predictions`, `live_picks` | Pipeline bookkeeping |
| `core` | `games`, `team_games`, `player_games`, `players`, `teams` | Validated data: quarantined games are excluded |
| `mart` | `player_form`, `player_season`, `team_form`, `team_season_form`, `player_value`, `team_availability`, `player_rating`, `defense_allowed`, `defense_rankings`, `standings`, `elo`, `elo_latest` | Analysis-ready tables built with window functions |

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
 ├─ matchup_analyst  start/sit, games → player_recent_form, matchup_report, predict_game, todays_games
 ├─ news_scout       injuries/news    → google_search (Gemini grounding)
 └─ data_quality_summary (StatGuard results)
```

- Specialists are wrapped as `AgentTool`s, so the coordinator can call several of them for one question. For example, start/sit combines matchup data with injury news.
- `news_scout` is its own agent because ADK's built-in `google_search` tool can't share an agent with other tools.
- **Fewer LLM round trips:** the stats agent's instructions include a compact schema of about 780 tokens, so most questions go straight to `run_sql` without a `describe_schema` call first.
- **SQL guardrails ([`sql_guard.py`](courtside/scout/sql_guard.py)):** `sqlglot` parses each query and allows only one `SELECT` over `core`/`mart`. It blocks DDL/DML, `ATTACH`/`COPY`/`PRAGMA`, file-reading table functions (`read_csv`, `'file.csv'`) and `getenv`. The agent's DuckDB connection is also read-only with `enable_external_access = false`, and results are capped at 200 rows.
- **Player-name resolution (retrieve, then rerank):** `rapidfuzz` pulls candidates from the real player table, so the agent can't invent a player. Ties on common first names ("Steph" fits Stephen Curry, Stephon Castle and Lance Stephenson equally) break toward the player with more minutes, a small nickname table handles names letters can't match ("SGA", "Greek Freak"), and a genuinely ambiguous name ("Anthony") returns the candidates so the agent asks instead of guessing.
- **Evaluation ([`eval_questions.yaml`](courtside/scout/eval_questions.yaml)):** 20 questions with gold SQL (lookups, aggregates, joins, window functions such as the longest win streak). Scoring is by *execution*: the agent's last successful query and the gold query are both run, and every gold column must appear in the agent's result.

### Game Forecaster

- **Elo:** FiveThirtyEight-style logistic Elo with their margin-of-victory multiplier. K = 18, home court = 45 and 40% regression to the mean between seasons are fit by maximum likelihood on 2022-25; no home bonus at neutral sites.
- **Features (SQL):** Elo difference, 7-game rolling offensive/defensive/net rating, season-to-date net rating (shrunk for small samples), rest days, back-to-backs, win %, **player availability** (`mart.player_value`, `mart.team_availability`), and the **player ridge rating** of who suits up (`mart.player_rating`, refit weekly on earlier games; a test checks that changing a week's results never changes earlier ratings). Window frames end one game early (`... AND 1 PRECEDING`), so no game sees its own result. Tests check this.
- **Player values** (`mart.player_value`) shrink this season's average game score toward last season's (worth 7.7 games), so they're informative from opening night.
- **Main model (v2):** ridge regression on point margin, with P(home win) = Φ(margin / σ). v1 (logistic), Elo-only and home-team baselines are kept for comparison.
- **How every parameter was chosen (`courtside tune`, fit on 2021-22 to 2024-25 only):**

  | Parameter | Value | Method |
  | --- | --- | --- |
  | Elo K, home edge, carryover | 18, 45, 0.60 | Maximum likelihood (lowest log loss of Elo's pre-game probabilities) |
  | Season-to-date rating shrinkage | 9.0 games | Empirical Bayes: game-to-game variance (218) / variance of true team strength (24.4) |
  | Player prior | 7.7 games | Empirical Bayes: game variance / (season-to-season change + last season's sampling noise) |
  | Minimum games to count a player | 5 (no history), 2 (prior season) | Reliability ≥ 50%: games ≥ σ² / τ² |
  | Rest cap and default | 2 days | Regression: a back-to-back costs 2.9 ± 0.4 points; 3+ days adds nothing significant |
  | Rolling-form window | 7 games | Walk-forward cross-validation on 2023-25 (lowest Brier) |
  | Player ridge rating penalty, half-life | α = 10, 4 years | Cross-validation with the one-standard-error rule |
  | Roster size for availability | 15 | Cross-validation: improves up to the NBA roster limit, flat after |
  | Ridge α, logistic C | 100, 0.1 | Cross-validation with the one-standard-error rule (strongest penalty tied with the best) |

  Most cross-validated choices are within noise of each other (≤ 0.0002 Brier), so the model is not sensitive to them. Changing every hand-picked value to these data-derived ones moved 2023-25 Brier from 0.2052 to 0.2050.
- **Backtest:** walk forward one week at a time, training on all earlier games, scored with accuracy, Brier score, log loss and calibration.

---

## Project layout

```
courtside/
  config.py, db.py, llm.py, transform.py, pipeline.py, cli.py
  ingest/      nba.py (nba_api + cache), sample.py (synthetic league), common.py
  statguard/   rules.yaml, runner.py, inject.py, explain.py
  forecaster/  elo.py, features.py, player_rating.py, model.py, experiments.py, slate.py, tune.py, report.py
  scout/       agent.py, tools.py, sql_guard.py, chat.py, evaluate.py, eval_questions.yaml
agents/courtside_scout/   ADK entry point (`adk web agents`)
dashboard/app.py          Streamlit
tests/                    57 tests on synthetic data (no network or API key)
```

## Testing

```bash
pytest -q
```

The tests cover the SQL guard (allowed and blocked queries), every StatGuard rule on clean data, error injection recall, quarantine and neutral-site handling, Elo math, leakage in rolling features and in the weekly player ratings, the data-derived availability values, the backtest beating the baseline, all agent tools (including player-name ties, nicknames and ambiguous names), the eval comparator, and the agent tree. GitHub Actions runs them on every push.

## Built with AI coding tools

This project was built with AI pair-programming (vibe coding) for scaffolding, boilerplate and the dashboard. The design, the validation rules and the real-data investigations were reviewed by hand. The tests and the real-data results above are the checks that the generated code does what it claims.

## Ideas for next steps

- Move the warehouse to **BigQuery** and deploy Scout on **Vertex AI Agent Engine**.
- Add an injury-report feed so availability for upcoming games reflects who is actually out (slate picks currently assume full strength).
- Add player positions so matchup analysis can use fantasy points allowed *by position*.
- Schedule a daily in-season refresh with freshness checks and alerts.
- Add play-by-play data for lineup-level analysis.

*Data from stats.nba.com via [`nba_api`](https://github.com/swar/nba_api). For forecasting and analytics, not betting.*
