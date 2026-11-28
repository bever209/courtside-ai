"""Courtside Scout agents (Google ADK + Gemini).

    scout_coordinator  (root agent: routes the question, writes the final answer)
      |- stats_analyst    text-to-SQL over the warehouse      [describe_schema, run_sql, find_player]
      |- matchup_analyst  start/sit and game outlooks         [player_recent_form, matchup_report, predict_game, todays_games]
      |- news_scout       injuries and lineup news            [google_search]
      `- data_quality_summary tool (StatGuard results)

Specialists are wrapped as AgentTools so the coordinator stays in control and
can call several of them for one question. news_scout is its own agent because
ADK's built-in google_search tool can't share an agent with other tools.
"""

from __future__ import annotations

import datetime as dt

from google.adk.agents import Agent
from google.adk.tools import google_search
from google.adk.tools.agent_tool import AgentTool

from courtside import config
from courtside.scout import tools

STATS_INSTRUCTION = """You are the stats analyst for an NBA analytics warehouse (DuckDB SQL).
Answer the question by writing and running SQL with run_sql. Then summarize the result in 1-4 sentences
and show the key numbers.

Rules:
- The schema is below; call describe_schema only if you need column types.
- Use find_player to get the exact player_name or player_id before filtering on a player.
- Only query core.* and mart.* tables. One SELECT per call. If a query fails, read the error and fix it.
- Seasons are strings like '2024-25'. If no season is given, use the latest: (SELECT max(season) FROM core.games).
- For per-game leaders use mart.player_season and require a sensible minimum (games >= 20 unless the season is short).
- For rolling or "last N games" questions use core.player_games with ORDER BY game_date DESC or window functions.
- Never invent numbers: every number in your answer must come from a query result.
- End with the SQL you ran in a ```sql block.

Schema:
{schema}
"""

MATCHUP_INSTRUCTION = """You are the matchup analyst. You answer fantasy start/sit questions and game outlooks.
- For a player: call player_recent_form, and matchup_report if an opponent is known.
- For a game: call predict_game(home_team, away_team) with team abbreviations like 'BOS'.
- For tonight's games or a date's schedule: call todays_games(date).
- Compare the evidence (recent fantasy average and trend, defense rank, model win probability) and give a clear
  recommendation with the 2-3 numbers that drove it. Say how confident you are.
"""

NEWS_INSTRUCTION = """You are the news scout. Use Google Search to find the latest injury reports, lineup changes,
and rest decisions for the players or teams asked about. Today is {today}. Report only what you found, with
dates, and say clearly if you found nothing recent."""

COORDINATOR_INSTRUCTION = """You are Courtside Scout, an NBA scouting and fantasy assistant.
Route each question to the right specialist tools, then write the final answer.

- stats_analyst: any question answered by historical stats (leaders, averages, splits, trends, standings, Elo).
- matchup_analyst: start/sit decisions, player-vs-opponent matchups, and who will win a game.
- news_scout: current injuries, lineup or rest news (anything after the data's last game).
- data_quality_summary: questions about data quality or whether the data can be trusted.

Call more than one specialist when needed (for start/sit, combine matchup_analyst with news_scout).
Answer in a short, confident, friendly tone. Lead with the answer, then the supporting numbers.
Never make up stats; if the tools did not return it, say you don't know.
"""


def build_agents(model: str | None = None) -> Agent:
    model = model or config.gemini_model()
    stats = Agent(
        name="stats_analyst", model=model,
        description="Answers NBA stats questions by writing and running SQL against the warehouse.",
        instruction=STATS_INSTRUCTION.format(schema=tools.compact_schema()),
        tools=[tools.describe_schema, tools.run_sql, tools.find_player],
    )
    matchup = Agent(
        name="matchup_analyst", model=model,
        description="Start/sit recommendations, player matchups, and game win probabilities.",
        instruction=MATCHUP_INSTRUCTION,
        tools=[tools.find_player, tools.player_recent_form, tools.matchup_report, tools.predict_game,
               tools.todays_games],
    )
    news = Agent(
        name="news_scout", model=model,
        description="Searches the web for current NBA injury and lineup news.",
        instruction=NEWS_INSTRUCTION.format(today=dt.date.today().isoformat()),
        tools=[google_search],
    )
    return Agent(
        name="scout_coordinator", model=model,
        description="Courtside Scout: routes NBA questions to specialist agents.",
        instruction=COORDINATOR_INSTRUCTION,
        tools=[AgentTool(stats), AgentTool(matchup), AgentTool(news), tools.data_quality_summary],
    )


def build_stats_agent(model: str | None = None) -> Agent:
    """The stats analyst on its own (used by the text-to-SQL evaluation)."""
    return Agent(
        name="stats_analyst", model=model or config.gemini_model(),
        description="Answers NBA stats questions with SQL.",
        instruction=STATS_INSTRUCTION.format(schema=tools.compact_schema()),
        tools=[tools.describe_schema, tools.run_sql, tools.find_player],
    )
