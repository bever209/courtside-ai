from google.adk.tools.agent_tool import AgentTool

from courtside.scout.agent import build_agents


def test_agent_tree():
    root = build_agents(model="gemini-2.5-flash")
    assert root.name == "scout_coordinator"
    names = {getattr(t, "name", getattr(t, "__name__", "")) for t in root.tools}
    assert {"stats_analyst", "matchup_analyst", "news_scout", "data_quality_summary"} <= names
    specialists = {t.agent.name: t.agent for t in root.tools if isinstance(t, AgentTool)}
    stats_tools = {f.__name__ for f in specialists["stats_analyst"].tools}
    assert stats_tools == {"describe_schema", "run_sql", "find_player"}
    assert len(specialists["news_scout"].tools) == 1  # google_search must be alone


def test_stats_agent_gets_schema_up_front(sample_db):
    from courtside.scout.agent import build_stats_agent
    a = build_stats_agent(model="gemini-2.5-flash")
    assert "mart.player_season(" in a.instruction and "{schema}" not in a.instruction
