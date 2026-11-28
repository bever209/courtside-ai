"""Entry point for `adk web agents` / `adk run agents/courtside_scout`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from courtside.scout.agent import build_agents  # noqa: E402

root_agent = build_agents()
