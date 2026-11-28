"""Run an ADK agent on a single question and return its final text answer."""

from __future__ import annotations

import asyncio
import uuid

from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types

from courtside import config

APP = "courtside"


async def ask_async(agent: Agent, question: str) -> str:
    if not config.has_gemini_key():
        raise RuntimeError("Set GOOGLE_API_KEY (see .env.example) to use the Scout agents.")
    runner = InMemoryRunner(agent=agent, app_name=APP)
    session = await runner.session_service.create_session(app_name=APP, user_id="cli", session_id=uuid.uuid4().hex)
    msg = types.Content(role="user", parts=[types.Part(text=question)])
    answer = ""
    async for event in runner.run_async(user_id="cli", session_id=session.id, new_message=msg):
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(p.text or "" for p in event.content.parts)
    await runner.close()
    return answer.strip()


def ask(agent: Agent, question: str) -> str:
    return asyncio.run(ask_async(agent, question))
