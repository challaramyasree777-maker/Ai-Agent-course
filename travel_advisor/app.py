"""Chainlit interface for the Travel Advisor multi-agent application."""

import os
import sys
from hmac import compare_digest
from pathlib import Path
from uuid import uuid4

import chainlit as cl
from agents import SQLiteSession

_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from travel_advisor.guardrails import TravelConversationState  # noqa: E402
from travel_advisor.service import run_travel_request  # noqa: E402


@cl.on_chat_start
async def on_chat_start() -> None:
    conversation_id = cl.user_session.get("id") or str(uuid4())
    cl.user_session.set("travel_conversation_id", str(conversation_id))
    cl.user_session.set(
        "travel_session",
        SQLiteSession(f"travel-chat-{conversation_id}"),
    )
    cl.user_session.set("travel_state", TravelConversationState().to_dict())
    await cl.Message(
        content="Welcome! Tell me your destination, dates or trip length, "
        "starting city, and travel preferences. I’ll coordinate itinerary, "
        "research, budget, and transport/stay specialists."
    ).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str) -> cl.User | None:
    expected_username = os.getenv("CHAINLIT_USERNAME", "")
    expected_password = os.getenv("CHAINLIT_PASSWORD", "")
    if (
        expected_username
        and expected_password
        and compare_digest(
            username.encode("utf-8"),
            expected_username.encode("utf-8"),
        )
        and compare_digest(
            password.encode("utf-8"),
            expected_password.encode("utf-8"),
        )
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    return None


@cl.on_message
async def on_message(message: cl.Message) -> None:
    session = cl.user_session.get("travel_session")
    if not isinstance(session, SQLiteSession):
        raise RuntimeError("Travel conversation session was not initialized.")
    state = TravelConversationState.from_dict(cl.user_session.get("travel_state"))

    async def show_activity(label: str, kind: str) -> None:
        step_type = "tool" if kind == "tool" else "run"
        async with cl.Step(name=label, type=step_type) as step:
            step.output = (
                "Delegating to specialist"
                if kind == "tool"
                else "Agent handoff" if kind == "handoff" else "Working"
            )

    response = await run_travel_request(
        message.content,
        session=session,
        state=state,
        on_activity=show_activity,
    )
    if response.state is not None:
        cl.user_session.set("travel_state", response.state.to_dict())
    await cl.Message(content=response.text).send()
