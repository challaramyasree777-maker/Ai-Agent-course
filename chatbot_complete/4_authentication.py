import chainlit as cl
import dotenv
import os
from hmac import compare_digest

from openai.types.responses import ResponseTextDeltaEvent

from agents import Runner, SQLiteSession
from travel_agent import travel_agent

dotenv.load_dotenv()


@cl.on_chat_start
async def on_chat_start():
    session = SQLiteSession("conversation_history")
    cl.user_session.set("agent_session", session)


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    result = Runner.run_streamed(travel_agent, message.content, session=session)

    msg = cl.Message(content="")
    async for event in result.stream_events():
        # Stream final message text to screen
        if event.type == "raw_response_event" and isinstance(
            event.data, ResponseTextDeltaEvent
        ):
            await msg.stream_token(token=event.data.delta)

        elif (
            event.type == "raw_response_event"
            and hasattr(event.data, "item")
            and hasattr(event.data.item, "type")
            and event.data.item.type == "function_call"
            and len(event.data.item.arguments) > 0
        ):
            with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                step.input = event.data.item.arguments

    await msg.update()

@cl.password_auth_callback
def auth_callback(username: str, password: str):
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