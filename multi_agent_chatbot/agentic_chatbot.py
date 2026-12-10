import os

import chainlit as cl
import dotenv

# Load local environment variables before importing the agents.
dotenv.load_dotenv()

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent


@cl.on_chat_start
async def on_chat_start():
    session = SQLiteSession("conversation_history")
    cl.user_session.set("agent_session", session)

    await exa_search_mcp.connect()
    available_tools = await exa_search_mcp.list_tools()
    print("EXA MCP AVAILABLE TOOLS:", [tool.name for tool in available_tools], flush=True)
    print("EXA_API_KEY CONFIGURED:", bool(os.environ.get("EXA_API_KEY")), flush=True)


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    try:
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
            session=session,
        )

        msg = cl.Message(content="")

        async for event in result.stream_events():
            if (
                event.type == "raw_response_event"
                and isinstance(event.data, ResponseTextDeltaEvent)
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and getattr(event.data.item, "type", None) == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(
                    name=event.data.item.name,
                    type="tool",
                ) as step:
                    step.input = event.data.item.arguments

                print(
                    f"Tool call: {event.data.item.name} "
                    f"with args: {event.data.item.arguments}"
                )

        await msg.update()

    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="Sorry! I can only answer food-related questions."
        ).send()

    except Exception as exc:
        print(f"Chat error: {type(exc).__name__}: {exc}")
        await cl.Message(
            content=(
                "I couldn't complete that request because a service or "
                "tool encountered an error. Please try again."
            )
        ).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )

    return None
