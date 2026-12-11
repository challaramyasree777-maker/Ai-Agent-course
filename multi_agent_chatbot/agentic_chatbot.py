import os

import chainlit as cl
import dotenv

# Load local environment variables before importing the agents.
dotenv.load_dotenv()

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from agents.run import AgentUpdatedStreamEvent, RunItemStreamEvent
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent

from mlflow_tracking import (
    RequestTelemetry,
    classify_request,
    prompt_has_budget,
    record_agent_invocation,
    reset_current_request_telemetry,
    schedule_chat_request_tracking,
    set_current_request_telemetry,
)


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
    telemetry = RequestTelemetry(
        request_category=classify_request(message.content),
        budget_supplied=prompt_has_budget(message.content),
    )
    telemetry_token = set_current_request_telemetry(telemetry)
    execution_status = "failed"
    error_category = "request_error"

    try:
        session = cl.user_session.get("agent_session")
        record_agent_invocation(nutrition_agent.name)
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
                isinstance(event, AgentUpdatedStreamEvent)
                and event.type == "agent_updated_stream_event"
            ):
                agent_name = event.new_agent.name
                initial_root_update = (
                    telemetry.initial_agent_update_pending
                    and agent_name == nutrition_agent.name
                )
                if telemetry.initial_agent_update_pending:
                    telemetry.initial_agent_update_pending = False
                if initial_root_update:
                    telemetry.record_agent(agent_name)
                elif agent_name in {
                    "Breakfast Planner Assistant",
                    "Nutrition Assistant",
                }:
                    telemetry.record_agent(agent_name)
                else:
                    telemetry.record_agent_invocation(agent_name)

            elif (
                isinstance(event, RunItemStreamEvent)
                and event.type == "run_item_stream_event"
                and event.name == "tool_called"
            ):
                raw_item = getattr(event.item, "raw_item", None)
                tool_name = getattr(raw_item, "name", None)
                if tool_name and not any(
                    tracked_name in tool_name.casefold()
                    for tracked_name in (
                        "web_search_exa",
                        "web_fetch_exa",
                        "calorie_lookup_tool",
                    )
                ):
                    telemetry.record_tool_call(tool_name)
                    if tool_name == "breakfast-planner":
                        telemetry.record_agent_invocation(
                            "Breakfast Planner Assistant"
                        )
                    elif tool_name == "calorie-calculator":
                        telemetry.record_agent_invocation("Nutrition Assistant")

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
        execution_status = "success"
        error_category = None

    except InputGuardrailTripwireTriggered:
        execution_status = "rejected"
        error_category = "guardrail_rejection"
        telemetry.guardrail_rejected = True
        await cl.Message(
            content="Sorry! I can only answer food-related questions."
        ).send()

    except Exception as exc:
        print(f"Chat error: {type(exc).__name__}")
        await cl.Message(
            content=(
                "I couldn't complete that request because a service or "
                "tool encountered an error. Please try again."
            )
        ).send()

    finally:
        telemetry.complete()
        reset_current_request_telemetry(telemetry_token)
        schedule_chat_request_tracking(
            telemetry,
            execution_status,
            error_category,
        )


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
