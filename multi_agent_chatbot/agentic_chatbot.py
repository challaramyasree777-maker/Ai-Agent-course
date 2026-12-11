import os
import hmac
from pathlib import Path

import chainlit as cl
import dotenv

# Load local environment variables before importing the agents.
dotenv.load_dotenv()

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from agents.run import AgentUpdatedStreamEvent, RunItemStreamEvent
from nutrition_agent import (
    nutrition_agent,
    reset_framework_guardrail_prevalidated,
    reset_guardrail_status_reporter,
    set_framework_guardrail_prevalidated,
    set_guardrail_status_reporter,
    validate_food_request,
    validate_food_request_with_guardrail,
)
from openai.types.responses import ResponseTextDeltaEvent

from mlflow_tracking import (
    RequestTelemetry,
    classify_request,
    prompt_has_budget,
    reset_current_request_telemetry,
    schedule_chat_request_tracking,
    set_current_request_telemetry,
)


def _create_chat_session() -> SQLiteSession:
    """Create isolated persistent history for the current authenticated chat."""
    thread_id = "unknown-thread"
    user_identifier = "anonymous"
    try:
        chainlit_session = cl.context.session
        thread_id = str(
            getattr(chainlit_session, "thread_id", None)
            or getattr(chainlit_session, "id", "unknown-thread")
        )
        user = getattr(chainlit_session, "user", None)
        user_identifier = str(
            getattr(user, "identifier", None) or "anonymous"
        )
    except Exception:
        pass

    session_id = f"{user_identifier}:{thread_id}"
    db_path = Path(__file__).resolve().parent / "conversation_history.db"
    return SQLiteSession(session_id=session_id, db_path=db_path)


@cl.on_chat_start
async def on_chat_start():
    session = _create_chat_session()
    cl.user_session.set("agent_session", session)


@cl.on_message
async def on_message(message: cl.Message):
    prompt = getattr(message, "content", None)
    telemetry = RequestTelemetry(
        request_category=classify_request(prompt),
        budget_supplied=prompt_has_budget(prompt),
    )
    telemetry_token = set_current_request_telemetry(telemetry)
    execution_status = "failed"
    error_category = "request_error"
    guardrail_status_token = None
    framework_guardrail_token = None
    guardrail_outcome = None
    guardrail_message = cl.Message(
        content="🛡 Input Guardrail: Checking request..."
    )

    async def show_guardrail_status(accepted: bool) -> bool:
        nonlocal guardrail_outcome
        explanation = (
            "The request is within the supported breakfast and nutrition scope."
            if accepted
            else "I can help with breakfast, food, and nutrition questions only."
        )
        status = "PASSED" if accepted else "TRIGGERED"
        guardrail_message.content = (
            f"🛡 Input Guardrail: {status}\n{explanation}"
        )
        try:
            await guardrail_message.update()
        except Exception as exc:
            print(f"Guardrail status update error: {type(exc).__name__}")
            return False
        guardrail_outcome = accepted
        if not accepted:
            telemetry.guardrail_rejected = True
        return True

    try:
        await guardrail_message.send()
        validation = validate_food_request(prompt)
        if not isinstance(prompt, str) or not validation.accepted:
            telemetry.guardrail_rejected = True
            execution_status = "rejected"
            error_category = "guardrail_rejection"
            await show_guardrail_status(False)
            await cl.Message(
                content=(
                    "Sorry, I can only help with breakfast, food, and "
                    "nutrition questions."
                )
            ).send()
            return

        guardrail_status_token = set_guardrail_status_reporter(
            show_guardrail_status
        )
        try:
            guardrail_result = await validate_food_request_with_guardrail(
                prompt
            )
        except Exception as exc:
            print(f"Guardrail validation error: {type(exc).__name__}")
            telemetry.guardrail_validation_error = True
            guardrail_result = None

        if (
            guardrail_result is None
            or guardrail_result.tripwire_triggered
        ):
            execution_status = "rejected"
            error_category = (
                "guardrail_validation_error"
                if telemetry.guardrail_validation_error
                else "guardrail_rejection"
            )
            telemetry.guardrail_rejected = True
            if guardrail_outcome is not False:
                await show_guardrail_status(False)
            await cl.Message(
                content=(
                    "Sorry, I can only help with breakfast, food, and "
                    "nutrition questions."
                )
            ).send()
            return

        if guardrail_outcome is not True:
            await show_guardrail_status(True)
        framework_guardrail_token = set_framework_guardrail_prevalidated()
        session = cl.user_session.get("agent_session")
        if session is None:
            session = _create_chat_session()
            cl.user_session.set("agent_session", session)
        result = Runner.run_streamed(
            nutrition_agent,
            prompt,
            session=session,
        )

        msg = cl.Message(content="")

        async for event in result.stream_events():
            if guardrail_outcome is None:
                # The framework only emits run events after input guardrails pass.
                await show_guardrail_status(True)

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
                    telemetry.record_agent_invocation(agent_name)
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
        error_category = (
            "guardrail_validation_error"
            if telemetry.guardrail_validation_error
            else "guardrail_rejection"
        )
        telemetry.guardrail_rejected = True
        if guardrail_outcome is not False:
            await show_guardrail_status(False)
        await cl.Message(
            content=(
                "Sorry, I can only help with breakfast, food, and "
                "nutrition questions."
            )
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
        if framework_guardrail_token is not None:
            reset_framework_guardrail_prevalidated(
                framework_guardrail_token
            )
        if guardrail_status_token is not None:
            reset_guardrail_status_reporter(guardrail_status_token)
        telemetry.complete()
        reset_current_request_telemetry(telemetry_token)
        schedule_chat_request_tracking(
            telemetry,
            execution_status,
            error_category,
        )


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    configured_username = os.getenv("CHAINLIT_USERNAME")
    configured_password = os.getenv("CHAINLIT_PASSWORD")
    if (
        configured_username
        and configured_password
        and hmac.compare_digest(username, configured_username)
        and hmac.compare_digest(password, configured_password)
    ):
        return cl.User(
            identifier=username,
            metadata={"role": "student", "provider": "credentials"},
        )

    return None
