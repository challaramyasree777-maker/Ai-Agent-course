import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from agents.items import ToolCallItem
from agents.run import (
    AgentUpdatedStreamEvent,
    RawResponsesStreamEvent,
    RunItemStreamEvent,
)
from agents.mcp import MCPServerStreamableHttp
from mlflow.tracking import MlflowClient
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseTextDeltaEvent,
)

APP_DIRECTORY = Path(__file__).resolve().parents[1] / "multi_agent_chatbot"
sys.path.insert(0, str(APP_DIRECTORY))

agentic_chatbot = importlib.import_module("agentic_chatbot")
nutrition_agent = importlib.import_module("nutrition_agent")
tracking = importlib.import_module("mlflow_tracking")
RequestTelemetry = tracking.RequestTelemetry
log_chat_request = tracking.log_chat_request
reset_current_request_telemetry = tracking.reset_current_request_telemetry
set_current_request_telemetry = tracking.set_current_request_telemetry


class FakeChainlitMessage:
    streamed_tokens = []

    def __init__(self, content: str) -> None:
        self.content = content
        self.sent = False

    async def stream_token(self, token: str) -> None:
        self.content += token
        self.streamed_tokens.append(token)

    async def update(self) -> None:
        return None

    async def send(self) -> None:
        self.sent = True


class FakeStreamedRun:
    async def stream_events(self):
        yield AgentUpdatedStreamEvent(
            new_agent=nutrition_agent.breakfast_advisor_guarded
        )
        yield RunItemStreamEvent(
            name="tool_called",
            item=ToolCallItem(
                agent=nutrition_agent.breakfast_advisor_guarded,
                raw_item=ResponseFunctionToolCall(
                    arguments="{}",
                    call_id="test-call",
                    name="breakfast-planner",
                    type="function_call",
                )
            ),
        )
        yield RawResponsesStreamEvent(
            data=ResponseTextDeltaEvent(
                content_index=0,
                delta="A healthy breakfast.",
                item_id="test-item",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
        )


class ChatbotRequestTrackingTests(unittest.IsolatedAsyncioTestCase):
    async def _invoke_and_read_run(self, stream_runner, prompt: str):
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = (Path(directory) / "mlruns").as_uri()
            captured_runs = []

            def track_request(telemetry, status, error_category):
                run_id = log_chat_request(
                    telemetry,
                    status,
                    error_category,
                    tracking_uri=tracking_uri,
                )
                captured_runs.append(run_id)

            with (
                patch.object(agentic_chatbot.cl.user_session,
                             "get", return_value=object()),
                patch.object(agentic_chatbot.cl, "Message",
                             FakeChainlitMessage),
                patch.object(agentic_chatbot.Runner,
                             "run_streamed", side_effect=stream_runner),
                patch.object(
                    agentic_chatbot,
                    "schedule_chat_request_tracking",
                    side_effect=track_request,
                ),
            ):
                await agentic_chatbot.on_message(
                    SimpleNamespace(content=prompt)
                )

            self.assertEqual(len(captured_runs), 1)
            client = MlflowClient(tracking_uri=tracking_uri)
            run = client.get_run(captured_runs[0])
            return run

    async def test_successful_stream_tracks_tools_and_response(self) -> None:
        FakeChainlitMessage.streamed_tokens.clear()

        run = await self._invoke_and_read_run(
            Mock(return_value=FakeStreamedRun()),
            "Please suggest a healthy breakfast.",
        )
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.data.tags["execution_status"], "success")
        self.assertEqual(run.data.metrics["request_success"], 1.0)
        self.assertEqual(run.data.metrics["tool_calls"], 1.0)
        self.assertEqual(run.data.metrics["agents_invoked"], 2.0)
        self.assertEqual(
            FakeChainlitMessage.streamed_tokens,
            ["A healthy breakfast."],
        )
        self.assertIn("Breakfast Advisor", run.data.tags["agents_involved"])
        self.assertIn(
            "Breakfast Planner Assistant",
            run.data.tags["agents_involved"],
        )

    async def test_failed_request_records_failed_run(self) -> None:
        run = await self._invoke_and_read_run(
            Mock(side_effect=RuntimeError("mocked service failure")),
            "Please suggest breakfast.",
        )
        self.assertEqual(run.info.status, "FAILED")
        self.assertEqual(run.data.tags["execution_status"], "failed")
        self.assertEqual(run.data.tags["error_category"], "request_error")
        self.assertEqual(run.data.metrics["request_success"], 0.0)


class FoodGuardrailTests(unittest.IsolatedAsyncioTestCase):
    async def test_guardrail_allows_food_and_rejects_non_food(self) -> None:
        telemetry = RequestTelemetry("food_general", False)
        token = set_current_request_telemetry(telemetry)
        try:
            for food_related in (True, False):
                fake_result = SimpleNamespace(
                    final_output=nutrition_agent.NotAboutFood(
                        only_about_food=food_related
                    )
                )
                with patch.object(
                    nutrition_agent.Runner,
                    "run",
                    new=AsyncMock(return_value=fake_result),
                ):
                    guardrail_function = (
                        nutrition_agent.food_topic_guardrail.guardrail_function
                    )
                    result = await guardrail_function(
                        SimpleNamespace(context=None),
                        nutrition_agent.breakfast_advisor_guarded,
                        "mocked input",
                    )
                self.assertEqual(result.tripwire_triggered, not food_related)
            self.assertIn(
                "Guardrail Check",
                telemetry.agents_involved,
            )
        finally:
            reset_current_request_telemetry(token)


class ExaMcpTrackingTests(unittest.IsolatedAsyncioTestCase):
    async def test_exa_calls_are_counted_without_connection(self) -> None:
        telemetry = RequestTelemetry("food_pricing", True)
        token = set_current_request_telemetry(telemetry)
        try:
            with patch.object(
                MCPServerStreamableHttp,
                "call_tool",
                new=AsyncMock(return_value=None),
            ):
                await nutrition_agent.exa_search_mcp.call_tool(
                    "web_search_exa", {}
                )
                await nutrition_agent.exa_search_mcp.call_tool(
                    "web_fetch_exa", {}
                )

            self.assertEqual(telemetry.tool_calls, 2)
            self.assertEqual(telemetry.exa_search_calls, 1)
            self.assertEqual(telemetry.exa_fetch_calls, 1)
            self.assertTrue(telemetry.exa_search_invoked)
        finally:
            reset_current_request_telemetry(token)


if __name__ == "__main__":
    unittest.main()
