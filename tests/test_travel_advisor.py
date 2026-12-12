import asyncio
import builtins
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from agents import SQLiteSession

from travel_advisor.travel_agents import (
    SPECIALIST_NAMES,
    build_exa_url,
    build_travel_agent_team,
    destination_research_agent,
    budget_agent,
    travel_intake_agent,
    travel_orchestrator_agent,
    travel_planner_agent,
    transport_stay_agent,
)
from travel_advisor.guardrails import (
    TravelConversationState,
    classify_request,
    clarify_planning_request,
)
from travel_advisor.service import (
    TravelResponse,
    _price_source_audit,
    run_travel_request,
)
from travel_advisor.tracking import TravelRunTracker
from travel_advisor.api import app
from travel_advisor.app import auth_callback
from chatbot.travel_agent import travel_agent as introductory_travel_agent
from chatbot_complete.travel_agent import travel_agent as completed_travel_agent
from rag_setup.create_travel_guide_database import (
    create_travel_guide_text_database,
)


class TravelAgentArchitectureTests(unittest.TestCase):
    def test_introductory_chatbot_agents_are_travel_agents(self) -> None:
        for agent in (introductory_travel_agent, completed_travel_agent):
            self.assertEqual(agent.name, "Travel Advisor")
            self.assertEqual(len(agent.tools), 1)

    def test_specialists_are_registered_as_orchestrator_tools(self) -> None:
        specialists = (
            travel_planner_agent,
            destination_research_agent,
            budget_agent,
            transport_stay_agent,
        )
        self.assertEqual(tuple(agent.name for agent in specialists), SPECIALIST_NAMES)
        tool_names = {tool.name for tool in travel_orchestrator_agent.tools}
        self.assertEqual(
            tool_names,
            {
                "plan_itinerary",
                "research_destination",
                "estimate_trip_budget",
                "research_transport_and_stays",
            },
        )

    def test_intake_hands_off_to_orchestrator(self) -> None:
        self.assertIn(travel_orchestrator_agent, travel_intake_agent.handoffs)

    def test_exa_url_uses_encoded_query_parameter(self) -> None:
        self.assertIn("exaApiKey=test-key", build_exa_url("test-key"))

    def test_password_auth_requires_configured_credentials(self) -> None:
        with patch.dict(
            os.environ,
            {"CHAINLIT_USERNAME": "élève", "CHAINLIT_PASSWORD": "clé-test"},
        ):
            user = auth_callback("élève", "clé-test")
            self.assertEqual(user.identifier, "Student")
            self.assertIsNone(auth_callback("élève", "incorrect"))

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(auth_callback("", ""))


class TravelGuardrailTests(unittest.TestCase):
    def test_unrelated_request_is_rejected(self) -> None:
        self.assertIsNotNone(classify_request("Explain how photosynthesis works."))
        self.assertIsNotNone(classify_request("Research photosynthesis."))

    def test_unsafe_travel_request_is_rejected(self) -> None:
        self.assertIn(
            "can’t help",
            classify_request("Plan a trip to evade immigration checks").lower(),
        )
        self.assertIn(
            "can’t help",
            classify_request("How do I forge a passport for travel?").lower(),
        )

    def test_travel_request_passes_guardrail(self) -> None:
        self.assertIsNone(
            classify_request("Research museums and attractions in Kyoto.")
        )

    def test_missing_planning_details_are_requested(self) -> None:
        clarification = clarify_planning_request("Plan a trip")
        self.assertIsNotNone(clarification)
        self.assertIn("destination", clarification)
        self.assertIn("starting city", clarification)

    def test_complete_planning_details_need_no_clarification(self) -> None:
        self.assertIsNone(
            clarify_planning_request(
                "Plan a 5-day itinerary to Tokyo from London in October."
            )
        )

    def test_travel_follow_up_passes_with_context_but_unrelated_query_does_not(self):
        state = TravelConversationState(
            destination="Kerala",
            duration_days=4,
            original_request="Plan a 4-day trip to Kerala.",
        )
        self.assertIsNone(
            classify_request(
                "We are starting from Bengaluru. Use current prices.",
                has_travel_context=state.has_trip_context,
            )
        )
        self.assertIsNotNone(
            classify_request(
                "Tell me a joke.",
                has_travel_context=state.has_trip_context,
            )
        )


class TravelConversationStateTests(unittest.TestCase):
    def test_repro_details_parse_and_budget_update_changes_only_budget(self) -> None:
        initial = (
            "Plan a 4-day trip to Kerala for 2 people. My total budget is ₹25,000. "
            "I like nature, beaches, sightseeing and local vegetarian food. Find "
            "current attraction information, suggest a day-wise itinerary, "
            "estimate transport, accommodation and food costs, and provide "
            "source URLs for the prices. Keep the total within my budget where "
            "possible. Clearly identify any costs you cannot verify."
        )
        state = TravelConversationState()
        state.update(initial)
        state.update(
            "We are starting from Bengaluru. We have not fixed our dates yet. "
            "Use current prices and clearly label estimates."
        )
        self.assertEqual(state.destination, "Kerala")
        self.assertEqual(state.duration_days, 4)
        self.assertEqual(state.travellers, 2)
        self.assertEqual(state.budget_amount, 25000)
        self.assertEqual(state.budget_currency, "INR")
        self.assertEqual(state.starting_city, "Bengaluru")
        self.assertEqual(
            state.interests,
            ["nature", "beaches", "sightseeing", "local vegetarian food"],
        )
        self.assertEqual(state.dates, "Flexible / not fixed")
        self.assertTrue(state.dates_flexible)

        before = state.to_dict()
        state.update("Change the total budget to ₹30,000.")
        after = state.to_dict()
        self.assertEqual(after["budget_amount"], 30000)
        for key in before.keys() - {
            "budget_amount",
            "conversation_history",
            "follow_ups",
            "turn_count",
        }:
            self.assertEqual(after[key], before[key], key)

    def test_new_state_does_not_inherit_details_from_another_conversation(self):
        first = TravelConversationState()
        first.update("Plan a 4-day trip to Kerala from Bengaluru.")
        second = TravelConversationState()
        second.update("Plan a 3-day trip to Goa.")
        self.assertEqual(first.destination, "Kerala")
        self.assertEqual(second.destination, "Goa")
        self.assertIsNone(second.starting_city)
        self.assertIsNone(second.budget_amount)


class TravelGuideDatasetTests(unittest.TestCase):
    def test_text_database_contains_source_labelled_travel_guides(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "guides.csv"
            output_path = Path(temp_dir) / "guides.txt"
            csv_path.write_text(
                "id,destination,topic,guide,source_url\n"
                "kyoto,Kyoto,planning,Check official visitor notices,"
                "https://kyoto.travel/en/\n",
                encoding="utf-8",
            )

            count = create_travel_guide_text_database(
                str(csv_path),
                str(output_path),
            )

            self.assertEqual(count, 1)
            output = output_path.read_text(encoding="utf-8")
            self.assertIn("Destination: Kyoto", output)
            self.assertIn("https://kyoto.travel/en/", output)
            self.assertIn("not current travel advice", output)


class TravelServiceTests(unittest.TestCase):
    def test_price_audit_marks_unverified_categories_without_source_prices(self):
        audit = _price_source_audit(
            {
                "transport": (
                    "Title: Train fare\nURL: https://example.com/train\n" "Fare: ₹1,410"
                ),
                "accommodation": "No priced source found.",
                "food": "No priced source found.",
                "destination": "No priced source found.",
            }
        )
        self.assertIn("https://example.com/train", audit)
        self.assertIn("Accommodation: no result", audit)
        self.assertIn("Food: no result", audit)
        self.assertIn("Attraction entry: no result", audit)

    def test_guardrail_rejection_does_not_call_runner(self) -> None:
        with patch("travel_advisor.service.Runner.run_streamed") as runner:
            result = asyncio.run(run_travel_request("Tell me a joke."))
        runner.assert_not_called()
        self.assertEqual(result.outcome, "rejected")

    def test_missing_details_do_not_call_runner(self) -> None:
        with patch("travel_advisor.service.Runner.run_streamed") as runner:
            result = asyncio.run(run_travel_request("Plan a trip"))
        runner.assert_not_called()
        self.assertEqual(result.outcome, "needs_details")

    def test_complete_request_runs_and_reports_agent_activity(self) -> None:
        class FakeRun:
            def __init__(self, final_output, events=()):
                self.final_output = final_output
                self.events = events

            async def stream_events(self):
                for event in self.events:
                    yield event

        tool_event = SimpleNamespace(
            type="run_item_stream_event",
            name="tool_called",
            item=SimpleNamespace(raw_item=SimpleNamespace(name="web_search_exa")),
        )
        handoff_event = SimpleNamespace(
            type="run_item_stream_event",
            name="handoff_occured",
            item=SimpleNamespace(
                source_agent=SimpleNamespace(name="Travel Request Intake"),
                target_agent=SimpleNamespace(name="Travel Advisor Orchestrator"),
            ),
        )
        specialist_results = [
            FakeRun("Itinerary notes."),
            FakeRun("Destination facts.", [tool_event]),
            FakeRun("Budget estimates."),
            FakeRun("Transport options."),
        ]
        final_result = FakeRun(
            "A 5-day Tokyo plan. Day 1. Day 2. Day 3. Day 4. Day 5.",
            [handoff_event],
        )

        activities: list[tuple[str, str]] = []

        async def collect_activity(label: str, kind: str) -> None:
            activities.append((label, kind))

        exa_server = SimpleNamespace(
            connect=AsyncMock(),
            call_tool=AsyncMock(
                return_value=SimpleNamespace(
                    isError=False,
                    content=[SimpleNamespace(text="No current priced source found.")],
                )
            ),
            cleanup=AsyncMock(),
        )
        with (
            patch(
                "travel_advisor.service.create_exa_server",
                return_value=exa_server,
            ),
            patch(
                "travel_advisor.service.Runner.run_streamed",
                side_effect=[*specialist_results, final_result],
            ) as runner,
        ):
            result = asyncio.run(
                run_travel_request(
                    "Plan a 5-day trip to Tokyo from London in October.",
                    on_activity=collect_activity,
                )
            )

        self.assertEqual(result.outcome, "success")
        self.assertIn("Tokyo", result.text)
        self.assertEqual(result.handoffs, 1)
        self.assertEqual(result.tool_invocations, 5)
        self.assertEqual(result.agent_invocations, 6)
        self.assertEqual(runner.call_count, 5)
        research_queries = [
            call.args[1]["query"] for call in exa_server.call_tool.await_args_list
        ]
        self.assertEqual(len(research_queries), 4)
        self.assertTrue(all("Tokyo" in query for query in research_queries))
        self.assertFalse(any("Kerala" in query for query in research_queries))
        called_agents = [call.args[0].name for call in runner.call_args_list]
        self.assertEqual(
            called_agents,
            [
                "Travel Planner",
                "Destination Research",
                "Budget",
                "Transport and Stay",
                "Travel Request Intake",
            ],
        )
        for agent_name in called_agents:
            self.assertIn((agent_name, "agent"), activities)
        self.assertIn(("web_search_exa", "tool"), activities)

    def test_exact_two_turn_kerala_request_resumes_with_saved_state_and_session(self):
        class FakeRun:
            def __init__(
                self,
                final_output,
                session,
                contamination_checks,
                events=(),
            ):
                self.final_output = final_output
                self.session = session
                self.contamination_checks = contamination_checks
                self.events = events

            async def stream_events(self):
                items = await self.session.get_items()
                self.contamination_checks.append(
                    any(
                        isinstance(item, dict)
                        and item.get("content") == "internal specialist output"
                        for item in items
                    )
                )
                await self.session.add_items(
                    [
                        {
                            "role": "assistant",
                            "content": "internal specialist output",
                        }
                    ]
                )
                for event in self.events:
                    yield event

        initial = (
            "Plan a 4-day trip to Kerala for 2 people. My total budget is ₹25,000. "
            "I like nature, beaches, sightseeing and local vegetarian food. Find "
            "current attraction information, suggest a day-wise itinerary, "
            "estimate transport, accommodation and food costs, and provide "
            "source URLs for the prices. Keep the total within my budget where "
            "possible. Clearly identify any costs you cannot verify."
        )
        follow_up = (
            "We are starting from Bengaluru. We have not fixed our dates yet. "
            "Use current prices and clearly label estimates."
        )
        expected_final = (
            "Kerala 4-day itinerary for 2. Day 1. Day 2. Day 3. Day 4. "
            "Estimated transport ₹8,000, "
            "accommodation ₹8,000, food ₹5,000, attractions ₹2,000; "
            "Total estimated: ₹21,200–₹34,000. "
            "Fare source: https://example.com/fare (checked 2026-12-11). "
            "Accommodation source: https://example.com/stay "
            "(checked 2026-12-11). Unverified costs are marked."
        )
        session = SQLiteSession("kerala-follow-up")
        first = asyncio.run(run_travel_request(initial, session=session))
        self.assertEqual(first.outcome, "needs_details")
        self.assertIn("starting city", first.text.lower())
        self.assertNotIn("trip length", first.text.lower())
        self.assertEqual(first.state.destination, "Kerala")

        activities: list[tuple[str, str]] = []

        async def collect_activity(label: str, kind: str) -> None:
            activities.append((label, kind))

        exa_result = SimpleNamespace(
            isError=False,
            content=[
                SimpleNamespace(
                    text=(
                        "Title: Bengaluru to Kerala fares\n"
                        "Price: ₹1,410\n"
                        "URL: https://example.com/price\n"
                        "Published: 2026-12-11"
                    )
                )
            ],
        )
        exa_server = SimpleNamespace(
            connect=AsyncMock(),
            call_tool=AsyncMock(return_value=exa_result),
            cleanup=AsyncMock(),
        )
        contaminated_history: list[bool] = []
        results = iter(
            [
                "planner",
                "research",
                "budget",
                "transport",
                "Proceeding with the plan.",
                expected_final,
            ]
        )

        def fake_runner(agent, prompt, context, session):
            events = ()
            if agent.name == "Travel Request Intake":
                events = (
                    SimpleNamespace(
                        type="run_item_stream_event",
                        name="handoff_occured",
                        item=SimpleNamespace(
                            source_agent=SimpleNamespace(name="Travel Request Intake"),
                            target_agent=SimpleNamespace(
                                name="Travel Advisor Orchestrator"
                            ),
                        ),
                    ),
                )
            return FakeRun(
                next(results),
                session,
                contaminated_history,
                events,
            )

        with (
            patch(
                "travel_advisor.service.create_exa_server",
                return_value=exa_server,
            ),
            patch(
                "travel_advisor.service.build_travel_agent_team",
                return_value=build_travel_agent_team(None),
            ),
            patch(
                "travel_advisor.service.Runner.run_streamed",
                side_effect=fake_runner,
            ) as runner,
        ):
            second = asyncio.run(
                run_travel_request(
                    follow_up,
                    session=session,
                    on_activity=collect_activity,
                )
            )

        self.assertEqual(second.outcome, "success")
        self.assertIn("https://example.com/fare", second.text)
        self.assertIn("Price-source check", second.text)
        self.assertIn("https://example.com/price", second.text)
        self.assertIn("₹25,000", second.text)
        self.assertIn("Budget check:", second.text)
        self.assertIn("₹21,200–₹34,000", second.text)
        self.assertIn("may exceed the stated budget", second.text)
        state = second.state
        self.assertEqual(state.destination, "Kerala")
        self.assertEqual(state.duration_days, 4)
        self.assertEqual(state.travellers, 2)
        self.assertEqual(state.budget_amount, 25000)
        self.assertEqual(state.starting_city, "Bengaluru")
        self.assertEqual(
            state.interests,
            ["nature", "beaches", "sightseeing", "local vegetarian food"],
        )
        self.assertTrue(state.dates_flexible)
        self.assertEqual(state.conversation_history[-1]["role"], "assistant")
        self.assertEqual(runner.call_count, 6)
        self.assertEqual(exa_server.call_tool.await_count, 4)
        self.assertEqual(second.handoffs, 1)
        self.assertEqual(second.agent_invocations, 7)
        self.assertTrue(contaminated_history)
        self.assertFalse(any(contaminated_history))
        self.assertTrue(
            all(call.kwargs["session"] is session for call in runner.call_args_list)
        )
        self.assertEqual(
            [call.args[0].name for call in runner.call_args_list],
            [
                "Travel Planner",
                "Destination Research",
                "Budget",
                "Transport and Stay",
                "Travel Request Intake",
                "Travel Advisor Orchestrator",
            ],
        )
        for agent_name in (
            "Travel Planner",
            "Destination Research",
            "Budget",
            "Transport and Stay",
            "Travel Advisor Orchestrator",
        ):
            self.assertIn((agent_name, "agent"), activities)
        prompt = "\n".join(call.args[1] for call in runner.call_args_list)
        self.assertIn(initial, prompt)
        self.assertIn(follow_up, prompt)
        self.assertIn("https://example.com/price", prompt)
        self.assertIn("compare the total with the stated budget", prompt.lower())
        self.assertIn("source url", prompt.lower())

    def test_follow_up_budget_change_and_fresh_session_isolation(self):
        class FakeRun:
            def __init__(self, final_output, events=()):
                self.final_output = final_output
                self.events = events

            async def stream_events(self):
                for event in self.events:
                    yield event

        def fake_run_set():
            return [FakeRun("itinerary")] * 4 + [
                FakeRun("Day 1. Day 2. Day 3. Day 4. " "Total estimated: ₹20,000.")
            ]

        first_session = SQLiteSession("budget-change")
        complete_request = (
            "Plan a 4-day trip to Kerala for 2 people from Bengaluru. "
            "My total budget is ₹25,000. I like beaches."
        )
        with (
            patch("travel_advisor.service.create_exa_server", return_value=None),
            patch(
                "travel_advisor.service.Runner.run_streamed",
                side_effect=fake_run_set(),
            ),
        ):
            initial_result = asyncio.run(
                run_travel_request(complete_request, session=first_session)
            )
        original_state = initial_result.state.to_dict()

        with (
            patch("travel_advisor.service.create_exa_server", return_value=None),
            patch(
                "travel_advisor.service.Runner.run_streamed",
                side_effect=fake_run_set(),
            ),
        ):
            changed = asyncio.run(
                run_travel_request(
                    "Change the total budget to ₹30,000.",
                    session=first_session,
                )
            )
        self.assertEqual(changed.state.budget_amount, 30000)
        for key in original_state.keys() - {
            "budget_amount",
            "conversation_history",
            "follow_ups",
            "turn_count",
        }:
            self.assertEqual(changed.state.to_dict()[key], original_state[key], key)

        fresh_session = SQLiteSession("fresh-conversation")
        fresh = asyncio.run(
            run_travel_request(
                "Plan a 3-day trip to Goa.",
                session=fresh_session,
            )
        )
        self.assertEqual(fresh.outcome, "needs_details")
        self.assertEqual(fresh.state.destination, "Goa")
        self.assertNotEqual(fresh.state.destination, "Kerala")
        self.assertIsNone(fresh.state.budget_amount)

    def test_mlflow_records_run_metadata_without_user_content(self) -> None:
        try:
            import mlflow
        except ImportError:
            self.skipTest("MLflow is not installed")
        with tempfile.TemporaryDirectory() as tracking_dir:
            uri = f"sqlite:///{tracking_dir}/mlflow.db"
            with patch.dict(
                os.environ,
                {
                    "MLFLOW_TRACKING_URI": uri,
                    "MLFLOW_EXPERIMENT_NAME": "travel-advisor-test",
                },
            ):
                tracker = TravelRunTracker(turn_kind="follow_up", turn_number=2)
                tracker.finish(
                    outcome="success",
                    duration_seconds=1.25,
                    agent_invocations=3,
                    tool_invocations=2,
                    handoffs=1,
                )
                error_tracker = TravelRunTracker()
                error_tracker.finish(
                    outcome="error",
                    duration_seconds=0.5,
                    error_type="RuntimeError",
                )
                experiment = mlflow.get_experiment_by_name("travel-advisor-test")
                self.assertIsNotNone(experiment)
                runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
                self.assertEqual(len(runs), 2)
                success_run = runs[runs["tags.outcome"] == "success"].iloc[0]
                error_run = runs[runs["tags.outcome"] == "error"].iloc[0]
                self.assertEqual(success_run["metrics.tool_invocations"], 2)
                self.assertEqual(success_run["params.turn_kind"], "follow_up")
                self.assertEqual(success_run["params.turn_number"], "2")
                self.assertEqual(error_run["tags.error_type"], "RuntimeError")
                self.assertEqual(error_run["status"], "FAILED")

    def test_mlflow_import_failure_does_not_break_tracker(self) -> None:
        original_import = builtins.__import__

        def fail_mlflow_import(name, *args, **kwargs):
            if name == "mlflow":
                raise ImportError("MLflow intentionally unavailable in this test.")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fail_mlflow_import):
            tracker = TravelRunTracker()
        tracker.finish(outcome="success", duration_seconds=0.1)

    def test_tracking_backend_failure_is_nonfatal(self) -> None:
        try:
            import mlflow
        except ImportError:
            self.skipTest("MLflow is not installed")
        with patch.object(
            mlflow,
            "set_experiment",
            side_effect=RuntimeError("tracking backend is unavailable"),
        ):
            tracker = TravelRunTracker()
        tracker.finish(outcome="success", duration_seconds=0.1)

    def test_api_health_and_guardrail_chat(self) -> None:
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            response = client.post(
                "/travel/chat",
                json={"message": "Tell me a joke."},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["outcome"], "rejected")

            expected = TravelResponse(
                "A sourced travel plan with labelled estimates.",
                "success",
                1.0,
            )
            with patch(
                "travel_advisor.api.run_travel_request",
                new=AsyncMock(return_value=expected),
            ) as travel_request:
                response = client.post(
                    "/travel/chat",
                    json={
                        "message": "Plan a 5-day trip to Tokyo from London.",
                        "conversation_id": "tokyo-demo",
                    },
                )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["outcome"], "success")
            self.assertEqual(response.json()["conversation_id"], "tokyo-demo")
            travel_request.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
