import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse
from unittest.mock import patch

from mlflow.tracking import MlflowClient

from multi_agent_chatbot.mlflow_tracking import (
    CHAT_EXPERIMENT,
    RAG_EVALUATION_EXPERIMENT,
    RequestTelemetry,
    classify_request,
    log_chat_request,
    log_rag_evaluation,
    prompt_has_budget,
)


class MlflowTrackingTests(unittest.TestCase):
    def test_request_classification_only_returns_fixed_labels(self) -> None:
        self.assertEqual(classify_request(
            "plan a breakfast menu"), "breakfast_planning")
        self.assertEqual(classify_request(
            "count calories in oats"), "nutrition_calculation")
        self.assertEqual(classify_request(
            "compare food prices"), "food_pricing")
        self.assertEqual(classify_request(
            "help with a recipe"), "food_general")
        self.assertTrue(prompt_has_budget("Keep the meal under my budget"))
        self.assertTrue(prompt_has_budget("Keep the meal under 200 rupees"))
        self.assertFalse(prompt_has_budget("Suggest a balanced breakfast"))
        self.assertEqual(classify_request(None), "invalid_input")
        self.assertFalse(prompt_has_budget(None))

    def test_tracking_records_sanitized_artifact(self) -> None:
        prompt_secret = "private prompt sentinel; keep breakfast under budget"
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = (Path(directory) / "mlruns").as_uri()
            telemetry = RequestTelemetry(
                classify_request(prompt_secret),
                prompt_has_budget(prompt_secret),
            )
            telemetry.record_agent_invocation("Breakfast Advisor")
            telemetry.record_tool_call("breakfast-planner")
            telemetry.record_tool_call("web_search_exa")
            telemetry.record_calorie_lookup()
            telemetry.record_chroma_result(relevant=True, partial=True)
            telemetry.record_chroma_result(relevant=False)
            telemetry.complete()

            run_id = log_chat_request(
                telemetry,
                "success",
                tracking_uri=tracking_uri,
            )

            self.assertIsNotNone(run_id)
            client = MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name(CHAT_EXPERIMENT)
            self.assertIsNotNone(experiment)
            run = client.get_run(run_id)
            self.assertEqual(run.data.metrics["request_success"], 1.0)
            self.assertEqual(run.data.metrics["tool_calls"], 3.0)
            self.assertEqual(run.data.metrics["exa_search_calls"], 1.0)
            self.assertEqual(run.data.metrics["calorie_lookup_calls"], 1.0)
            self.assertEqual(run.data.metrics["chroma_partial_results"], 1.0)
            self.assertEqual(run.data.metrics["chroma_misses"], 1.0)
            self.assertEqual(run.data.params["budget_supplied"], "true")
            artifact_path = client.list_artifacts(run_id)[0].path
            artifact_root = Path(unquote(urlparse(run.info.artifact_uri).path))
            artifact = artifact_root / artifact_path
            summary = json.loads(artifact.read_text(encoding="utf-8"))
            serialized = json.dumps(summary)
            self.assertNotIn(prompt_secret, serialized)
            self.assertEqual(summary["execution_status"], "success")
            self.assertNotIn("prompt", summary)
            self.assertEqual(
                summary["tool_usage"]["chroma_partial_results"],
                1,
            )
            self.assertEqual(summary["tool_usage"]["chroma_misses"], 1)

    def test_concurrent_requests_create_isolated_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = (Path(directory) / "mlruns").as_uri()

            def log_request(index: int) -> str | None:
                telemetry = RequestTelemetry(f"category_{index}", False)
                telemetry.record_agent_invocation(f"Agent {index}")
                telemetry.tool_calls = index
                telemetry.complete()
                return log_chat_request(
                    telemetry,
                    "success",
                    tracking_uri=tracking_uri,
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                run_ids = list(executor.map(log_request, range(4)))

            self.assertTrue(all(run_ids))
            client = MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name(CHAT_EXPERIMENT)
            runs = client.search_runs([experiment.experiment_id])
            self.assertEqual(len(runs), 4)
            self.assertEqual(
                {run.data.params["request_category"] for run in runs},
                {f"category_{index}" for index in range(4)},
            )
            self.assertEqual(
                {run.data.metrics["tool_calls"] for run in runs},
                {float(index) for index in range(4)},
            )

    def test_tracking_failure_is_non_fatal_and_warns(self) -> None:
        telemetry = RequestTelemetry("food_general", False)
        with patch(
            "multi_agent_chatbot.mlflow_tracking._new_client",
            side_effect=OSError("service unavailable"),
        ):
            with self.assertLogs(
                "multi_agent_chatbot.mlflow_tracking",
                level="WARNING",
            ):
                self.assertIsNone(log_chat_request(telemetry, "failed"))

    def test_rag_eval_run_has_summary_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tracking_uri = (Path(directory) / "mlruns").as_uri()
            run_id = log_rag_evaluation(
                {"queries_evaluated": 2.0, "hit_at_3": 0.5},
                {"collection_name": "nutrition_db", "k": "3"},
                tracking_uri=tracking_uri,
            )
            self.assertIsNotNone(run_id)

            client = MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name(
                RAG_EVALUATION_EXPERIMENT
            )
            run = client.get_run(run_id)
            self.assertEqual(run.info.experiment_id, experiment.experiment_id)
            artifacts = client.list_artifacts(run_id)
            self.assertEqual(
                [artifact.path for artifact in artifacts],
                ["evaluation_summary.json"],
            )


if __name__ == "__main__":
    unittest.main()
