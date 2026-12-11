"""Optional, privacy-conscious MLflow tracking for chatbot and RAG runs."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
APPLICATION_NAME = "Nutrition Multi-Agent Chatbot"
APPLICATION_VERSION = "1.0.0"
CHAT_EXPERIMENT = "Nutrition_Multi_Agent_Chatbot"
RAG_EVALUATION_EXPERIMENT = "Nutrition_RAG_Evaluation"
WORKFLOW_NAME = "breakfast_advisor"


@dataclass(slots=True)
class RequestTelemetry:
    """Aggregated request facts only; deliberately never stores prompt text."""

    request_category: str
    budget_supplied: bool
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: float = field(default_factory=time.perf_counter)
    agents_involved: set[str] = field(default_factory=set)
    agent_invocation_count: int = 0
    tool_calls: int = 0
    exa_search_calls: int = 0
    exa_fetch_calls: int = 0
    calorie_lookup_calls: int = 0
    chroma_relevant_results: int = 0
    chroma_partial_results: int = 0
    chroma_misses: int = 0
    rag_used: bool = False
    exa_search_invoked: bool = False
    guardrail_rejected: bool = False
    guardrail_validation_error: bool = False
    execution_time_seconds: float = 0.0
    initial_agent_update_pending: bool = True

    def record_agent(self, name: str) -> None:
        self.agents_involved.add(name)

    def record_agent_invocation(self, name: str) -> None:
        self.agents_involved.add(name)
        self.agent_invocation_count += 1

    def record_tool_call(self, name: str) -> None:
        self.tool_calls += 1
        normalized_name = name.casefold()
        if "web_search_exa" in normalized_name:
            self.exa_search_calls += 1
            self.exa_search_invoked = True
        elif "web_fetch_exa" in normalized_name:
            self.exa_fetch_calls += 1

    def record_calorie_lookup(self) -> None:
        self.tool_calls += 1
        self.calorie_lookup_calls += 1
        self.rag_used = True

    def record_chroma_result(
        self, *, relevant: bool, partial: bool = False
    ) -> None:
        if not relevant:
            self.chroma_misses += 1
        elif partial:
            self.chroma_partial_results += 1
        else:
            self.chroma_relevant_results += 1

    def complete(self) -> None:
        self.execution_time_seconds = max(
            0.0, time.perf_counter() - self.started_at)


_CURRENT_REQUEST: contextvars.ContextVar[RequestTelemetry | None] = (
    contextvars.ContextVar("nutrition_request_telemetry", default=None)
)
_TRACKING_TASKS: set[asyncio.Task[None]] = set()
_FILE_STORE_WRITE_LOCK = threading.RLock()


def current_request_telemetry() -> RequestTelemetry | None:
    return _CURRENT_REQUEST.get()


def set_current_request_telemetry(
    telemetry: RequestTelemetry,
) -> contextvars.Token[RequestTelemetry | None]:
    return _CURRENT_REQUEST.set(telemetry)


def reset_current_request_telemetry(
    token: contextvars.Token[RequestTelemetry | None],
) -> None:
    _CURRENT_REQUEST.reset(token)


def record_agent_invocation(name: str) -> None:
    telemetry = current_request_telemetry()
    if telemetry is not None:
        telemetry.record_agent_invocation(name)


def record_tool_invocation(name: str) -> None:
    telemetry = current_request_telemetry()
    if telemetry is not None:
        telemetry.record_tool_call(name)


def record_calorie_lookup() -> None:
    telemetry = current_request_telemetry()
    if telemetry is not None:
        telemetry.record_calorie_lookup()


def record_chroma_result(
    *, relevant: bool, partial: bool = False
) -> None:
    telemetry = current_request_telemetry()
    if telemetry is not None:
        telemetry.record_chroma_result(relevant=relevant, partial=partial)


def record_guardrail_validation_error() -> None:
    telemetry = current_request_telemetry()
    if telemetry is not None:
        telemetry.guardrail_validation_error = True


def classify_request(prompt: object) -> str:
    """Return a fixed category label without retaining the supplied prompt."""
    if not isinstance(prompt, str):
        return "invalid_input"
    normalized = prompt.casefold()
    if re.search(
        r"\b(price|prices|cost|costs|budget|cheap|afford)\b|₹",
        normalized,
    ):
        return "food_pricing"
    if re.search(
        r"\b(calorie|calories|nutrition|nutritional|ingredient)\b",
        normalized,
    ):
        return "nutrition_calculation"
    if re.search(
        r"\b(breakfast|meal plan|meal planning|meal ideas)\b",
        normalized,
    ):
        return "breakfast_planning"
    return "food_general"


def prompt_has_budget(prompt: object) -> bool:
    if not isinstance(prompt, str):
        return False
    normalized = prompt.casefold()
    return bool(
        re.search(
            r"\b(budget|spend limit|price limit|cost limit)\b",
            normalized,
        )
        or re.search(r"(?:₹|\$|rs\.?)\s*\d", normalized)
        or re.search(
            r"\b\d+(?:\.\d+)?\s*(?:inr|rupees?|usd|dollars?)\b",
            normalized,
        )
    )


def _tracking_uri(override: str | None = None) -> str:
    configured_uri = override or os.getenv("MLFLOW_TRACKING_URI")
    if configured_uri:
        return configured_uri
    project_root = Path(__file__).resolve().parents[1]
    return (project_root / "mlruns").resolve().as_uri()


def _get_or_create_experiment(client: Any, experiment_name: str) -> str:
    from mlflow.exceptions import MlflowException

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is not None:
        return experiment.experiment_id
    try:
        return client.create_experiment(experiment_name)
    except MlflowException:
        # Another worker may create the same experiment at the same time.
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            raise
        return experiment.experiment_id


def _new_client(tracking_uri: str | None = None) -> Any | None:
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        LOGGER.warning(
            "MLflow is not installed; request tracking is disabled.")
        return None

    return MlflowClient(tracking_uri=_tracking_uri(tracking_uri))


def _write_summary(
    summary: dict[str, Any],
    run_id: str,
    client: Any,
    filename: str = "execution_summary.json",
) -> None:
    with tempfile.TemporaryDirectory(prefix="nutrition-mlflow-") as directory:
        artifact_path = Path(directory) / filename
        artifact_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        client.log_artifact(run_id, str(artifact_path))


def _log_chat_request(
    telemetry: RequestTelemetry,
    execution_status: str,
    error_category: str | None = None,
    tracking_uri: str | None = None,
) -> str | None:
    """Log one completed request in an isolated MLflow run."""
    client = None
    run_id = None
    try:
        client = _new_client(tracking_uri)
        if client is None:
            return None
        experiment_id = _get_or_create_experiment(client, CHAT_EXPERIMENT)
        tags = {
            "workflow_name": WORKFLOW_NAME,
            "execution_status": execution_status,
            "agents_involved": (
                ",".join(sorted(telemetry.agents_involved)) or "none"
            ),
        }
        if error_category:
            tags["error_category"] = error_category
        run = client.create_run(
            experiment_id=experiment_id,
            tags=tags,
            run_name="chat-request",
        )
        run_id = run.info.run_id

        params = {
            "application_name": APPLICATION_NAME,
            "application_version": APPLICATION_VERSION,
            "request_category": telemetry.request_category,
            "agents_invoked": str(telemetry.agent_invocation_count),
            "rag_used": str(telemetry.rag_used).lower(),
            "exa_search_invoked": str(telemetry.exa_search_invoked).lower(),
            "budget_supplied": str(telemetry.budget_supplied).lower(),
        }
        model_name = os.getenv(
            "OPENAI_DEFAULT_MODEL") or os.getenv("OPENAI_MODEL")
        if model_name:
            params["model_name"] = model_name
        for key, value in params.items():
            client.log_param(run_id, key, value)

        metrics = {
            "request_execution_time_seconds": telemetry.execution_time_seconds,
            "agents_invoked": float(telemetry.agent_invocation_count),
            "distinct_agents_involved": float(len(telemetry.agents_involved)),
            "tool_calls": float(telemetry.tool_calls),
            "exa_search_calls": float(telemetry.exa_search_calls),
            "exa_fetch_calls": float(telemetry.exa_fetch_calls),
            "calorie_lookup_calls": float(telemetry.calorie_lookup_calls),
            "chroma_relevant_results": float(
                telemetry.chroma_relevant_results
            ),
            "chroma_partial_results": float(
                telemetry.chroma_partial_results
            ),
            "chroma_misses": float(telemetry.chroma_misses),
            "request_success": float(execution_status == "success"),
            "guardrail_rejected": float(telemetry.guardrail_rejected),
        }
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)

        summary = {
            "schema_version": 1,
            "request_id": telemetry.request_id,
            "workflow_name": WORKFLOW_NAME,
            "execution_status": execution_status,
            "error_category": error_category,
            "agents_involved": sorted(telemetry.agents_involved),
            "tool_usage": {
                "tool_calls": telemetry.tool_calls,
                "exa_search_calls": telemetry.exa_search_calls,
                "exa_fetch_calls": telemetry.exa_fetch_calls,
                "calorie_lookup_calls": telemetry.calorie_lookup_calls,
                "chroma_relevant_results": (
                    telemetry.chroma_relevant_results
                ),
                "chroma_partial_results": telemetry.chroma_partial_results,
                "chroma_misses": telemetry.chroma_misses,
                "rag_used": telemetry.rag_used,
                "exa_search_invoked": telemetry.exa_search_invoked,
            },
            "metrics": metrics,
        }
        _write_summary(summary, run_id, client)
        client.set_terminated(
            run_id,
            status="FAILED" if execution_status == "failed" else "FINISHED",
        )
        return run_id
    except Exception as exc:
        if client is not None and run_id is not None:
            try:
                client.set_terminated(run_id, status="FAILED")
            except Exception as termination_error:
                LOGGER.warning(
                    "Could not finalize MLflow run (%s).",
                    type(termination_error).__name__,
                )
        LOGGER.warning(
            "MLflow request tracking failed (%s); "
            "chatbot response is unaffected.",
            type(exc).__name__,
        )
        return None


def log_chat_request(
    telemetry: RequestTelemetry,
    execution_status: str,
    error_category: str | None = None,
    tracking_uri: str | None = None,
) -> str | None:
    # MLflow's local FileStore is not safe for concurrent writes from threads.
    with _FILE_STORE_WRITE_LOCK:
        return _log_chat_request(
            telemetry,
            execution_status,
            error_category,
            tracking_uri,
        )


def _log_rag_evaluation(
    metrics: dict[str, float],
    parameters: dict[str, str],
    tracking_uri: str | None = None,
) -> str | None:
    """Log one retrieval evaluation run without making tracking mandatory."""
    client = None
    run_id = None
    try:
        client = _new_client(tracking_uri)
        if client is None:
            return None
        experiment_id = _get_or_create_experiment(
            client, RAG_EVALUATION_EXPERIMENT)
        run = client.create_run(
            experiment_id=experiment_id,
            tags={
                "workflow_name": "nutrition_rag_evaluation",
                "execution_status": "success",
            },
            run_name="nutrition-rag-evaluation",
        )
        run_id = run.info.run_id
        for key, value in parameters.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        _write_summary(
            {
                "schema_version": 1,
                "experiment": RAG_EVALUATION_EXPERIMENT,
                "parameters": parameters,
                "metrics": metrics,
            },
            run_id,
            client,
            "evaluation_summary.json",
        )
        client.set_terminated(run_id, status="FINISHED")
        return run_id
    except Exception as exc:
        if client is not None and run_id is not None:
            try:
                client.set_terminated(run_id, status="FAILED")
            except Exception as termination_error:
                LOGGER.warning(
                    "Could not finalize MLflow evaluation run (%s).",
                    type(termination_error).__name__,
                )
        LOGGER.warning(
            "MLflow RAG evaluation logging failed (%s).",
            type(exc).__name__,
        )
        return None


def log_rag_evaluation(
    metrics: dict[str, float],
    parameters: dict[str, str],
    tracking_uri: str | None = None,
) -> str | None:
    with _FILE_STORE_WRITE_LOCK:
        return _log_rag_evaluation(metrics, parameters, tracking_uri)


def schedule_chat_request_tracking(
    telemetry: RequestTelemetry,
    execution_status: str,
    error_category: str | None = None,
) -> None:
    """Move blocking MLflow I/O off the Chainlit event loop."""
    task = asyncio.create_task(
        asyncio.to_thread(
            log_chat_request,
            telemetry,
            execution_status,
            error_category,
        )
    )
    _TRACKING_TASKS.add(task)
    task.add_done_callback(_TRACKING_TASKS.discard)
