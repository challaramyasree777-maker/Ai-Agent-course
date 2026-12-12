"""Privacy-conscious, best-effort MLflow tracking for Travel Advisor runs."""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


class TravelRunTracker:
    """Record aggregate metadata; never persist prompts or responses."""

    def __init__(
        self,
        *,
        turn_kind: str = "request",
        turn_number: int = 1,
    ) -> None:
        self._mlflow: Any = None
        self._run_started = False
        try:
            import mlflow

            self._mlflow = mlflow
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or ("sqlite:///./mlflow.db")
            experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME") or ("travel-advisor")
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            mlflow.start_run(run_name="travel-advisor")
            self._run_started = True
            mlflow.log_params(
                {
                    "model": os.getenv("OPENAI_DEFAULT_MODEL", "default"),
                    "specialist_count": 4,
                    "turn_kind": turn_kind,
                    "turn_number": turn_number,
                }
            )
        except Exception as exc:
            if self._run_started and self._mlflow is not None:
                try:
                    self._mlflow.end_run(status="FAILED")
                except Exception:
                    logger.warning("MLflow run cleanup failed during setup.")
            self._mlflow = None
            self._run_started = False
            logger.warning(
                "MLflow tracking unavailable; continuing without tracking " "(%s).",
                type(exc).__name__,
            )

    def finish(
        self,
        *,
        outcome: str,
        duration_seconds: float,
        agent_invocations: int = 0,
        tool_invocations: int = 0,
        handoffs: int = 0,
        agent_usage: dict[str, int] | None = None,
        tool_usage: dict[str, int] | None = None,
        error_type: str | None = None,
    ) -> None:
        if not self._run_started or self._mlflow is None:
            return
        try:
            self._mlflow.log_metrics(
                {
                    "duration_seconds": duration_seconds,
                    "agent_invocations": agent_invocations,
                    "tool_invocations": tool_invocations,
                    "handoffs": handoffs,
                    "success": float(outcome in {"success", "partial_success"}),
                    "partial_success": float(outcome == "partial_success"),
                    "rejected": float(outcome == "rejected"),
                    "needs_details": float(outcome == "needs_details"),
                    **{
                        f"agent_{name}_calls": count
                        for name, count in (agent_usage or {}).items()
                    },
                    **{
                        f"tool_{name}_calls": count
                        for name, count in (tool_usage or {}).items()
                    },
                }
            )
            self._mlflow.set_tag("outcome", outcome)
            if error_type:
                self._mlflow.set_tag("error_type", error_type)
            status = "FAILED" if outcome == "error" else "FINISHED"
            self._mlflow.end_run(status=status)
        except Exception as exc:
            logger.warning(
                "MLflow could not finish this run (%s); travel response "
                "is unaffected.",
                type(exc).__name__,
            )
            try:
                self._mlflow.end_run(status="FAILED")
            except Exception:
                logger.warning("MLflow run cleanup also failed.")
        finally:
            self._run_started = False
