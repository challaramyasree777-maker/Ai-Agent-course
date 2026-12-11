"""Evaluate the existing Chroma nutrition collection and log the results."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import dotenv

dotenv.load_dotenv()

if __package__:
    from .mlflow_tracking import log_rag_evaluation
    from .nutrition_agent import nutrition_db
else:
    from mlflow_tracking import log_rag_evaluation
    from nutrition_agent import nutrition_db


def evaluate_collection(
    collection: Any,
    k: int = 3,
    limit: int | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    if k < 1:
        raise ValueError("k must be at least 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    records = collection.get(include=["documents", "metadatas"])
    query_records = []
    for record_id, document, metadata in zip(
        records["ids"],
        records["documents"],
        records["metadatas"],
    ):
        food_item = (
            metadata.get("food_item") if isinstance(metadata, dict) else None
        )
        label = food_item.strip() if isinstance(food_item, str) else None
        query = label or (
            document.strip() if isinstance(document, str) else ""
        )
        if query:
            query_records.append((record_id, query, label))
    query_records.sort(key=lambda record: record[0])
    selected_records = query_records[:limit]
    if not selected_records:
        raise ValueError("The nutrition collection has no usable record text.")

    latencies_ms: list[float] = []
    result_counts: list[int] = []
    hits = 0
    valid_ground_truths = 0

    for _, query, expected_food in selected_records:
        started_at = time.perf_counter()
        results = collection.query(
            query_texts=[query],
            n_results=k,
            include=["metadatas"],
        )
        latencies_ms.append((time.perf_counter() - started_at) * 1000)
        retrieved_metadata = results["metadatas"][0]
        result_counts.append(len(retrieved_metadata))

        if expected_food:
            expected_food = expected_food.casefold()
            valid_ground_truths += 1
            if any(
                isinstance(item, dict)
                and isinstance(item.get("food_item"), str)
                and item["food_item"].strip().casefold() == expected_food
                for item in retrieved_metadata
            ):
                hits += 1

    sorted_latencies = sorted(latencies_ms)
    p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1
    metrics = {
        "collection_record_count": float(collection.count()),
        "queries_evaluated": float(len(selected_records)),
        "ground_truth_labeled_queries": float(valid_ground_truths),
        "retrieval_latency_ms_mean": statistics.fmean(latencies_ms),
        "retrieval_latency_ms_median": statistics.median(latencies_ms),
        "retrieval_latency_ms_p95": sorted_latencies[p95_index],
        "retrieval_results_returned_mean": statistics.fmean(result_counts),
    }
    if valid_ground_truths:
        metrics[f"hit_at_{k}"] = hits / valid_ground_truths

    parameters = {
        "collection_name": collection.name,
        "k": str(k),
        "queries_evaluated": str(len(selected_records)),
        "ground_truth_source": "nutrition_db.metadata.food_item",
        "query_source": "nutrition_db.metadata.food_item_or_document",
    }
    if limit is not None:
        parameters["record_limit"] = str(limit)
    return metrics, parameters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3,
                        help="Number of nearest results to retrieve.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Evaluate only the first N records in stable record-ID order.",
    )
    args = parser.parse_args()

    metrics, parameters = evaluate_collection(
        nutrition_db, k=args.k, limit=args.limit)
    run_id = log_rag_evaluation(metrics, parameters)
    print(
        json.dumps(
            {
                "experiment": "Nutrition_RAG_Evaluation",
                "run_id": run_id,
                "parameters": parameters,
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
