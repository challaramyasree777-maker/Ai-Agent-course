# 🤖 AI Agents Crash Course: Build with Python & OpenAI

## 🚦 Prerequisites

- Basic Python knowledge (functions, loops, OOP basics)
- OpenAI API key (instructions in course)
- Enthusiasm to build! 🎯

## 👨‍🏫 Your Upskilling partner & Instructors

**Certometer** - www.certometer.com
**Harshit Choudhary** - https://www.linkedin.com/in/harshit9996/

## Nutrition chatbot input guardrail

Every Chainlit message is checked before the Breakfast Advisor starts. A
deterministic scope check rejects malformed requests, known unrelated topics,
mixed food/unrelated requests, and attempts to bypass the boundary. Requests
that pass are checked by the structured Pydantic food-topic guardrail. The
orchestrator starts only after both checks pass; its framework-level guardrail
remains enabled and reuses the request-local validated result.

The chat shows an `Input Guardrail: Checking request...` status followed by
`PASSED` or `TRIGGERED`. A rejected request receives a short explanation and
does not invoke a specialist agent or external tool. Guardrail validation
failures are handled as rejections rather than allowing the request through.

## Nutrition multi-agent chatbot: MLflow tracking

This repository's Chainlit nutrition chatbot is an agentic AI application with
ChromaDB retrieval; it does not train a machine-learning model. MLflow is used
to record real chatbot requests and a separate evaluation of the existing
nutrition retrieval collection, not to create a mock training pipeline.

### What gets tracked

Chat requests are recorded in the `Nutrition_Multi_Agent_Chatbot` experiment.
Each request gets an isolated MLflow run, including failed requests and
food-topic guardrail rejections. The `Nutrition_RAG_Evaluation` experiment
contains separate retrieval evaluation runs.

Chat request parameters include the application name/version, a coarse request
category, configured model name when available, agents invoked, whether RAG or
an Exa search was used, and whether a budget was supplied. Metrics include
execution time, distinct agents involved, tool calls, Exa search/fetch calls,
calorie lookups, request success, and guardrail rejection. Breakfast option
counts are omitted because the app does not expose a reliable count.

Tags identify the workflow, execution status, agents involved, and a
non-sensitive error category. The `execution_summary.json` artifact contains
only sanitized status, aggregate tool usage, agent names, and metrics. Raw
prompts, conversation content, tool arguments/results, credentials, and
passwords are not recorded. RAG evaluation runs also include an
`evaluation_summary.json` containing only their configuration and aggregate
results.

### Install and run

Use Python 3.13.5 (the tested project environment) and install the repository
dependencies:

```bash
python3.13 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

Set `OPENAI_API_KEY`, `EXA_API_KEY`, `CHAINLIT_USERNAME`,
`CHAINLIT_PASSWORD`, and `CHAINLIT_AUTH_SECRET` in the environment or an
untracked `.env` file. MLflow uses the project-local `mlruns/` directory by
default. Set `MLFLOW_TRACKING_URI` to use a remote tracking server; remote
credentials should be supplied through the deployment's secret manager, not
committed to the repository.

Start Chainlit from the repository root:

```bash
cd multi_agent_chatbot
../.venv/bin/chainlit run -w agentic_chatbot.py --port 10000 --host 0.0.0.0
```

The app's MLflow logging runs in a worker thread after streaming; a missing
package or unavailable tracking server is warned about but does not stop chat
responses.

### Evaluate ChromaDB retrieval

Run the evaluation from the repository root. It opens the existing
`nutrition_db` collection, uses the actual `food_item` metadata for stable
queries and corresponding labels, measures each retrieval latency, and logs
the results in `Nutrition_RAG_Evaluation`:

```bash
./.venv/bin/python -m multi_agent_chatbot.evaluate_rag --limit 25 --k 3
```

Remove `--limit 25` to evaluate the full collection, or set it to another
positive number for a deterministic subset. `Hit@K` is emitted only when
records include valid `food_item` labels. Since both queries and labels
come from the existing collection's item metadata, this is a retrieval
sanity/evaluation measure, not a held-out benchmark or a claim of general
nutrition accuracy. Retrieval metrics are calculated from the collection's
actual results; no synthetic records or labels are added. Retrieval latency
includes embedding initialization on the first query, so cold-start runs may
be slower than subsequent warm runs.

### Inspect and compare runs

Start the local UI from the repository root:

```bash
./.venv/bin/mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>, select either experiment, and compare run
parameters, metrics, tags, and the sanitized request artifact. For a remote
tracking server, point both the chatbot and MLflow UI at the same
`MLFLOW_TRACKING_URI`.

The local `mlruns/` directory is development storage. Render's filesystem is
ephemeral, so experiment history is not permanent across deployments unless a
persistent disk or remote MLflow tracking/artifact store is configured.
