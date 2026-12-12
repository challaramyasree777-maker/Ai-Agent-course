# Travel Advisor

This is the repository's Travel Advisor multi-agent application. It uses the
OpenAI Agents SDK, Chainlit, and optional Exa MCP integration.

## Setup

From the repository root, install the project's requirements. Create `.env`
from the template only if it does not already exist; otherwise add only missing
settings so existing credentials are preserved:

```bash
python -m pip install -r requirements.txt
if [ ! -e .env ] && [ ! -L .env ]; then cp .env.template .env; fi
```

Set `OPENAI_API_KEY` to run agents. The existing
`OPENAI_DEFAULT_MODEL` controls the model (default: `gpt-5-nano`). Set
`EXA_API_KEY` to enable live web research; without it, live prices and
availability are not claimed. MLflow tracking is optional and defaults to a
local `./mlflow.db` store.

## Run the Chainlit chatbot

```bash
cd travel_advisor
chainlit run app.py --host 0.0.0.0 --port 8000
```

For the legacy course launch command, run
`bash multi_agent_chatbot/run_chatbot.sh` from the repository root.

The Chainlit session retains conversation history using the Agents SDK
`SQLiteSession`, with a unique session per Chainlit conversation. Structured
trip details and the original request are retained across follow-ups, and the
same session is passed to every specialist and orchestrator run. Flexible dates
are accepted; the chatbot asks only for missing essentials. Every complete
itinerary request runs all four specialists, and agent/tool activity is shown
in the conversation steps.

Optional username/password authentication is enabled when
`CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`, and `CHAINLIT_PASSWORD` are
configured.

## Architecture

```text
Traveler
  -> Chainlit UI or FastAPI
  -> shared request service
       -> travel-scope and trip-detail checks
       -> itinerary planner
       -> destination research (optional Exa MCP)
       -> budget research
       -> transport and accommodation research
       -> Travel Advisor orchestrator
  -> sourced plan, uncertainty labels, and budget comparison
  -> SQLite conversation state; aggregate-only optional MLflow tracking
```

The four specialists are invoked for a complete planning request. The
orchestrator combines their results, while the shared service persists
conversation state and checks itinerary and budget completeness.

## Run the optional FastAPI service

```bash
uvicorn travel_advisor.api:app --host 0.0.0.0 --port 8001
```

Health check: `GET http://localhost:8001/health`

Chat: `POST http://localhost:8001/travel/chat` with JSON such as:

```json
{
  "message": "Plan a 5-day trip to Tokyo from London in October, with museums and food.",
  "conversation_id": "tokyo-trip"
}
```

The conversation ID can be reused to continue its saved conversation.

## MLflow tracking

Runs use the `travel-advisor` experiment by default, stored locally in
`./mlflow.db`. Only the configured model
name, fixed specialist count, outcome, duration, aggregate agent/tool/handoff
counts, error class, and whether a turn is an initial request or follow-up are
recorded. Prompts, responses, trip details, conversation identifiers, names,
and other user data are not logged.

Start the UI from the repository root:

```bash
mlflow ui --backend-store-uri sqlite:///./mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` and select the `travel-advisor` experiment. For a
remote tracking server, set `MLFLOW_TRACKING_URI` and open that server's MLflow
UI. Tracking failures are logged without preventing the chatbot from responding.
