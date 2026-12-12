"""Optional FastAPI endpoints for health checks and travel chat."""

import logging
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agents import SQLiteSession

from travel_advisor.service import run_travel_request

logger = logging.getLogger(__name__)
app = FastAPI(title="Travel Advisor API", version="1.0.0")
_SESSION_DB = Path(__file__).with_name("api_conversations.db")


class TravelChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    conversation_id: str | None = Field(default=None, max_length=80)


class TravelChatResponse(BaseModel):
    response: str
    outcome: str
    conversation_id: str


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "travel-advisor"}


@app.post("/travel/chat", response_model=TravelChatResponse)
async def travel_chat(request: TravelChatRequest) -> TravelChatResponse:
    conversation_id = request.conversation_id or str(uuid.uuid4())
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", conversation_id):
        raise HTTPException(status_code=422, detail="Invalid conversation_id.")
    session = SQLiteSession(
        f"travel-api-{conversation_id}",
        db_path=str(_SESSION_DB),
    )
    try:
        result = await run_travel_request(request.message, session=session)
    except Exception as exc:
        logger.error("Travel API request failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="Travel request failed. Please try again.",
        ) from exc
    return TravelChatResponse(
        response=result.text,
        outcome=result.outcome,
        conversation_id=conversation_id,
    )
