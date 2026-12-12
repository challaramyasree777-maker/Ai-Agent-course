"""Single-agent travel assistant used by the introductory chatbot."""

import os
from pathlib import Path

import dotenv
from agents import Agent, WebSearchTool

dotenv.load_dotenv(Path(__file__).resolve().parents[1] / ".env")

travel_agent = Agent(
    name="Travel Advisor",
    model=os.getenv("OPENAI_DEFAULT_MODEL") or None,
    instructions="""
You are a concise, practical travel assistant. Help with destinations,
itineraries, local guidance, budgets, transport, and accommodation. Use web
search for current facts and cite the sources it returns. Clearly label
estimates and uncertainty; never invent prices, opening hours, travel rules,
bookings, or availability. Ask only for essential missing trip details.
""",
    tools=[WebSearchTool()],
)
