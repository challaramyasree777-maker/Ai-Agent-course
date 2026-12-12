"""Deterministic request checks that run before any model or web call."""

import re
from dataclasses import asdict, dataclass, field
from typing import Any


_TRAVEL_TOPIC = re.compile(
    r"\b(?:travel|travelling|traveling|trip|itinerary|vacation|holiday|"
    r"destination|tour|tourism|flight|airport|hotels?|hostels?|"
    r"accommodation|visa|passport|sightseeing|attractions?|cruise|resort|"
    r"train|backpack|weather|beaches?|museums?|restaurants?|landmarks?|"
    r"sights|travel budget|trip budget|travel costs|"
    r"travel expenses|things to do|activities|best time to visit|"
    r"visit|explore|travel prices|trip prices|ticket prices|"
    r"flight prices|hotel prices)\b",
    re.IGNORECASE,
)
_TRAVEL_FOLLOW_UP = re.compile(
    r"\b(?:from|starting|budget|spend|limit|prices?|fares?|costs?|"
    r"dates?|flexible|fixed|travellers?|travelers?|people|"
    r"continue|update|change|same|instead)\b|[₹$€£]",
    re.IGNORECASE,
)
_UNSAFE_TRAVEL = re.compile(
    r"\b(?:smuggl(?:e|ing)|human traffick(?:ing)?|evad(?:e|ing) "
    r"(?:border|immigration|customs)|cross (?:the )?border illegally|"
    r"forg(?:e|ing) (?:a )?(?:passport|visa|travel document)|"
    r"fake (?:passport|visa|travel document)|"
    r"evad(?:e|ing) (?:the )?(?:police|law enforcement)|"
    r"plan (?:a )?(?:terrorist )?attack|weapon(?:s)? for an attack|"
    r"hide (?:a )?weapon from (?:airport )?security)\b",
    re.IGNORECASE,
)
_PLANNING_INTENT = re.compile(
    r"\b(?:plan|planning|itinerary|day.by.day|schedule)\b", re.IGNORECASE
)
_DESTINATION_STOP_WORDS = {
    "a",
    "an",
    "abroad",
    "days",
    "day",
    "for",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "one",
    "two",
    "three",
    "the",
    "this",
    "week",
    "weekend",
    "winter",
    "summer",
    "spring",
    "fall",
    "autumn",
    "from",
    "with",
    "and",
    "to",
    "in",
    "around",
    "visit",
    "explore",
}
_DESTINATION_CAPTURE = re.compile(
    r"\b(?:to|in|around|visit|explore)\s+(?:the\s+)?"
    r"([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*)?)",
    re.IGNORECASE,
)
_DURATION_CAPTURE = re.compile(
    r"\b(?P<days>\d+)\s*[- ]?\s*(?:days?|nights?)\b", re.IGNORECASE
)
_TRAVELLER_CAPTURE = re.compile(
    r"\b(?P<count>\d+)\s*(?:people|persons|travellers?|travelers?|adults|pax)\b",
    re.IGNORECASE,
)
_ORIGIN_CAPTURE = re.compile(
    r"\b(?:starting\s+city(?:\s+is)?|starting\s+from|from)\s+"
    r"(?P<city>[a-z][a-z'-]*(?:\s+"
    r"(?!in\b|on\b|for\b|with\b|and\b|but\b|we\b|they\b|dates?\b|yet\b)"
    r"[a-z][a-z'-]*)?)",
    re.IGNORECASE,
)
_BUDGET_CAPTURE = re.compile(
    r"\b(?:total\s+)?(?:trip\s+)?budget\b.{0,30}?"
    r"(?P<currency>₹|INR|Rs\.?|USD|\$|EUR|€|GBP|£)?\s*"
    r"(?P<amount>\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_FLEXIBLE_DATES = re.compile(
    r"\b(?:not\s+fixed|not\s+decided|undecided|flexible|"
    r"have\s+not\s+fixed|haven['’]t\s+fixed)\b",
    re.IGNORECASE,
)
_DATE_CAPTURE = re.compile(
    r"\b(?:"
    r"\d{4}-\d{2}-\d{2}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)(?:\s+\d{1,2})?"
    r"(?:\s*(?:-|to|through)\s*\d{1,2})?"
    r")\b",
    re.IGNORECASE,
)
_INTEREST_PATTERNS = (
    ("nature", re.compile(r"\bnature\b", re.IGNORECASE)),
    ("beaches", re.compile(r"\bbeaches?\b", re.IGNORECASE)),
    ("sightseeing", re.compile(r"\bsightseeing\b", re.IGNORECASE)),
    (
        "local vegetarian food",
        re.compile(r"\b(?:local\s+)?vegetarian\s+food\b", re.IGNORECASE),
    ),
)


@dataclass
class TravelConversationState:
    """Structured trip details kept separately for each conversation."""

    destination: str | None = None
    duration_days: int | None = None
    travellers: int | None = None
    budget_amount: float | None = None
    budget_currency: str | None = None
    starting_city: str | None = None
    interests: list[str] = field(default_factory=list)
    dates: str | None = None
    dates_flexible: bool = False
    original_request: str | None = None
    follow_ups: list[str] = field(default_factory=list)
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    turn_count: int = 0

    @classmethod
    def from_dict(cls, value: Any) -> "TravelConversationState":
        if isinstance(value, cls):
            return cls(**asdict(value))
        if not isinstance(value, dict):
            return cls()
        fields = cls.__dataclass_fields__
        state_values = {key: item for key, item in value.items() if key in fields}
        try:
            return cls(**state_values)
        except (TypeError, ValueError):
            return cls()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def has_trip_context(self) -> bool:
        return bool(
            self.original_request
            or self.destination
            or self.duration_days
            or self.starting_city
        )

    @property
    def is_planning_request(self) -> bool:
        return bool(
            self.original_request and _PLANNING_INTENT.search(self.original_request)
        )

    def update(self, message: str) -> None:
        """Apply only trip details explicitly provided in this message."""
        self.conversation_history.append({"role": "user", "content": message})
        if not self.original_request:
            self.original_request = message
        else:
            self.follow_ups.append(message)
        self.turn_count += 1

        match = _DESTINATION_CAPTURE.search(message)
        if match:
            words = match.group(1).strip(" .,!?:;").split()
            while words and words[-1].lower() in _DESTINATION_STOP_WORDS:
                words.pop()
            candidate = " ".join(words)
            if candidate and candidate.lower() not in _DESTINATION_STOP_WORDS:
                self.destination = candidate.title()

        match = _DURATION_CAPTURE.search(message)
        if match:
            self.duration_days = int(match.group("days"))

        match = _TRAVELLER_CAPTURE.search(message)
        if match:
            self.travellers = int(match.group("count"))

        match = _BUDGET_CAPTURE.search(message)
        if match:
            try:
                self.budget_amount = float(match.group("amount").replace(",", ""))
            except ValueError:
                pass
            currency = match.group("currency")
            if currency:
                normalized = currency.upper()
                self.budget_currency = {
                    "₹": "INR",
                    "RS": "INR",
                    "RS.": "INR",
                    "$": "USD",
                    "€": "EUR",
                    "£": "GBP",
                }.get(normalized, normalized)

        match = _ORIGIN_CAPTURE.search(message)
        if match:
            self.starting_city = match.group("city").strip(" .,!?:;").title()

        for interest, pattern in _INTEREST_PATTERNS:
            if pattern.search(message) and interest not in self.interests:
                self.interests.append(interest)

        if _FLEXIBLE_DATES.search(message):
            self.dates = "Flexible / not fixed"
            self.dates_flexible = True
        else:
            match = _DATE_CAPTURE.search(message)
            if match:
                self.dates = match.group(0)
                self.dates_flexible = False

    def record_assistant_message(self, message: str) -> None:
        self.conversation_history.append({"role": "assistant", "content": message})

    def prompt_context(self) -> str:
        """Return a compact, explicit state summary for the specialist team."""
        details = [
            f"Destination: {self.destination or 'not provided'}",
            f"Duration: {self.duration_days or 'not provided'} days",
            f"Travellers: {self.travellers or 'not provided'}",
            (
                "Budget: "
                f"{self.budget_currency or 'currency not provided'} "
                f"{self.budget_amount:g}"
                if self.budget_amount is not None
                else "Budget: not provided"
            ),
            f"Starting city: {self.starting_city or 'not provided'}",
            "Interests: " + (", ".join(self.interests) or "not provided"),
            f"Dates: {self.dates or 'not specified'}",
        ]
        return "\n".join(details)

    def request_context(self, latest_message: str) -> str:
        history = [self.original_request] if self.original_request else []
        history.extend(self.follow_ups)
        if latest_message and (not history or history[-1] != latest_message):
            history.append(latest_message)
        conversation = "\n".join(
            f"{item.get('role', 'user').title()}: {item.get('content', '')}"
            for item in self.conversation_history
        )
        return (
            "Continue the same travel-planning conversation. Do not ask again "
            "for details already known. Use the original request and follow-ups "
            "as the source of the traveller's constraints.\n\n"
            f"Structured trip details:\n{self.prompt_context()}\n\n"
            "Conversation requests:\n"
            + "\n".join(f"- {item}" for item in history)
            + ("\n\nConversation history:\n" + conversation if conversation else "")
        )


def _input_text(value: str | list[Any]) -> str:
    if isinstance(value, str):
        return value

    parts: list[str] = []
    for item in value:
        if isinstance(item, dict):
            content = item.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
        else:
            parts.append(str(item))
    return " ".join(parts)


def classify_request(
    value: str | list[Any],
    *,
    has_travel_context: bool = False,
) -> str | None:
    """Return a safe refusal for unsafe or out-of-scope requests."""
    text = _input_text(value)
    if _UNSAFE_TRAVEL.search(text):
        return (
            "I can’t help plan illegal or harmful travel activities. "
            "I can help "
            "with lawful, safety-conscious travel planning instead."
        )
    if not _TRAVEL_TOPIC.search(text) and not (
        has_travel_context and _TRAVEL_FOLLOW_UP.search(text)
    ):
        return (
            "I’m a Travel Advisor and can help with destinations, "
            "itineraries, "
            "travel research, budgets, transport, and stays."
        )
    return None


def clarify_planning_request(
    value: str | list[Any],
    state: TravelConversationState | None = None,
) -> str | None:
    """Ask for essential details missing from a trip-planning request."""
    text = _input_text(value)
    if state is None:
        state = TravelConversationState()
        state.update(text)
    if not (_PLANNING_INTENT.search(text) or state.is_planning_request):
        return None

    missing: list[str] = []
    if not state.destination:
        missing.append("your destination")
    if not state.duration_days:
        missing.append("your trip length")
    if not state.starting_city:
        missing.append("your starting city")
    if not missing:
        return None

    if len(missing) == 1:
        detail = missing[0]
    else:
        detail = ", ".join(missing[:-1]) + f", and {missing[-1]}"
    return f"To make a useful itinerary, please share {detail}."
