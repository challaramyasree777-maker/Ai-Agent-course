"""Compatibility entry point for the Travel Advisor Chainlit application."""

import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parents[1])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from travel_advisor.app import auth_callback, on_chat_start, on_message
