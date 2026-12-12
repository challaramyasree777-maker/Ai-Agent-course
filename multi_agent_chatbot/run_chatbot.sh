#!/bin/bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root/multi_agent_chatbot"
exec chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0
