# AI Agents Crash Course: Travel Advisor Resources

## Environment setup

1. Create an OpenAI API key at https://platform.openai.com/api-keys.
2. Copy `.env.template` to `.env` if you do not already have a `.env` file, then set `OPENAI_API_KEY`.
3. Open `notebooks/simplest_agent.ipynb` and work through the travel-agent examples.

The notebook lessons cover simple agents, tool calling, memory, guardrails,
retrieval, web search, MCP, and multi-agent orchestration. The runnable
multi-agent Travel Advisor is documented in
[`travel_advisor/README.md`](travel_advisor/README.md).

## Observability and tools

- [Understanding async/await in Python](https://realpython.com/async-io-python/)
- [OpenAI Tracing UI](https://platform.openai.com/logs?api=traces)
- [OpenAI Agents SDK tools](https://openai.github.io/openai-agents-python/tools/)
- [Exa Search](https://exa.ai/)
- [Smithery MCP Hub](https://smithery.ai/)

Set `EXA_API_KEY` to enable optional Exa MCP research. The travel lessons label
sample knowledge-base notes as illustrative and require live prices,
availability, and travel rules to be verified against current sources.

## Running the chatbot

From the repository root:

```bash
bash multi_agent_chatbot/run_chatbot.sh
```

For optional Chainlit login, set `CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`,
and `CHAINLIT_PASSWORD` in `.env`.

## Travel Guide RAG data

[`data/travel_guides.csv`](data/travel_guides.csv) contains sample destination
notes used by the RAG setup lessons. These notes are illustrative rather than
current travel advice. The notebook and Python setup utility can create a
Chroma collection or a text guide database from this file.

## ChatKit

- [The OpenAI ChatKit Starter App](https://github.com/openai/openai-chatkit-starter-app)

The raw nutrition datasets are retained as legacy source assets and are not
used by the current Travel Advisor agent lessons.
