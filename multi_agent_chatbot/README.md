# Travel Advisor multi-agent app

The Travel Advisor implementation lives in
[`travel_advisor/`](../travel_advisor/README.md). This directory retains a
legacy launch command for existing course instructions.

From the repository root:

```bash
bash multi_agent_chatbot/run_chatbot.sh
```

Or launch the app directly:

```bash
cd travel_advisor
chainlit run app.py --host 0.0.0.0 --port 8000
```

Configure `OPENAI_API_KEY` to run the agents. Set `EXA_API_KEY` for live
research; without it, current prices and availability are not claimed. Optional
Chainlit username/password authentication uses `CHAINLIT_USERNAME`,
`CHAINLIT_PASSWORD`, and `CHAINLIT_AUTH_SECRET`.
