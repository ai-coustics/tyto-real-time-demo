# Agents

Start with [HANDOFF.md](HANDOFF.md): current state, what is unverified, the test tools.
Then [README.md](README.md) for the architecture and the decision rules.

- Run: `.venv/bin/python bot.py` (port 7860, no autoreload). Tests: `.venv/bin/python -m pytest`.
- Work on `ver/pipecat-film-demo`. It is local only: never push or open a PR unless asked, and commit only when asked.
- Policy changes: replay real calls with `tools/replay.py` before and after, add a test, update README.
- `web/tokens.css` and `web/components.css` are a design handoff: do not edit them.
- Pipecat is pinned to 1.16.0; several classes rely on its private names.
- No em dashes in any text. Answer first, keep it short, say what was not tested.
