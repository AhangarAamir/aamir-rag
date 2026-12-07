"""CLI for the query agent: `uv run python main.py query [--user EMAIL] [question]`.

--user runs the question as that user, so folder access rules apply.
"""

from __future__ import annotations

import sys

from legal_rag.config import QUERY_SESSION_ID
from legal_rag.agents.query import build_query_agent


def _pop_user(args: list[str]) -> tuple[str | None, list[str]]:
    user = None
    rest: list[str] = []
    it = iter(args)
    for arg in it:
        if arg == "--user":
            user = next(it, None)
        elif arg.startswith("--user="):
            user = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    return (user or None), rest


def main() -> None:
    user, args = _pop_user(sys.argv[1:])
    agent = build_query_agent()
    session_kw = {"session_id": QUERY_SESSION_ID}
    if user:
        session_kw = {"session_id": f"{QUERY_SESSION_ID}-{user.strip().lower()}", "user_id": user}
    if args:
        agent.print_response(" ".join(args), stream=True, **session_kw)
        return

    print("Query agent ready. Tools: get_clause / find_definition / search_documents / read_pages / source reads.")
    print(f"Session: {session_kw['session_id']} (summary + last N turns persisted)")
    if user:
        print(f"User: {user} (folder access rules apply)")
    print("Ctrl-C to exit.\n")
    while True:
        try:
            message = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message or message.lower() in {"q", "quit", "exit"}:
            return
        agent.print_response(message, stream=True, **session_kw)


if __name__ == "__main__":
    main()
