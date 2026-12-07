"""Folder access CLI: `uv run python main.py access audit|check EMAIL`.

Both commands only read data/index.db and the rules file; nothing is changed.
"""

from __future__ import annotations

import json
import sys

from legal_rag import access

USAGE = (
    "uv run python main.py access audit           # what each rule covers, run before enabling\n"
    "uv run python main.py access check EMAIL     # what one user can access"
)


def access_main(args: list[str]) -> None:
    cmd = args[0].lower() if args else ""
    if cmd == "audit":
        print(json.dumps(access.audit(), indent=2, ensure_ascii=False))
        return
    if cmd == "check" and len(args) > 1:
        print(json.dumps(access.check(args[1]), indent=2, ensure_ascii=False))
        return
    print(USAGE)
    sys.exit(1)
