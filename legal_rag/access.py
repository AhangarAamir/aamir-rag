"""Folder-level access control, decided at query time from documents.rel_path.

Rules live in a JSON file (ACCESS_RULES_FILE, default data/access_rules.json):

    {
      "enabled": true,
      "unlisted_users": "all",          # "all" = users on no list see everything; "none" = nothing
      "admins": ["someone@ril.com"],    # always see everything
      "rules": [
        {"name": "PSC/RSC/JOA/PML/PEL – Document Center",
         "folders": ["PSC", "RSC", "JOA", "PML", "PEL"],
         "users": ["sanjay.roy@ril.com", "..."]}
      ]
    }

A user named on one or more rules may access only the folders of those rules.
A user named on no rule (or a request without a user) follows "unlisted_users".
Folders are path prefixes relative to CORPUS_DIR, matched case-insensitively on
folder boundaries ("PSC" matches "PSC/x.pdf", not "PSCX/x.pdf"). Users are emails,
compared case-insensitively.

Nothing here touches the index: no re-ingest is needed to add or change rules,
and the file is re-read when it changes on disk.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agno.utils.log import log_error, log_info

from legal_rag.config import ACCESS_RULES_FILE
from legal_rag.index import store


@dataclass(frozen=True)
class Rule:
    name: str
    folders: tuple[str, ...]
    users: frozenset[str]


@dataclass(frozen=True)
class Rules:
    enabled: bool = False
    unlisted_all: bool = True
    admins: frozenset[str] = frozenset()
    rules: tuple[Rule, ...] = ()
    # Identifies this version of the rules for caches.
    key: str = "off"


# Used when the file exists but has never been valid: nobody gets anything,
# so a broken rules file can never open restricted folders.
_LOCKED = Rules(enabled=True, unlisted_all=False, key="locked")

_lock = threading.Lock()
_state: dict[str, Any] = {"path": None, "mtime": None, "rules": Rules()}
_allowed_cache: dict[tuple[str, str, int], frozenset[int]] = {}


def normalize_user(user: Optional[str]) -> str:
    return (user or "").strip().lower()


def normalize_folder(folder: str) -> str:
    return "/".join(p for p in str(folder or "").replace("\\", "/").strip().lower().split("/") if p and p != ".")


def _parse(data: dict[str, Any], key: str) -> Rules:
    if not isinstance(data, dict):
        raise ValueError("the rules file must hold a JSON object")
    unlisted = str(data.get("unlisted_users", "all")).strip().lower()
    if unlisted not in {"all", "none"}:
        raise ValueError('"unlisted_users" must be "all" or "none"')
    rules: list[Rule] = []
    for index, raw in enumerate(data.get("rules") or [], start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"rule {index} must be an object")
        folders = tuple(f for f in (normalize_folder(x) for x in raw.get("folders") or []) if f)
        users = frozenset(u for u in (normalize_user(x) for x in raw.get("users") or []) if u)
        if not folders:
            raise ValueError(f"rule {index} ({raw.get('name', '')!r}) has no folders")
        if not users:
            raise ValueError(f"rule {index} ({raw.get('name', '')!r}) has no users")
        rules.append(Rule(str(raw.get("name") or f"rule {index}"), folders, users))
    return Rules(
        enabled=bool(data.get("enabled", True)),
        unlisted_all=unlisted == "all",
        admins=frozenset(u for u in (normalize_user(x) for x in data.get("admins") or []) if u),
        rules=tuple(rules),
        key=key,
    )


def load_rules(path: Optional[Path] = None) -> Rules:
    """Current rules. Re-read when the file changes; an invalid file keeps the last good rules."""
    path = Path(path or ACCESS_RULES_FILE)
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        mtime = None
    with _lock:
        if _state["path"] == str(path) and _state["mtime"] == mtime:
            return _state["rules"]
        previous_good = _state["rules"] if _state["path"] == str(path) and _state["rules"].key != "locked" else None
        if mtime is None:
            rules = Rules()
        else:
            try:
                rules = _parse(json.loads(path.read_text(encoding="utf-8")), f"{path}:{mtime}")
                log_info(f"Access rules loaded from {path}: {len(rules.rules)} rule(s), enabled={rules.enabled}")
            except Exception as exc:
                log_error(f"Access rules file {path} is invalid ({exc}); {'keeping the previous rules' if previous_good else 'blocking all access until it is fixed'}.")
                rules = previous_good or _LOCKED
        _state.update(path=str(path), mtime=mtime, rules=rules)
        _allowed_cache.clear()
        return rules


def path_in(rel_path: str, folders: tuple[str, ...] | list[str]) -> bool:
    rel = normalize_folder(rel_path)
    return any(rel == f or rel.startswith(f + "/") for f in folders)


def folders_for(user: Optional[str], rules: Optional[Rules] = None) -> Optional[tuple[str, ...]]:
    """Folders the user may access. None = everything; () = nothing."""
    rules = rules or load_rules()
    if not rules.enabled:
        return None
    who = normalize_user(user)
    if who and who in rules.admins:
        return None
    folders: list[str] = []
    for rule in rules.rules:
        if who and who in rule.users:
            folders += [f for f in rule.folders if f not in folders]
    if folders:
        return tuple(folders)
    return None if rules.unlisted_all else ()


def can_access(user: Optional[str], rel_path: str) -> bool:
    folders = folders_for(user)
    return folders is None or path_in(rel_path, folders)


def allowed_doc_ids(user: Optional[str]) -> Optional[frozenset[int]]:
    """Indexed documents the user may access. None = no restriction."""
    rules = load_rules()
    folders = folders_for(user, rules)
    if folders is None:
        return None
    cache_key = (normalize_user(user), rules.key, store.index_version())
    cached = _allowed_cache.get(cache_key)
    if cached is not None:
        return cached
    ids = frozenset(
        int(row["id"]) for row in store.query("SELECT id, rel_path FROM documents") if path_in(row["rel_path"], folders)
    )
    _allowed_cache[cache_key] = ids
    return ids


def user_of(run_context: Any) -> Optional[str]:
    """The request's user (the email the client sends as user_id)."""
    return getattr(run_context, "user_id", None) if run_context is not None else None


# ------------------------------------------------------------------ reports (CLI)

# Families the phase-1 list is about (JAO is a common misspelling of JOA in the corpus).
_RESTRICTED_FAMILIES = ("PSC", "RSC", "JOA", "JAO", "PML", "PEL")


def audit() -> dict[str, Any]:
    """Read-only check of the rules against the index (main.py access audit)."""
    rules = load_rules()
    docs = store.query("SELECT id, rel_path, family FROM documents ORDER BY rel_path")
    by_rule = []
    for rule in rules.rules:
        covered = [d["rel_path"] for d in docs if path_in(d["rel_path"], rule.folders)]
        by_rule.append({"name": rule.name, "folders": list(rule.folders), "users": sorted(rule.users),
                        "documents": len(covered), "examples": covered[:5]})
    all_folders = tuple(f for rule in rules.rules for f in rule.folders)
    outside = []
    for d in docs:
        if path_in(d["rel_path"], all_folders):
            continue
        segments = [s.upper() for s in d["rel_path"].replace("\\", "/").split("/")[:-1]]
        if (d["family"] or "").upper() in _RESTRICTED_FAMILIES or any(s in _RESTRICTED_FAMILIES for s in segments):
            outside.append(d["rel_path"])
    top: dict[str, int] = {}
    for d in docs:
        parts = d["rel_path"].replace("\\", "/").split("/")[:-1]
        # sites/<site>/<library>/... : the useful prefix is deeper than the first segment.
        depth = 3 if parts and parts[0].lower() == "sites" else 1
        head = "/".join(parts[:depth]) or "(corpus root)"
        top[head] = top.get(head, 0) + 1
    return {
        "rules_file": str(ACCESS_RULES_FILE),
        "enabled": rules.enabled,
        "unlisted_users": "all" if rules.unlisted_all else "none",
        "admins": sorted(rules.admins),
        "documents": len(docs),
        "rules": by_rule,
        "family_like_outside_rules": outside,
        "top_folders": dict(sorted(top.items())),
    }


def check(user: str) -> dict[str, Any]:
    rules = load_rules()
    folders = folders_for(user, rules)
    total = int(store.query("SELECT COUNT(*) n FROM documents")[0]["n"])
    if folders is None:
        reason = "access control is off" if not rules.enabled else (
            "admin" if normalize_user(user) in rules.admins else "on no list; unlisted users see everything"
        )
        return {"user": normalize_user(user), "access": "everything", "reason": reason, "documents": total}
    ids = allowed_doc_ids(user) or frozenset()
    return {"user": normalize_user(user), "access": "restricted", "folders": list(folders),
            "documents": len(ids), "of_total": total}
