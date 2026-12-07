"""Folder access rules: listed users see only their folders, everyone else sees everything."""

import json
import os
from types import SimpleNamespace

import pytest

from legal_rag import access
from legal_rag.agents.source_tools import SourceFileTools
from legal_rag.agents.tools import LegalResearchTools
from legal_rag.index import search as engine

PHASE1 = {
    "enabled": True,
    "unlisted_users": "all",
    "admins": ["Boss@ril.com"],
    "rules": [{"name": "PSC only", "folders": ["PSC"], "users": ["A@ril.com", " b@ril.com "]}],
}


def _write(path, data, bump=[0]):
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    bump[0] += 1  # force a new mtime even when two writes land in the same tick
    os.utime(path, ns=(10**18 + bump[0], 10**18 + bump[0]))


@pytest.fixture
def rules_file(tmp_path, monkeypatch):
    path = tmp_path / "access_rules.json"
    monkeypatch.setattr(access, "ACCESS_RULES_FILE", path)
    _write(path, PHASE1)
    yield path
    access._state.update(path=None, mtime=None, rules=access.Rules())
    access._allowed_cache.clear()


def rc(user):
    return SimpleNamespace(user_id=user, session_state={}, run_id="t")


def _folders(hits):
    paths = {r["id"]: r["rel_path"] for r in engine.store.query("SELECT id, rel_path FROM documents")}
    return {paths[h["doc_id"]].split("/")[0] for h in hits}


def test_no_rules_file_means_everything(tmp_path, monkeypatch, indexed_corpus):
    monkeypatch.setattr(access, "ACCESS_RULES_FILE", tmp_path / "missing.json")
    assert access.allowed_doc_ids("a@ril.com") is None
    assert access.can_access("a@ril.com", "DGH/x.pdf")


def test_listed_user_sees_only_psc(rules_file, indexed_corpus):
    allowed = access.allowed_doc_ids("a@ril.com")
    assert allowed
    paths = {r["rel_path"] for r in engine.store.query("SELECT id, rel_path FROM documents") if r["id"] in allowed}
    assert paths and all(p.startswith("PSC/") for p in paths)

    hits = engine.search("approval assignment deed of adherence", allowed=allowed)["hits"]
    assert hits and _folders(hits) == {"PSC"}
    everyone = engine.search("approval assignment deed of adherence")["hits"]
    assert _folders(everyone) - {"PSC"}  # the same query reaches other folders without rules
    assert not engine.get_clause("10.7", "NEC-OSN-97/2 JOA", allowed=allowed)["chunks"]
    assert engine.get_clause("10.7", "KGD6 PSC", allowed=allowed)["chunks"]
    note = engine.search("Article 10.7", document="NEC-OSN-97/2 JOA", allowed=allowed)["note"]
    assert "No indexed document" in note and "JOA" not in note.split("include:")[-1]


def test_unlisted_and_anonymous_users_see_everything(rules_file, indexed_corpus):
    assert access.allowed_doc_ids("e@ril.com") is None
    assert access.allowed_doc_ids(None) is None
    assert access.allowed_doc_ids("") is None
    assert engine.get_clause("10.7", "NEC-OSN-97/2 JOA", allowed=access.allowed_doc_ids("e@ril.com"))["chunks"]


def test_email_case_and_spaces_are_ignored(rules_file, indexed_corpus):
    assert access.folders_for("  A@RIL.COM ") == ("psc",)
    assert access.folders_for("B@ril.com") == ("psc",)


def test_admin_sees_everything(rules_file, indexed_corpus):
    assert access.folders_for("boss@ril.com") is None


def test_folder_match_is_on_boundaries(rules_file):
    assert access.can_access("a@ril.com", "PSC/Domestic/x.pdf")
    assert access.can_access("a@ril.com", "psc/x.pdf")
    assert not access.can_access("a@ril.com", "PSCX/x.pdf")
    assert not access.can_access("a@ril.com", "sites/Regulatory/KGD6/PSC/x.pdf")


def test_user_on_two_rules_gets_both(rules_file, indexed_corpus):
    data = dict(PHASE1, rules=PHASE1["rules"] + [{"name": "JOA", "folders": ["JOA"], "users": ["a@ril.com"]}])
    _write(rules_file, data)
    assert access.folders_for("a@ril.com") == ("psc", "joa")
    assert engine.get_clause("10.7", "NEC-OSN-97/2 JOA", allowed=access.allowed_doc_ids("a@ril.com"))["chunks"]


def test_unlisted_none_blocks_and_never_means_all(rules_file, indexed_corpus):
    _write(rules_file, dict(PHASE1, unlisted_users="none"))
    allowed = access.allowed_doc_ids("e@ril.com")
    assert allowed == frozenset()
    # An empty allowed set must return nothing, not fall back to "all documents".
    assert engine.search("Contractor", allowed=allowed)["hits"] == []
    assert engine.get_clause("10.7", allowed=allowed)["chunks"] == []
    assert engine.find_definition("Contractor", allowed=allowed)["chunks"] == []
    assert engine.read_pages("KGD6 PSC", 1, allowed=allowed)["chunks"] == []


def test_disabled_rules_mean_everything(rules_file, indexed_corpus):
    _write(rules_file, dict(PHASE1, enabled=False))
    assert access.allowed_doc_ids("a@ril.com") is None


def test_invalid_file_keeps_previous_rules(rules_file, indexed_corpus):
    assert access.folders_for("a@ril.com") == ("psc",)
    _write(rules_file, "{not json")
    assert access.folders_for("a@ril.com") == ("psc",)
    assert access.folders_for("e@ril.com") is None


def test_invalid_file_without_previous_rules_locks(tmp_path, monkeypatch):
    path = tmp_path / "bad.json"
    monkeypatch.setattr(access, "ACCESS_RULES_FILE", path)
    _write(path, {"unlisted_users": "maybe"})
    try:
        assert access.folders_for("e@ril.com") == ()
        assert not access.can_access(None, "PSC/x.pdf")
    finally:
        access._state.update(path=None, mtime=None, rules=access.Rules())
        access._allowed_cache.clear()


def test_research_tools_filter_by_run_context_user(rules_file, indexed_corpus):
    tools = LegalResearchTools()
    listing = tools.list_documents(rc("a@ril.com"))
    assert "PSC" in listing and "JOA" not in listing and "DGH" not in listing
    assert "JOA" in tools.list_documents(rc("e@ril.com"))

    out = tools.get_clause(rc("a@ril.com"), "10.7", "NEC-OSN-97/2 JOA")
    assert "[C" not in out
    assert "[C" in tools.get_clause(rc("e@ril.com"), "10.7", "NEC-OSN-97/2 JOA")
    assert "[C" not in tools.read_pages(rc("a@ril.com"), "DGH approval assignment 2018", 1)


def test_source_tools_filter_by_run_context_user(rules_file, indexed_corpus):
    tools = SourceFileTools()
    grep = tools.grep_source(rc("a@ril.com"), "deed of adherence")
    assert "JOA/" not in grep and "DGH/" not in grep
    assert "JOA/" in tools.grep_source(rc("e@ril.com"), "deed of adherence") or "DGH/" in tools.grep_source(
        rc("e@ril.com"), "deed of adherence"
    )
    assert "[C" not in tools.read_source_pages(rc("a@ril.com"), "DGH approval assignment 2018", 1)
    assert access.check("a@ril.com")["access"] == "restricted"
    assert access.check("e@ril.com")["access"] == "everything"


def test_audit_counts_rule_documents(rules_file, indexed_corpus):
    report = access.audit()
    assert report["rules"][0]["documents"] == 2
    assert "JOA/New JOA/NEC-OSN-97-2 JOA.pdf" in report["family_like_outside_rules"]
    assert "PSC" in report["top_folders"]
