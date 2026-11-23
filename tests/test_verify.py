import re
from types import SimpleNamespace

from legal_rag.agents.verify import verify_answer
from legal_rag.index import search as engine


def run_with(ids):
    result = "\n".join(f"[C{i}] passage" for i in ids)
    return SimpleNamespace(tools=[SimpleNamespace(result=result)])


def test_references_built_and_invented_tags_flagged(indexed_corpus):
    hit = engine.get_clause("10.7", "KGD6 PSC")["chunks"][0]
    answer = f'The plan is due within "two hundred (200) days from the date of such declaration" [C{hit["id"]}][C99999][B3].'
    text, report = verify_answer(answer, run_with([hit["id"]]))
    body, refs = text.split("## References")
    assert hit["link"] + "#page=" in refs and "&search=two%20hundred%20%28200%29%20days" in refs
    # no internal tag reaches the reader, in the answer or the References
    assert not re.search(r"\[C\d+|\[B\d+|C99999", text)
    # the tag became a named markdown link to the page and the quoted words
    link = re.search(r'declaration" \[([^\]]+)\]\(([^)]+)\)\.', body)
    assert link and link.group(1) == f"{hit['document']}, Article 10.7"
    assert link.group(2).startswith(hit["link"] + f"#page=") and "search=two%20hundred" in link.group(2)
    assert report["unknown"] == [99999]
    assert report["stray_tags"] == ["[B3]"] and "[B3]" not in text.split("## References")[0]
    assert report["unverified_quotes"] == []


def test_made_up_quote_is_flagged(indexed_corpus):
    hit = engine.get_clause("10.7", "KGD6 PSC")["chunks"][0]
    answer = f'It says "the Contractor must submit the plan within ninety days of discovery" [C{hit["id"]}].'
    text, report = verify_answer(answer, run_with([hit["id"]]))
    assert report["unverified_quotes"] and "Verification" in text


def test_social_reply_untouched():
    text, _ = verify_answer("Hello! Ask me about your contracts.", SimpleNamespace(tools=[]))
    assert text == "Hello! Ask me about your contracts."


def test_researched_answer_without_citations_is_flagged(indexed_corpus):
    text, _ = verify_answer("The royalty is 10%.", run_with([1]))
    assert "cites no passage" in text


def test_ellipsis_and_bracket_quotes_are_checked_piecewise(indexed_corpus):
    hit = engine.get_clause("21.5", "KGD6 PSC")["chunks"][0]
    answer = (
        'It says "The Contractor shall have the right to retain a Development Area... **subject to Article 10.7**" '
        f'and "the Contractor shall [then] relinquish the Discovery Area" [C{hit["id"]}].'
    )
    _, report = verify_answer(answer, run_with([hit["id"]]))
    assert report["unverified_quotes"] == []


def test_each_page_of_a_multi_page_passage_gets_its_own_reference(indexed_corpus):
    from legal_rag.index import store

    row = store.query("SELECT id, page_start, page_end FROM chunks WHERE page_end > page_start ORDER BY id LIMIT 1")[0]
    hit = engine.get_chunks([row["id"]])[0]
    text, _ = verify_answer(f"See this passage [C{hit['id']}].", run_with([hit["id"]]))
    refs = [line for line in text.split("## References")[1].splitlines() if line.startswith("- [")]
    pages = [int(re.search(r"#page=(\d+)", line).group(1)) for line in refs]
    assert pages == list(range(row["page_start"], row["page_end"] + 1))
    assert "(continued)" in refs[-1]


def test_same_document_cited_twice_gives_two_references_on_their_pages(indexed_corpus):
    a = engine.get_clause("10.7", "KGD6 PSC")["chunks"][0]
    b = engine.get_clause("21.5", "KGD6 PSC")["chunks"][0]
    text, _ = verify_answer(f"Due dates [C{a['id']}]. Retention [C{b['id']}].", run_with([a["id"], b["id"]]))
    refs = [line for line in text.split("## References")[1].splitlines() if line.startswith("- [")]
    assert len(refs) == 2
    assert f"#page={a['page_start']}&search=" in refs[0] and "clause 10.7" in refs[0]
    assert f"#page={b['page_start']}&search=" in refs[1] and "clause 21.5" in refs[1]
    body = text.split("## References")[0]
    assert f"Due dates [{a['document']}, Article 10.7](" in body
    assert f"Retention [{b['document']}, Article 21.5](" in body


def test_quote_lands_on_the_page_that_contains_it(indexed_corpus):
    from legal_rag.agents.verify import reference_targets
    from legal_rag.index import store

    row = store.query("SELECT id FROM chunks WHERE page_end > page_start ORDER BY id LIMIT 1")[0]
    hit = engine.get_chunks([row["id"]])[0]
    last = store.query("SELECT text FROM pages WHERE doc_id=? AND page_no=?", (hit["doc_id"], hit["page_end"]))[0]["text"]
    line = next(l.strip() for l in last.splitlines() if len(l.strip()) > 30 and l.strip() in hit["text"])
    targets = reference_targets(hit, [line])
    assert [t["page"] for t in targets] == [hit["page_end"]]


def test_adjacent_tags_become_one_list_of_links_and_unknown_tags_vanish(indexed_corpus):
    a = engine.get_clause("10.7", "KGD6 PSC")["chunks"][0]
    b = engine.get_clause("21.5", "KGD6 PSC")["chunks"][0]
    text, _ = verify_answer(f"Both apply [C{a['id']}][C{b['id']}]. Also this [C99999].", run_with([a["id"], b["id"]]))
    body = text.split("## References")[0]
    assert "Article 10.7](" in body and "; [" in body and "Article 21.5](" in body
    assert "Also this." in body and "[C" not in text


def test_markdown_link_urls_have_no_raw_brackets_or_spaces():
    from legal_rag.agents.verify import _md_url

    url = _md_url("https://x/Document%20Center/WPB (RE).pdf#page=2&search=a%20b")
    assert url == "https://x/Document%20Center/WPB%20%28RE%29.pdf#page=2&search=a%20b"
