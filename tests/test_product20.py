"""Product line B: watch / importers / starmap / multi-person / citations."""

import json
import os
import re
import tempfile
import zipfile
import zlib
from pathlib import Path

import pytest

from pgnr import PersonalBrain
from pgnr.cli import main
from pgnr.corpus import Document
from pgnr.importers import (detect_conversation_format, import_chatgpt_export,
                            import_claude_export, import_docx,
                            import_obsidian_vault, import_path, import_paths,
                            import_pdf, write_imported_markdown)
from pgnr.multi_person import MultiPersonBrain, validate_person_id
from pgnr.starmap import (build_starmap_data, export_starmap, neighbors_of,
                          render_starmap_html)
from pgnr.watch import (IncrementalCorpus, SourceWatcher,
                        auto_citation_feedback, diff_snapshots,
                        extract_cited_doc_ids, find_trace_id,
                        snapshot_sources)

TOPICS = ["pricing", "embedding", "risk", "launch", "retention", "hiring"]


def _corpus(root: Path, topics=TOPICS) -> Path:
    notes = root / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    for i, topic in enumerate(topics):
        other = topics[(i + 1) % len(topics)]
        body = "\n\n".join(
            f"{topic} planning paragraph {j} discusses {topic} tradeoffs, "
            f"{topic} evidence and {topic} decisions for the whole team."
            for j in range(8))
        (notes / f"{topic}-notes.md").write_text(
            f"# {topic.title()} Notes\n\n## {topic.title()} Overview\n\n"
            f"Related: {other}-notes.\n\n{body}\n", encoding="utf-8")
    return notes


def _docx(path: Path, *, title="Quarterly Pricing Review") -> Path:
    document = """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body>
<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
<w:r><w:t>Pricing Heading</w:t></w:r></w:p>
<w:p><w:r><w:t>Margin analysis paragraph with enough text to import.</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Plan</w:t></w:r></w:p></w:tc>
<w:tc><w:p><w:r><w:t>Price</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
</w:body></w:document>"""
    core = """<?xml version="1.0" encoding="UTF-8"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>%s</dc:title>
</cp:coreProperties>""" % title
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", document)
        zf.writestr("docProps/core.xml", core)
    return path


def _pdf(path: Path) -> Path:
    content = (b"BT /F1 24 Tf (Hello Pricing World) Tj T* "
               b"[(Second ) 10 (line here)] TJ T* "
               b"<48657820737472696e672074657874> Tj ET")
    stream = zlib.compress(content)
    data = (b"%PDF-1.4\n1 0 obj<</Title (My PDF Report)>>endobj\n"
            b"2 0 obj<</Length " + str(len(stream)).encode()
            + b"/Filter/FlateDecode>>stream\n" + stream
            + b"\nendstream endobj\n%%EOF\n")
    path.write_bytes(data)
    return path


# ------------------------------------------------------------------ importers
def test_docx_headings_table_and_core_title():
    with tempfile.TemporaryDirectory() as tmp:
        docs = import_docx(_docx(Path(tmp) / "review.docx"))
        assert len(docs) == 1
        doc = docs[0]
        assert doc.title == "Quarterly Pricing Review"
        assert doc.label == "docx" and doc.doc_id.startswith("docx/")
        assert "# Pricing Heading" in doc.text
        assert "Margin analysis paragraph" in doc.text
        assert "Plan | Price" in doc.text
        assert doc.trust > 0 and doc.source == "owner_file"


def test_docx_entity_declaration_refused():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "evil.docx"
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("word/document.xml",
                        '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY e "boom">]>'
                        "<w:document/>")
        with pytest.raises(ValueError, match="entity"):
            import_docx(path)


def test_pdf_stdlib_flate_tj_tj_hex_and_title():
    with tempfile.TemporaryDirectory() as tmp:
        docs = import_pdf(_pdf(Path(tmp) / "report.pdf"))
        assert len(docs) == 1
        assert docs[0].title == "My PDF Report"
        assert "Hello Pricing World" in docs[0].text
        assert "Second line here" in docs[0].text
        assert "Hex string text" in docs[0].text
        garbage = Path(tmp) / "garbage.pdf"
        garbage.write_bytes(b"not a pdf at all, just text padding......")
        with pytest.raises(ValueError, match="not a PDF"):
            import_pdf(garbage)
        empty = Path(tmp) / "empty.pdf"
        empty.write_bytes(b"%PDF-1.4\n%%EOF\n")
        with pytest.raises(ValueError, match="no extractable text"):
            import_pdf(empty)


def _chatgpt_payload():
    return [{"id": "conv-1", "title": "Pricing chat", "mapping": {
        "n1": {"message": {"author": {"role": "system"}, "create_time": 1,
                           "content": {"parts": ["secret system prompt"]}}},
        "n2": {"message": {"author": {"role": "assistant"},
                           "create_time": 3,
                           "content": {"parts": ["Use value pricing."]}}},
        "n3": {"message": {"author": {"role": "user"}, "create_time": 2,
                           "content": {"parts": ["How to price?"]}}}}}]


def _claude_payload():
    return [{"uuid": "c-1", "name": "Risk chat", "chat_messages": [
        {"sender": "human", "text": "What is our risk appetite?"},
        {"sender": "assistant", "content": [
            {"type": "text", "text": "Conservative, evidence first."}]}]}]


def test_chatgpt_and_claude_exports_json_and_zip():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gpt = root / "conversations.json"
        gpt.write_text(json.dumps(_chatgpt_payload()), encoding="utf-8")
        assert detect_conversation_format(_chatgpt_payload()) == "chatgpt"
        docs = import_chatgpt_export(gpt)
        assert len(docs) == 1 and docs[0].label == "chatgpt"
        assert "secret system prompt" not in docs[0].text
        # Turns ordered by create_time, roles labelled.
        assert docs[0].text.index("user: How to price?") < \
            docs[0].text.index("assistant: Use value pricing.")

        claude = root / "claude.json"
        claude.write_text(json.dumps(_claude_payload()), encoding="utf-8")
        assert detect_conversation_format(_claude_payload()) == "claude"
        docs = import_claude_export(claude)
        assert len(docs) == 1 and docs[0].title == "Risk chat"
        assert "assistant: Conservative" in docs[0].text

        zipped = root / "export.zip"
        with zipfile.ZipFile(zipped, "w") as zf:
            zf.writestr("conversations.json", json.dumps(_claude_payload()))
        assert import_path(zipped)[0].label == "claude"

        unknown = root / "unknown.json"
        unknown.write_text('{"hello": "world"}', encoding="utf-8")
        with pytest.raises(ValueError, match="unrecognised"):
            import_path(unknown)


def test_obsidian_vault_frontmatter_tags_wikilinks_and_skips():
    with tempfile.TemporaryDirectory() as tmp:
        vault = Path(tmp) / "vault"
        (vault / ".obsidian").mkdir(parents=True)
        (vault / ".obsidian" / "config.md").write_text(
            "# Config\n\nshould never be imported into the brain.\n")
        (vault / "projects").mkdir()
        (vault / "projects" / "alpha.md").write_text(
            "---\ntitle: Alpha Project\ntags: [pricing, launch]\n---\n"
            "# Alpha\n\nAlpha links to [[beta-note]] for pricing detail "
            "and enough body text to count as a document.\n")
        (vault / "beta-note.md").write_text(
            "# Beta Note\n\nBeta body with enough text about retention "
            "and launch sequencing for the team.\n")
        (vault / "api-key-notes.md").write_text(
            "# Keys\n\nsensitive named file must be skipped entirely.\n")
        docs = import_obsidian_vault(vault)
        titles = {d.title for d in docs}
        assert titles == {"Alpha Project", "Beta Note"}
        alpha = next(d for d in docs if d.title == "Alpha Project")
        assert alpha.label == "projects"
        assert "[[beta-note]]" in alpha.text
        assert "#pricing" in alpha.text
        # Auto-detected as a vault by import_path too.
        assert len(import_path(vault)) == 2


def test_import_dir_mixed_mirror_and_brain_ingest():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inbox = root / "inbox"
        inbox.mkdir()
        _docx(inbox / "review.docx")
        _pdf(inbox / "report.pdf")
        (inbox / "chat.json").write_text(
            json.dumps(_claude_payload()), encoding="utf-8")
        (inbox / "plain.md").write_text(
            "# Plain Note\n\nPlain imported note about hiring plans and "
            "budget tradeoffs for the next quarter.\n")
        (inbox / "skip.xyz").write_text("unsupported, skipped in a batch")
        docs = import_paths([inbox], source="external")
        assert len(docs) == 4
        assert all(d.source == "external" for d in docs)
        assert len({d.doc_id for d in docs}) == 4
        mirror = root / "mirror"
        written = write_imported_markdown(docs, mirror)
        assert len(written) == 4 and all(p.exists() for p in written)
        brain = PersonalBrain([mirror], root / "state")
        assert len(brain.documents) == 4
        hits = brain.rank("pricing margin analysis", top_k=2)
        assert hits and "pricing" in hits[0]["title"].lower() + \
            hits[0]["doc_id"]
        with pytest.raises(ValueError, match="unsupported"):
            import_path(inbox / "skip.xyz")
        with pytest.raises(ValueError, match="sensitive"):
            import_path(inbox / "api-key-notes.md")


# ----------------------------------------------------------------------- watch
def test_snapshot_diff_and_hash_catches_restored_mtime():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        before = snapshot_sources([notes])
        assert len(before) == len(TOPICS)
        target = notes / "pricing-notes.md"
        original = target.read_text(encoding="utf-8")
        stat = target.stat()
        target.write_text(original.replace("pricing", "pricimg", 1),
                          encoding="utf-8")  # same size
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        stat_diff = diff_snapshots(before, snapshot_sources([notes]))
        assert stat_diff["modified"] == []  # stat-only cannot see it
        hashed_before = snapshot_sources([notes], hash_content=True)
        target.write_text(original, encoding="utf-8")
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        hash_diff = diff_snapshots(
            hashed_before, snapshot_sources([notes], hash_content=True))
        assert hash_diff["modified"] == [str(target)]


def test_watcher_debounce_fires_once_per_settled_burst():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        now = [100.0]
        fired = []
        watcher = SourceWatcher([notes], on_change=fired.append,
                                debounce=5.0, clock=lambda: now[0])
        assert watcher.poll_once() is None  # baseline, nothing new
        (notes / "new-note.md").write_text(
            "# New Note\n\nA brand new note about roadmap planning.\n")
        assert watcher.poll_once() is None  # burst not settled yet
        now[0] += 4
        assert watcher.poll_once() is None
        now[0] += 2
        changes = watcher.poll_once()
        assert changes is not None
        assert changes["added"] == [str(notes / "new-note.md")]
        assert len(fired) == 1
        now[0] += 60
        assert watcher.poll_once() is None  # no re-fire without changes
        (notes / "new-note.md").unlink()
        watcher.poll_once()
        now[0] += 6
        changes = watcher.poll_once()
        assert changes["deleted"] == [str(notes / "new-note.md")]


def test_incremental_corpus_reparses_only_changed_files():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        corpus = IncrementalCorpus([notes])
        assert len(corpus.documents) == len(TOPICS)
        assert corpus.stats["parses"] == len(TOPICS)
        result = corpus.refresh()  # nothing changed
        assert result["parses"] == len(TOPICS)
        target = notes / "risk-notes.md"
        target.write_text(target.read_text(encoding="utf-8")
                          + "\n\nzqxwatchmarker updated risk paragraph.\n")
        result = corpus.refresh()
        assert result["modified"] == [str(target)]
        assert result["parses"] == len(TOPICS) + 1  # only the changed file
        assert any("zqxwatchmarker" in d.text for d in corpus.documents)
        (notes / "hiring-notes.md").unlink()
        result = corpus.refresh()
        assert result["deleted"] and len(corpus.documents) == len(TOPICS) - 1


# ------------------------------------------------------- auto citation feedback
def test_extract_cited_doc_ids_boundaries_and_order():
    known = ["notes/a.md", "notes/b.md"]
    answer = "See [notes/b.md] and notes/a.md. Not notes/a.md.bak."
    assert extract_cited_doc_ids(answer, known) == ["notes/b.md",
                                                    "notes/a.md"]
    assert extract_cited_doc_ids("nothing cited", known) == []
    assert find_trace_id("x [trace:0123abcd] y") == "0123abcd"
    assert find_trace_id("no trace here") is None


def test_auto_citation_feedback_via_trace_and_replay():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        brain = PersonalBrain([notes], Path(tmp) / "state")
        pack = brain.context_pack("prepare the pricing decision", top_k=4)
        trace_id = re.search(r"trace_id: ([0-9a-f]{8})", pack).group(1)
        shown = brain.state["traces"][trace_id]["doc_ids"]
        answer = (f"Pricing follows {shown[0]} [trace:{trace_id}], "
                  "plus an invented bogus/doc.md citation.")
        result = auto_citation_feedback(brain, answer)
        assert result["learned"] is True
        assert result["cited_doc_ids"] == [shown[0]]
        assert result["trace_id"] == trace_id
        assert brain.state["doc_affinity"][shown[0]] > 0
        assert brain.state["traces"][trace_id]["cited_doc_ids"] == [shown[0]]
        # Replay is a reported no-op, not double learning.
        replay = auto_citation_feedback(brain, answer)
        assert replay["learned"] is False and "already reported" in \
            replay["reason"]
        # No citations: no learn call, interactions untouched.
        before = brain.state["interactions"]
        empty = auto_citation_feedback(brain, "an answer citing nothing")
        assert empty["learned"] is False
        assert brain.state["interactions"] == before
        # Without a trace, plain used-feedback still records.
        plain = auto_citation_feedback(
            brain, f"Based on {shown[1]} for launch.", query="launch")
        assert plain["learned"] is True
        assert brain.state["doc_affinity"][shown[1]] > 0


# --------------------------------------------------------------------- starmap
def test_starmap_data_neighbors_and_static_html():
    with tempfile.TemporaryDirectory() as tmp:
        notes = _corpus(Path(tmp))
        brain = PersonalBrain([notes], Path(tmp) / "state")
        data = build_starmap_data(brain)
        assert data["meta"]["nodes_shown"] == len(TOPICS)
        assert data["edges"], "cross-referenced corpus must have edges"
        assert {e["relation"] for e in data["edges"]} <= \
            {"cross_reference", "shared_entity", "same_category"}
        hub = max(data["nodes"], key=lambda n: n["degree"])
        assert hub["degree"] > 0
        neighbours = neighbors_of(data, hub["doc_id"])
        assert len(neighbours) == hub["degree"]
        assert all(n["relation"] for n in neighbours)
        with pytest.raises(ValueError):
            neighbors_of(data, "nope/missing.md")
        page = render_starmap_html(data)
        assert "neighbours" in page and "data-node" in page
        assert "addEventListener('click'" in page
        assert "http://" not in page and "https://" not in page
        assert "<script src" not in page  # pure static, no assets
        out = export_starmap(brain, Path(tmp) / "map.html")
        assert out.exists() and "Star Map" in out.read_text("utf-8")


def test_starmap_document_fallback_mentions_and_escaping():
    docs = [
        Document("a/alpha.md", "a", "</script><b>Alpha</b>", (),
                 "Alpha body mentions beta-notes and pricing detail."),
        Document("a/beta-notes.md", "a", "Beta", (),
                 "Beta body about retention and launch detail."),
    ]
    data = build_starmap_data(docs)
    assert data["edges"] == [{"a": 0, "b": 1,
                              "relation": "cross_reference",
                              "weight": 1, "via": []}]
    page = render_starmap_html(data, title="</script>evil")
    assert "</script><b>" not in page
    assert "<\\/script>" in page  # payload cannot break out of the script


# ---------------------------------------------------------------- multi-person
def test_multi_person_isolation_and_consent_gate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        alice_notes = _corpus(root / "alice-src")
        bob_notes = _corpus(root / "bob-src",
                             topics=["gardening", "cooking", "travel",
                                     "music", "fitness", "reading"])
        manager = MultiPersonBrain(root / "people")
        with pytest.raises(PermissionError, match="consent"):
            manager.register("alice", [alice_notes])  # no consent given
        assert manager.check_consent("alice")["ok"] is False
        with pytest.raises(PermissionError):
            manager.brain("alice")
        manager.register("alice", [alice_notes], consent=True,
                         note="alice agreed")
        manager.register("bob", [bob_notes], consent=True)
        assert {p["person_id"] for p in manager.list_people()} == \
            {"alice", "bob"}
        assert manager.check_consent("alice")["ok"] is True

        alice = manager.brain("alice")
        alice.remember("alice prefers short pricing briefs",
                       kind="preference")
        bob = manager.brain("bob")
        bob_facts = [f for facts in
                     bob.profile()["explicit_memory"].values()
                     for f in facts]
        assert not any("alice" in f["text"] for f in bob_facts)
        assert {d.doc_id for d in alice.documents}.isdisjoint(
            {d.doc_id for d in bob.documents})
        # State really is per-namespace on disk.
        assert (root / "people" / "alice" / "state"
                / "brain_state.json").exists()
        assert (root / "people" / "bob" / "state"
                / "brain_state.json").exists()

        # Sources outside consent, and inside another namespace, refuse.
        with pytest.raises(PermissionError, match="consent"):
            manager.brain("alice", sources=[bob_notes])
        with pytest.raises(PermissionError, match="cross-person"):
            manager.register(
                "carol", [root / "people" / "alice" / "state"],
                consent=True)
        for bad in ("../evil", "a/b", "", "people", "x" * 65):
            with pytest.raises(ValueError):
                validate_person_id(bad)

        # Revoke is the stop switch; re-registering restores access.
        manager.revoke("alice")
        assert manager.check_consent("alice")["ok"] is False
        with pytest.raises(PermissionError, match="revoked"):
            manager.brain("alice")
        manager.register("alice", [alice_notes], consent=True)
        assert manager.brain("alice").profile()["explicit_memory"]

        with pytest.raises(PermissionError, match="confirm"):
            manager.delete_person("bob")
        assert manager.delete_person("bob", confirm=True)["deleted"]
        assert [p["person_id"] for p in manager.list_people()] == ["alice"]
        assert not (root / "people" / "bob").exists()


# ------------------------------------------------------------------------- CLI
def test_cli_import_people_watch_starmap_cite(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        notes = _corpus(root)
        state = root / "state"
        brain = PersonalBrain([notes], state)
        doc_id = brain.documents[0].doc_id

        dest = root / "mirror"
        assert main(["import", str(_pdf(root / "r.pdf")),
                     "--dest", str(dest)]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["imported"] == 1 and Path(out["files"][0]).exists()

        people_root = root / "people"
        assert main(["people", "register", "--root", str(people_root),
                     "--person", "alice", "--source", str(notes)]) == 2
        capsys.readouterr()
        assert main(["people", "register", "--root", str(people_root),
                     "--person", "alice", "--source", str(notes),
                     "--yes"]) == 0
        capsys.readouterr()
        assert main(["people", "check", "--root", str(people_root),
                     "--person", "alice"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"] is True
        assert main(["people", "list", "--root", str(people_root)]) == 0
        assert json.loads(capsys.readouterr().out)[0]["person_id"] == "alice"

        assert main(["watch", "--source", str(notes), "--state", str(state),
                     "--interval", "0.01", "--max-polls", "1"]) == 0
        assert json.loads(capsys.readouterr().out)["absorbed_bursts"] == 0

        starmap = root / "map.html"
        assert main(["brain", "starmap", "--source", str(notes),
                     "--state", str(state), "--out", str(starmap)]) == 0
        capsys.readouterr()
        assert "Star Map" in starmap.read_text("utf-8")

        assert main(["brain", "cite", "--source", str(notes),
                     "--state", str(state),
                     "--answer", f"Answer based on {doc_id}.",
                     "--query", "pricing"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["learned"] is True
        assert result["cited_doc_ids"] == [doc_id]
