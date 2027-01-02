"""Review-4 regressions: module split, RW locking, ingest bounds, rank.

Covers the Neon review items merged in this round (the pickle cache
format itself intentionally stays, per owner decision): _read_source_file
crash/whitelist/line-cap/early-stop, sparse-matvec affinity cache,
argpartition pool, as_of masking, explicit invariant checks, model
validation, logged/narrowed exception handling, and the concurrency
fixes (thread RW lock, per-thread lock depth, Windows lock raising
instead of silently running unlocked, __init__ locked read-modify-write,
inode+mtime+size external-change detection).
"""

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pgnr import PersonalBrain
from pgnr.personal import (_cache_read, _cache_write, _read_source_file,
                           load_personal_sources)
from pgnr.personal_storage import (ReadWriteLock, _validate_model,
                                   _windows_lock, _windows_unlock)


def _corpus(root: Path) -> Path:
    notes = root / "notes"
    notes.mkdir(parents=True)
    for topic in ("pricing", "retention", "roadmap", "hiring", "budget"):
        (notes / f"{topic}.md").write_text(
            f"# {topic.title()} Notes\n\n"
            + f"{topic} planning evidence decisions tradeoffs review. " * 8
            + "\nRelated: Pricing Strategy and Retention Playbook.\n",
            encoding="utf-8")
    return root


def _brain(tmp: str, **kwargs) -> PersonalBrain:
    return PersonalBrain([_corpus(Path(tmp) / "src")],
                         Path(tmp) / "state", **kwargs)


# --------------------------------------------------------------------- split

def test_facade_public_api_unchanged():
    import pgnr.personal as personal
    for name in ("PersonalBrain", "load_personal_sources", "FACT_KINDS",
                 "DEFAULT_MODEL", "_atomic_write_bytes", "_dedupe",
                 "_dedupe_source_paths", "_file_lock", "_normalise_sources",
                 "_read_source_file", "_cache_read", "_cache_write",
                 "_confidence", "_estimate_tokens", "_now",
                 "_source_fingerprint"):
        assert hasattr(personal, name), name
    for method in ("rank", "learn", "remember", "forget", "context_pack",
                   "profile", "recommend_skills", "save", "train",
                   "merge_entities", "health_check", "demo", "decide"):
        assert callable(getattr(PersonalBrain, method)), method
    # Implementation really moved out of the facade.
    assert len(Path(personal.__file__).read_text().splitlines()) < 400
    for module in ("personal_storage", "personal_ingest", "personal_state",
                   "personal_ranking", "personal_learning",
                   "personal_profile", "personal_governance",
                   "personal_context"):
        __import__(f"pgnr.{module}")
    # No runtime invariant left as a bare assert (python -O strips them).
    pkg = Path(personal.__file__).parent
    for path in pkg.glob("personal*.py"):
        for line in path.read_text().splitlines():
            assert not line.lstrip().startswith("assert "), (path, line)


# -------------------------------------------------------------------- ingest

def test_read_source_file_whitelist_and_no_crash(tmp_path):
    secret = tmp_path / "key.pem"
    secret.write_text("PRIVATE KEY MATERIAL " * 10, encoding="utf-8")
    assert _read_source_file(secret) == ""          # was UnboundLocalError
    pdf = tmp_path / "notes.pdf"
    pdf.write_text("binary-ish content " * 10, encoding="utf-8")
    assert _read_source_file(pdf) == ""
    with pytest.raises(ValueError):                  # single-file source
        load_personal_sources([pdf])


def test_read_source_file_jsonl_line_cap_and_early_stop(tmp_path):
    path = tmp_path / "chat.jsonl"
    huge = json.dumps({"role": "user", "content": "x" * 300_000})
    good = json.dumps({"role": "assistant", "content": "kept answer here"})
    path.write_text(huge + "\n" + good + "\n", encoding="utf-8")
    text = _read_source_file(path)
    assert len(text) <= 24_000
    assert "kept answer here" in text  # remainder of huge line discarded


def test_read_source_file_json_early_stop_and_recursion(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps(
        [{"content": f"item{i} " + "word " * 200} for i in range(200)]),
        encoding="utf-8")
    text = _read_source_file(path)
    assert len(text) <= 24_000
    assert "item199" not in text       # stopped long before the tail
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
    assert len(_read_source_file(deep)) <= 64_000   # no RecursionError


# --------------------------------------------------------------------- locks

def test_rwlock_readers_overlap_writer_excludes_and_upgrade():
    lock = ReadWriteLock()
    entered = []
    release = threading.Event()

    def reader(name):
        with lock.read():
            entered.append(name)
            release.wait(5)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    deadline = time.time() + 5
    while len(entered) < 3 and time.time() < deadline:
        time.sleep(0.01)
    assert len(entered) == 3           # readers really overlap
    writer_done = threading.Event()

    def writer():
        with lock.write():
            writer_done.set()

    wt = threading.Thread(target=writer)
    wt.start()
    assert not writer_done.wait(0.3)   # writer waits for readers
    release.set()
    for t in threads:
        t.join(5)
    wt.join(5)
    assert writer_done.is_set()
    # Re-entrant write + read-inside-write + read->write upgrade.
    with lock.write():
        with lock.write():
            with lock.read():
                pass
    with lock.read():
        with lock.write():
            assert lock.held_by_current_thread()
        with lock.read():              # read count restored after upgrade
            pass
    with pytest.raises(RuntimeError):
        lock.release_write()


class _FakeMsvcrt:
    LK_NBLCK = 2
    LK_UNLCK = 0

    def __init__(self, failures):
        self.failures = failures
        self.calls = []

    def locking(self, fd, mode, nbytes):
        self.calls.append(mode)
        if mode == self.LK_NBLCK and self.failures > 0:
            self.failures -= 1
            raise OSError("locked")


def test_windows_lock_retries_unlocks_and_raises(tmp_path):
    fh = open(tmp_path / "lock", "a+b")
    try:
        fake = _FakeMsvcrt(failures=2)
        _windows_lock(fh, fake, timeout=5, poll=0.01)
        _windows_unlock(fh, fake)
        assert fake.calls == [2, 2, 2, 0]     # retried, then unlocked
        stuck = _FakeMsvcrt(failures=10 ** 9)
        with pytest.raises(TimeoutError):     # never silently unlocked
            _windows_lock(fh, stuck, timeout=0.05, poll=0.01)
    finally:
        fh.close()


def test_concurrent_threads_and_instances_no_lost_updates(tmp_path):
    brain = _brain(str(tmp_path))
    errors = []

    def work(i):
        try:
            for j in range(5):
                brain.remember(f"fact {i}-{j} about pricing", kind="fact")
                brain.learn("pricing")
                assert brain.rank("pricing planning", top_k=3)
        except Exception as exc:  # noqa: BLE001 - collected and asserted
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    assert brain.state["interactions"] == 20
    assert len(brain.state["facts"]) == 20
    # A second instance on the same state dir sees everything, and its
    # writes are picked up by the first instance on its next read.
    other = PersonalBrain(brain.sources, brain.state_dir)
    assert len(other.state["facts"]) == 20
    other.remember("external process fact", kind="goal")
    assert any(f["text"] == "external process fact"
               for f in brain.profile()["explicit_memory"].get("goal", []))


def test_lock_depth_is_per_thread(tmp_path):
    brain = _brain(str(tmp_path))
    seen = {}
    done = threading.Event()

    def other():
        seen["depth"] = brain._lock_depth
        brain.learn("pricing")         # must block until main releases
        done.set()

    with brain._locked_state():
        assert brain._lock_depth == 1
        t = threading.Thread(target=other)
        t.start()
        assert not done.wait(0.3)
    t.join(30)
    assert seen["depth"] == 0          # was: saw main thread's depth
    assert done.is_set()


def test_init_does_not_clobber_concurrent_learn(tmp_path, monkeypatch):
    import pgnr.personal as personal
    brain = _brain(str(tmp_path))
    original = personal._load_documents_cached

    def learn_during_ingest(*args, **kwargs):
        result = original(*args, **kwargs)
        # Another process learns while this brain is still starting up.
        brain.remember("learned during startup", kind="goal")
        return result

    monkeypatch.setattr(personal, "_load_documents_cached",
                        learn_during_ingest)
    # Force the constructor's manifest/mode save path.
    state = json.loads((brain.state_dir / "brain_state.json").read_text())
    state["manifest"] = {}
    (brain.state_dir / "brain_state.json").write_text(json.dumps(state))
    reopened = PersonalBrain(brain.sources, brain.state_dir)
    assert any(f["text"] == "learned during startup"
               for f in reopened.state["facts"])


def test_external_change_detected_by_inode_same_mtime_size(tmp_path):
    brain = _brain(str(tmp_path))
    brain.remember("before external edit", kind="fact")
    path = brain.state_dir / "brain_state.json"
    before = path.stat()
    state = json.loads(path.read_text())
    state["interactions"] = 7          # same digit count as a 1-digit edit
    raw = json.dumps(state, ensure_ascii=False)
    if len(raw) < before.st_size:
        raw = raw + " " * (before.st_size - len(raw))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(raw[:before.st_size], encoding="utf-8")
    os.utime(tmp, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(tmp, path)              # new inode, same mtime+size
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert path.stat().st_size == before.st_size
    with brain._locked_state():
        pass
    assert brain.state["interactions"] == 7   # mtime-only check missed this


def test_save_outside_lock_reloads_instead_of_clobbering(tmp_path):
    brain = _brain(str(tmp_path))
    other = PersonalBrain(brain.sources, brain.state_dir)
    other.remember("newer fact", kind="goal")
    brain.state["interactions"] = 999  # stale in-memory mutation
    brain.save()
    assert brain.state["interactions"] != 999
    assert any(f["text"] == "newer fact" for f in brain.state["facts"])


# ---------------------------------------------------------------------- rank

def test_affinity_boost_sparse_matches_brute_force_and_caches(tmp_path):
    from types import SimpleNamespace

    from scipy import sparse

    brain = _brain(str(tmp_path))
    # Deterministic stub retriever: entity extraction on a 5-doc corpus
    # is threshold-dependent, the sparse math is what is under test.
    names = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    rng = np.random.default_rng(7)
    doc_entity = sparse.csr_matrix(
        (rng.random((len(brain.documents), len(names))) > 0.4)
        .astype(np.float32))
    doc_entity[0, 0] = 1.0
    doc_entity[0, 1] = 1.0   # alias + canonical in one doc: count once
    brain.retriever = SimpleNamespace(
        nd=len(brain.documents), entity_names=names, doc_entity=doc_entity)
    brain.state["entity_merges"] = {names[0]: "Canonical Concept",
                                    names[1]: "Canonical Concept"}
    brain.state["entity_affinity"] = {"Canonical Concept": 0.7,
                                      names[-1]: -0.3}
    brain.state["category_affinity"] = {brain.documents[0].label: 0.5}
    brain.state["doc_affinity"] = {brain.documents[0].doc_id: 0.4}
    got = brain._affinity_boost()
    # Brute-force reference (the pre-review-4 column-slice formula).
    expect = np.zeros(brain.retriever.nd)
    expect[0] += 0.4
    expect += np.array([0.5 if d.label == brain.documents[0].label else 0.0
                        for d in brain.documents]) * 0.6
    groups = {}
    for j, name in enumerate(names):
        groups.setdefault(brain._canonical_entity(name), []).append(j)
    counts = np.asarray(brain.retriever.doc_entity.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    for canonical, cols in groups.items():
        value = brain.state["entity_affinity"].get(canonical, 0.0)
        if value:
            presence = np.clip(np.asarray(
                brain.retriever.doc_entity[:, cols].sum(axis=1)).ravel(),
                0, 1)
            expect += presence * value / np.sqrt(counts) * 0.8
    # float32 doc_entity in the reference vs float64 sparse product.
    np.testing.assert_allclose(got, expect, rtol=1e-6, atol=1e-6)
    matrix1 = brain._affinity_cache["matrix"]
    brain._affinity_boost()
    assert brain._affinity_cache["matrix"] is matrix1     # cached
    brain.state["entity_merges"] = {}
    brain._affinity_boost()
    assert brain._affinity_cache["matrix"] is not matrix1  # invalidated


def test_rank_argpartition_pool_and_as_of_mask(tmp_path):
    brain = _brain(str(tmp_path))
    hits = brain.rank("pricing planning evidence", top_k=3, diversity=0.0)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    past = min(d.mtime for d in brain.documents) - 10
    assert brain.rank("pricing", top_k=5, as_of=past) == []
    future_hits = brain.rank("pricing planning", top_k=5,
                             as_of="2999-01-01T00:00:00Z")
    assert future_hits
    assert all(np.isfinite(h["score"]) for h in future_hits)
    # Poisoned weight delta cannot NaN the ranking.
    brain.state["weight_deltas"] = {"bm25": float("nan")}
    assert brain.rank("pricing planning", top_k=3)


# --------------------------------------------------------------------- model

def test_model_and_hyperparameter_validation(tmp_path):
    root = _corpus(tmp_path / "src")
    with pytest.raises(ValueError):
        PersonalBrain([root], tmp_path / "s1",
                      model={"weights": {"bm25": float("nan")}})
    with pytest.raises(ValueError):
        PersonalBrain([root], tmp_path / "s2", model={"weights": [1, 2]})
    with pytest.raises(ValueError):
        PersonalBrain([root], tmp_path / "s3", learning_rate=0)
    with pytest.raises(ValueError):
        PersonalBrain([root], tmp_path / "s4", decay=0)
    with pytest.raises(ValueError):
        PersonalBrain([root], tmp_path / "s5", decay=1.5)
    with pytest.raises(ValueError):
        _validate_model({"weights": {"bm25": "high"}})
    # Corrupt saved model falls back to defaults instead of crashing rank.
    brain = PersonalBrain([root], tmp_path / "state")
    (brain.state_dir / "model.json").write_text(
        '{"weights": {"bm25": NaN}}', encoding="utf-8")
    reopened = PersonalBrain([root], tmp_path / "state")
    assert reopened.model["weights"]["bm25"] == 0.7
    assert reopened.rank("pricing planning", top_k=2)


def test_cache_key_failure_never_signs_with_throwaway_key(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / ".cache-key").mkdir()     # key path unusable
    with pytest.raises(OSError):
        _cache_write(state_dir, state_dir / "documents.pkl", {"a": 1})
    cache = state_dir / "documents.pkl"
    cache.write_bytes(b"PGNR-CACHE-v2\n" + b"\x00" * 40)
    assert _cache_read(state_dir, cache) is None   # logged, not crash
