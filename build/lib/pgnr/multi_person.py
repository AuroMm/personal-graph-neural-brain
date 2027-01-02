"""Multi-person isolation: one namespace, state dir and consent per person.

Layout under a root the operator owns::

    <root>/people.json            registry (person -> consent record)
    <root>/<person_id>/state/     that person's PersonalBrain state
    <root>/<person_id>/imports/   that person's imported-document mirror

Isolation rules, enforced here rather than by convention:

- ``person_id`` is a strict slug — no path separators, no ``..``, no
  reserved names — so a namespace can never escape the root.
- Registration requires explicit consent (``consent=True``) naming the
  sources; the record is stored before anything is ingested.
- ``brain(person_id)`` re-checks consent on every open: no record, a
  revoked record, or a requested source outside the consented list
  all refuse with ``PermissionError`` before any file is read.
- A person's sources may not point inside another person's namespace
  (that would read their state/imports through the side door), and
  the state dir is always inside the person's own namespace.
- Facts, affinities, traces and feedback live in per-person state
  dirs, so learning about one person cannot leak into another's
  profile, ranking or context pack.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_PERSON_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_RESERVED = {"people", "state", "imports", "admin", "system", "root",
             "default", "shared", "all"}


def validate_person_id(person_id: str) -> str:
    """A namespace-safe person id, or ValueError."""
    if not isinstance(person_id, str) or not _PERSON_ID_RE.match(person_id):
        raise ValueError(
            f"invalid person_id {person_id!r}: use 1-64 chars of "
            "letters/digits/'-'/'_', starting alphanumeric")
    if person_id.lower() in _RESERVED:
        raise ValueError(f"person_id {person_id!r} is reserved")
    return person_id


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _resolved(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


class MultiPersonBrain:
    """Registry + consent gate + per-person ``PersonalBrain`` factory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError as exc:
            logger.debug("chmod people root %s failed: %s", self.root, exc)
        self._registry_path = self.root / "people.json"

    # ------------------------------------------------------------- registry
    def _load_registry(self) -> dict[str, Any]:
        if not self._registry_path.exists():
            return {"people": {}}
        try:
            data = json.loads(
                self._registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(
                f"corrupt people registry {self._registry_path}: {exc}"
            ) from exc
        if not isinstance(data, dict) or not isinstance(
                data.get("people"), dict):
            raise ValueError(
                f"corrupt people registry {self._registry_path}: "
                "expected {\"people\": {...}}")
        return data

    def _save_registry(self, registry: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".people-",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(registry, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, self._registry_path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def namespace(self, person_id: str) -> Path:
        return self.root / validate_person_id(person_id)

    def state_dir(self, person_id: str) -> Path:
        return self.namespace(person_id) / "state"

    def imports_dir(self, person_id: str) -> Path:
        return self.namespace(person_id) / "imports"

    def list_people(self) -> list[dict[str, Any]]:
        registry = self._load_registry()
        return [self._public_record(pid, record)
                for pid, record in sorted(registry["people"].items())]

    @staticmethod
    def _public_record(person_id: str, record: dict[str, Any]) -> dict[str, Any]:
        consent = record.get("consent") or {}
        return {"person_id": person_id,
                "sources": list(record.get("sources", [])),
                "consent_ts": consent.get("ts"),
                "consent_note": consent.get("note", ""),
                "revoked_at": record.get("revoked_at"),
                "registered_at": record.get("registered_at")}

    def person_info(self, person_id: str) -> dict[str, Any]:
        validate_person_id(person_id)
        record = self._load_registry()["people"].get(person_id)
        if record is None:
            raise KeyError(f"unknown person: {person_id}")
        return self._public_record(person_id, record)

    # --------------------------------------------------------------- consent
    def _check_source_placement(self, person_id: str,
                                sources: Sequence[str]) -> None:
        """No source may live inside another person's namespace."""
        root_real = self.root.resolve()
        own = self.namespace(person_id).resolve()
        for source in sources:
            real = Path(source).expanduser().resolve()
            if real == root_real or (
                    real.is_relative_to(root_real)
                    and not real.is_relative_to(own)):
                raise PermissionError(
                    f"source {source} is inside the people root but "
                    f"outside {person_id}'s namespace; refusing "
                    "cross-person access")

    def register(self, person_id: str, sources: Sequence[str | Path], *,
                 consent: bool = False, note: str = "") -> dict[str, Any]:
        """Register a person + consented sources.  Nothing is ingested.

        ``consent=True`` is the person's explicit agreement to ingest
        exactly these sources into their namespace; without it this
        refuses and records nothing.
        """
        validate_person_id(person_id)
        source_list = [str(Path(s).expanduser()) for s in sources]
        if not source_list:
            raise ValueError("register needs at least one source")
        if not consent:
            raise PermissionError(
                f"consent required: {person_id} must explicitly agree "
                "to ingest: " + ", ".join(source_list))
        self._check_source_placement(person_id, source_list)
        registry = self._load_registry()
        existing = registry["people"].get(person_id, {})
        record = {
            "sources": source_list,
            "registered_at": existing.get("registered_at") or _now(),
            "revoked_at": None,
            "consent": {"ts": _now(), "sources": source_list,
                        "note": note, "person_id": person_id},
        }
        registry["people"][person_id] = record
        self.namespace(person_id).mkdir(parents=True, exist_ok=True)
        self.state_dir(person_id).mkdir(parents=True, exist_ok=True)
        self.imports_dir(person_id).mkdir(parents=True, exist_ok=True)
        self._save_registry(registry)
        return self._public_record(person_id, record)

    def check_consent(self, person_id: str,
                      sources: Sequence[str | Path] | None = None
                      ) -> dict[str, Any]:
        """Consent verdict without ingesting anything."""
        validate_person_id(person_id)
        record = self._load_registry()["people"].get(person_id)
        if record is None:
            return {"person_id": person_id, "ok": False,
                    "reason": "not registered", "unconsented": []}
        if record.get("revoked_at"):
            return {"person_id": person_id, "ok": False,
                    "reason": f"consent revoked at {record['revoked_at']}",
                    "unconsented": []}
        consented = {_resolved(s) for s in
                     (record.get("consent") or {}).get("sources", [])}
        if not consented:
            return {"person_id": person_id, "ok": False,
                    "reason": "no consent record", "unconsented": []}
        wanted = [str(s) for s in (sources if sources is not None
                                   else record.get("sources", []))]
        unconsented = [s for s in wanted if _resolved(s) not in consented]
        return {"person_id": person_id, "ok": not unconsented,
                "reason": "" if not unconsented else
                "sources outside recorded consent",
                "consented_sources": sorted(consented),
                "unconsented": unconsented}

    def revoke(self, person_id: str) -> dict[str, Any]:
        """Revoke consent: the brain refuses to open until re-registered.

        Data is kept (deletion is ``delete_person``); revocation is
        the immediate stop switch.
        """
        validate_person_id(person_id)
        registry = self._load_registry()
        record = registry["people"].get(person_id)
        if record is None:
            raise KeyError(f"unknown person: {person_id}")
        record["revoked_at"] = _now()
        self._save_registry(registry)
        return self._public_record(person_id, record)

    def delete_person(self, person_id: str, *,
                      confirm: bool = False) -> dict[str, Any]:
        """Delete a namespace + registry entry (requires confirm=True)."""
        validate_person_id(person_id)
        if not confirm:
            raise PermissionError(
                f"delete_person({person_id}) needs confirm=True; "
                "revoke() is the reversible stop switch")
        registry = self._load_registry()
        if person_id not in registry["people"]:
            raise KeyError(f"unknown person: {person_id}")
        namespace = self.namespace(person_id)
        # Belt and braces: only ever delete <root>/<person_id> itself.
        if namespace.resolve().parent != self.root.resolve():
            raise PermissionError(f"refusing to delete {namespace}")
        del registry["people"][person_id]
        self._save_registry(registry)
        if namespace.exists():
            shutil.rmtree(namespace)
        return {"person_id": person_id, "deleted": True}

    # ----------------------------------------------------------------- brain
    def brain(self, person_id: str,
              sources: Sequence[str | Path] | None = None, **kwargs: Any):
        """Open this person's brain, consent-checked, state-isolated.

        ``sources`` defaults to the registered (consented) list; any
        override must be a subset of it.  Extra kwargs pass through to
        ``PersonalBrain`` (e.g. ``skeleton=True``).
        """
        validate_person_id(person_id)
        record = self._load_registry()["people"].get(person_id)
        if record is None:
            raise PermissionError(
                f"unknown person {person_id}: register with consent first")
        wanted = [str(s) for s in (sources if sources is not None
                                   else record.get("sources", []))]
        verdict = self.check_consent(person_id, wanted)
        if not verdict["ok"]:
            raise PermissionError(
                f"consent check failed for {person_id}: "
                f"{verdict['reason']}"
                + (f" ({', '.join(verdict['unconsented'])})"
                   if verdict["unconsented"] else ""))
        self._check_source_placement(person_id, wanted)
        from .personal import PersonalBrain  # deferred: import cycle

        brain = PersonalBrain(wanted, self.state_dir(person_id), **kwargs)
        # Mirror consent into the brain's own state so its health
        # check / profile agree with the registry.
        consent = record.get("consent") or {}
        recorded = {_resolved(s) for s in
                     ((brain.state.get("consent") or {}).get("sources")
                      or [])}
        if recorded != {_resolved(s) for s in consent.get("sources", [])}:
            brain.record_consent(list(consent.get("sources", [])),
                                 note=str(consent.get("note", "")))
        return brain
