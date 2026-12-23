"""Local human review. Canonical pipeline and experimental artifacts are read-only."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree.ElementTree import ParseError

from score2abc.abc import events_to_abc
from score2abc.melody.musicxml import extract_canonical_melody_events
from score2abc.review_chords import (
    CHORD_SOURCES,
    has_chord_labels,
    strip_chords,
    transfer_accidentals,
)
from score2abc.schemas import WorkItem

MAX_BODY = 256_000
MAX_MODEL_NAME = 100
MAX_PROVENANCE = 64_000
MAX_REVIEW_NOTES = 64_000
# Cap accounting per save at 24 hours without preventing long-session notation saves.
MAX_REVIEW_INTERVAL_MS = 24 * 60 * 60 * 1000
PACKAGE = Path(__file__).resolve().parent


class ReviewError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _safe(root: Path, path: Path) -> Path:
    """Do not follow symlinks, including those inside otherwise allowed roots."""
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(root) or any(p.is_symlink() for p in (path, *path.parents)):
        raise ReviewError("Unsafe source or review path", 400)
    return path


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_metadata(operation: str, actor: str, review_ms: int, previous: bytes) -> dict:
    return {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "operation": operation,
        "reported_actor": actor,
        "review_ms": review_ms,
        "previous_review_sha256": hashlib.sha256(previous).hexdigest() if previous else None,
    }


class ReviewApp:
    def __init__(self, out_dir: Path, renderer_dir: Path | None = None):
        self.out_dir = Path(out_dir).resolve()
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.initial_slug = None
        renderer = shutil.which("abc2svg")
        self.renderer_dir = (
            Path(renderer_dir).resolve()
            if renderer_dir is not None
            else Path(renderer).resolve().parent if renderer else None
        )
        self.node = shutil.which("node")
        self.works = {}
        manifest = _safe(self.out_dir, self.out_dir / "manifest.jsonl")
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = WorkItem.model_validate_json(line)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", item.slug):
                raise ReviewError("Unsafe manifest slug")
            _safe(self.out_dir, self.out_dir / item.slug)
            if item.slug in self.works:
                raise ReviewError("Duplicate manifest slug")
            self.works[item.slug] = item

    @property
    def renderer_available(self) -> bool:
        return bool(
            self.node and self.renderer_dir and (self.renderer_dir / "abc2svg-1.js").is_file()
        )

    def path(self, slug: str, suffix: str = "") -> Path:
        if slug not in self.works:
            raise ReviewError("Unknown work", 404)
        return _safe(self.out_dir, self.out_dir / slug / suffix)

    def validate(self, abc: str) -> dict:
        failure = {"valid": False, "errors": [], "warnings": [], "note_count": 0}
        if not self.renderer_available:
            return {**failure, "errors": ["Local abc2svg and Node renderer unavailable."]}
        try:
            result = subprocess.run(
                [self.node, str(PACKAGE / "review_render.js"), str(self.renderer_dir)],
                input=json.dumps({"abc": abc}),
                text=True,
                capture_output=True,
                timeout=8,
                check=True,
            )
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, ValueError, OSError):
            return {**failure, "errors": ["Notation validation failed or timed out."]}

    def _raw_base(self, slug: str) -> tuple[str, str]:
        edition = _json(self.path(slug, "edition.json"))
        if edition:
            abc = self.path(slug, "base.abc").read_bytes().decode("utf-8")
            if _hash(abc) != edition["abc_sha256"]:
                raise ReviewError("Edition base changed. Create a new proposal desk.", 409)
            return abc, "edition"
        stage = _json(self.path(slug, "stages/extract_melody.json"))
        abc_path = self.path(slug, "final/melody_with_chords.abc")
        if stage.get("status") == "success" and abc_path.is_file():
            backend = _json(self.path(slug, "stages/extract_musicxml.json"))
            kind = backend.get("params", {}).get("backend")
            status = "fixture_manual" if kind in ("fixture", "manual") else "recognized"
            return abc_path.read_text(encoding="utf-8"), status
        title = self.works[slug].metadata.title.replace("\n", " ").replace("\r", " ")
        metadata = self.works[slug].metadata
        meter = metadata.time_signature or "?"
        if not re.fullmatch(r"(?:[0-9]+/[0-9]+|C\|?)", meter):
            meter = "?"
        key = metadata.key_hint or "?"
        if not re.fullmatch(r"[A-G][#b]?(?:m|maj|min|dor|phr|lyd|mix|aeo|loc)?", key):
            key = "?"
        return (
            f"X:1\nT:{title}\nM:{meter}\nL:1/8\nK:{key}\n"
            "% Confirm meter and key from manuscript before review\n",
            "no_recognition",
        )

    def _generated_chord_source(self, slug: str) -> str:
        events = _json(self.path(slug, "intermediate/events.json"))
        source = events.get("chord_source")
        if source in CHORD_SOURCES:
            return source
        chords = events.get("chords")
        if chords == []:
            return "none"
        ocr = _json(self.path(slug, "intermediate/chords.json"))
        fields = ("measure", "onset_beats", "symbol")
        if chords and [tuple(c.get(k) for k in fields) for c in chords] == [
            tuple(c.get(k) for k in fields) for c in ocr.get("chords", [])
        ]:
            return "automatic_ocr"
        return "unknown"

    def _supplied_base(self, slug: str) -> str:
        raw, status = self._raw_base(slug)
        backend = _json(self.path(slug, "stages/extract_musicxml.json"))
        if status == "no_recognition" or backend.get("params", {}).get("backend") not in (
            "fixture",
            "manual",
        ):
            raise ValueError("Chord refresh requires supplied MusicXML")
        events = _json(self.path(slug, "intermediate/events.json"))
        if events_to_abc(events, self.works[slug].metadata) != raw:
            raise ValueError("Existing events do not reproduce the generated ABC")
        xml = next(
            (
                self.path(slug, name)
                for name in ("intermediate/musicxml.xml", "intermediate/musicxml.musicxml")
                if self.path(slug, name).is_file()
            ),
            None,
        )
        if xml is None:
            raise ValueError("Supplied MusicXML is unavailable")
        supplied = extract_canonical_melody_events(xml)
        cached_notes = [
            {key: value for key, value in note.items() if key != "tie"}
            for note in events.get("notes", [])
        ]
        if supplied.get("notes") != cached_notes or supplied.get("time_signature") != events.get(
            "time_signature"
        ):
            raise ValueError("Supplied MusicXML melody does not match cached events")
        chords = supplied.get("chords")
        if not chords:
            raise ValueError("Supplied MusicXML contains no harmonies")
        refreshed = events_to_abc({**events, "chords": chords}, self.works[slug].metadata)
        if strip_chords(raw) != strip_chords(refreshed):
            raise ValueError("Supplied harmonies change notation structure")
        return refreshed

    def _base_info(self, slug: str) -> tuple[str, str, str]:
        raw, status = self._raw_base(slug)
        if status == "edition":
            return raw, status, "edition" if has_chord_labels(raw) else "none"
        if status == "no_recognition":
            return raw, status, "none"
        try:
            return self._supplied_base(slug), status, "supplied_musicxml"
        except (ValueError, OSError, ParseError):
            return raw, status, self._generated_chord_source(slug)

    def base(self, slug: str) -> tuple[str, str]:
        abc, status, _ = self._base_info(slug)
        return abc, status

    def _saved_chord_source(self, slug: str, saved: dict) -> str:
        if saved.get("chord_source") in CHORD_SOURCES:
            return saved["chord_source"]
        raw, _ = self._raw_base(slug)
        if saved.get("base_abc") == raw:
            return self._generated_chord_source(slug)
        return "unknown"

    def refresh_supplied_chords(self, slug: str, expected_revision: int) -> dict:
        """Explicitly upgrade a saved draft; preserve an exact create-once backup first."""
        with self.lock:
            target = self.path(slug, "overrides/review.json")
            previous_bytes = target.read_bytes() if target.exists() else b""
            previous = json.loads(previous_bytes) if previous_bytes else {}
            if (
                type(expected_revision) is not int
                or not previous
                or previous.get("revision") != expected_revision
            ):
                raise ReviewError("Stale or missing review revision", 409)
            old_base = previous.get("base_abc")
            if not isinstance(old_base, str) or previous.get("base_abc_sha256") != _hash(old_base):
                raise ReviewError("Saved base provenance is missing or inconsistent", 409)
            try:
                new_base = self._supplied_base(slug)
                updated = transfer_accidentals(old_base, previous["abc"], new_base)
            except (ValueError, OSError, ParseError) as exc:
                raise ReviewError(str(exc), 409) from exc
            validation = self.validate(updated)
            if not validation["valid"] or not validation["note_count"]:
                raise ReviewError("Refreshed notation did not validate", 422)
            backup = self.path(slug, "overrides/review.before_supplied_chords.json")
            if backup.exists():
                raise ReviewError("Supplied-chord refresh backup already exists", 409)
            payload = {
                **previous,
                "abc": updated,
                "revision": expected_revision + 1,
                "review_state": "draft",
                "base_abc": new_base,
                "base_abc_sha256": _hash(new_base),
                "chord_source": "supplied_musicxml",
                "save_metadata": _save_metadata(
                    "supplied_chord_refresh", "system", 0, previous_bytes
                ),
            }
            # An exclusive exact backup precedes replacement; a failed refresh never
            # discards the old review, and cannot silently overwrite an earlier backup.
            with backup.open("xb") as handle:
                handle.write(previous_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            self._write_review(slug, target, payload)
            return self.work(slug)

    def _archive_current(self, slug: str, target: Path) -> Path | None:
        """Keep the exact prior bytes before replacement, without overwriting a checkpoint."""
        if not target.exists():
            return None
        previous = target.read_bytes()
        try:
            revision = json.loads(previous)["revision"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ReviewError("Saved review cannot be archived", 409) from exc
        if type(revision) is not int or revision < 0:
            raise ReviewError("Saved review has an invalid revision", 409)
        history = self.path(slug, "overrides/history")
        history.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(previous).hexdigest()
        archive = self.path(slug, f"overrides/history/{revision}-{digest}.json")
        for existing in history.glob(f"{revision}-*.json"):
            existing = _safe(self.out_dir, existing)
            if existing != archive:
                raise ReviewError("Conflicting archived review revision", 409)
        if archive.exists():
            if archive.read_bytes() != previous:
                raise ReviewError("Archived review hash or contents changed", 409)
            return archive
        with tempfile.NamedTemporaryFile(mode="wb", dir=history, delete=False) as handle:
            temp = Path(handle.name)
            try:
                handle.write(previous)
                handle.flush()
                os.fsync(handle.fileno())
                try:
                    os.link(temp, archive)
                except FileExistsError:
                    if (
                        self.path(slug, f"overrides/history/{archive.name}").read_bytes()
                        != previous
                    ):
                        raise ReviewError("Archived review hash or contents changed", 409) from None
            finally:
                temp.unlink(missing_ok=True)
        return archive

    def checkpoint_history(self, slug: str) -> Path | None:
        """Archive a current legacy review without changing its revision or bytes."""
        with self.lock:
            return self._archive_current(slug, self.path(slug, "overrides/review.json"))

    def history(self, slug: str) -> list[dict]:
        """Return verified archived revisions and the current revision once."""
        with self.lock:
            history = self.path(slug, "overrides/history")
            paths = sorted(history.glob("*.json")) if history.exists() else []
            current = self.path(slug, "overrides/review.json")
            if current.exists():
                paths.append(current)
            revisions = {}
            for path in paths:
                path = _safe(self.out_dir, path)
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                try:
                    review = json.loads(raw)
                    revision = review["revision"]
                except (ValueError, KeyError, TypeError) as exc:
                    raise ReviewError("Invalid review history record", 409) from exc
                if type(revision) is not int or revision < 0:
                    raise ReviewError("Invalid review history revision", 409)
                if path != current and path.name != f"{revision}-{digest}.json":
                    raise ReviewError("Archived review hash or revision changed", 409)
                prior = revisions.get(revision)
                if prior:
                    if prior["sha256"] != digest:
                        raise ReviewError("Conflicting review history revision", 409)
                    prior["current"] = prior["current"] or path == current
                    continue
                revisions[revision] = {
                    "revision": revision,
                    "sha256": digest,
                    "current": path == current,
                    "save_metadata": review.get("save_metadata")
                    or {
                        "saved_at": None,
                        "operation": "unknown",
                        "reported_actor": "unknown",
                        "review_ms": None,
                        "previous_review_sha256": None,
                    },
                    "review": review,
                }
            for revision, entry in revisions.items():
                metadata = entry["save_metadata"]
                if not isinstance(metadata, dict):
                    raise ReviewError("Invalid review history metadata", 409)
                previous_hash = metadata.get("previous_review_sha256")
                if previous_hash is None:
                    continue
                predecessor = revisions.get(revision - 1)
                if predecessor is None:
                    raise ReviewError("Missing predecessor review revision", 409)
                if predecessor["sha256"] != previous_hash:
                    raise ReviewError("Predecessor review hash does not match", 409)
            return [revisions[revision] for revision in sorted(revisions)]

    def _write_review(self, slug: str, target: Path, payload: dict) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as handle:
            temp = Path(handle.name)
            try:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
                self._archive_current(slug, target)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)

    @staticmethod
    def _write_new_review(target: Path, payload: dict) -> None:
        """Publish a fully written review only when the destination is still absent."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as handle:
            temp = Path(handle.name)
            try:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
                try:
                    os.link(temp, target)
                except FileExistsError as exc:
                    raise ReviewError("Review already exists; refusing to overwrite", 409) from exc
            finally:
                temp.unlink(missing_ok=True)

    def assets(self, slug: str) -> dict:
        result = {}
        for path in sorted(self.path(slug, "pages").glob("page_*.png")):
            if not re.fullmatch(r"page_\d+\.png", path.name):
                continue
            path = _safe(self.out_dir, path)
            result[f"page-{path.stem}"] = (path, "page", path.stem.replace("_", " "))
        review_sources = self.path(slug, "review_sources")
        manuscript_systems = []
        for path in sorted(review_sources.glob("system_*.png")):
            if not re.fullmatch(r"system_\d{3}\.png", path.name):
                continue
            path = _safe(self.out_dir, path)
            if path.is_file():
                manuscript_systems.append(path)
        systems = manuscript_systems or [
            _safe(self.out_dir, path)
            for path in sorted(self.path(slug, "systems").glob("system_*.png"))
            if re.fullmatch(r"system_\d+\.png", path.name)
        ]
        for path in systems:
            result[f"system-{path.stem}"] = (
                path,
                "system",
                (
                    f"manuscript system {path.stem.removeprefix('system_')}"
                    if manuscript_systems
                    else path.stem.replace("_", " ")
                ),
            )
        # A manifest PDF may live in the sibling dataset directory; never serve arbitrary paths.
        local_pdf = self.path(slug, "source.pdf")
        if local_pdf.is_file():
            result["source-pdf"] = (local_pdf, "pdf", "Original PDF")
            return result
        pdf = self.out_dir / self.works[slug].pdf_path
        try:
            pdf = _safe(self.out_dir.parent, pdf)
            if pdf.is_file() and pdf.suffix.lower() == ".pdf":
                result["source-pdf"] = (pdf, "pdf", "Original PDF")
        except ReviewError:
            pass
        return result

    def work(self, slug: str) -> dict:
        with self.lock:
            base, status, chord_source = self._base_info(slug)
            draft = _json(self.path(slug, "overrides/review.json"))
            abc = draft.get("abc", base)
            return {
                "slug": slug,
                "metadata": self.works[slug].metadata.model_dump(),
                "abc": abc,
                "revision": draft.get("revision", 0),
                "review_state": draft.get("review_state", "unreviewed"),
                "unresolved": draft.get("unresolved", []),
                "review_notes": draft.get("review_notes", ""),
                "active_review_ms": draft.get("active_review_ms", 0),
                "source_status": status,
                "edition_base": (
                    _json(self.path(slug, "edition.json")) if status == "edition" else None
                ),
                "chord_source": self._saved_chord_source(slug, draft) if draft else chord_source,
                "draft_source": draft.get("draft_source"),
                "model_name": draft.get("model_name"),
                "provenance": draft.get("provenance"),
                "base_changed": bool(draft and draft.get("base_abc_sha256") != _hash(base)),
                "sources": [
                    {"id": id_, "label": label, "kind": kind, "url": f"/assets/{slug}/{id_}"}
                    for id_, (_, kind, label) in self.assets(slug).items()
                ],
                "validation": self.validate(abc),
            }

    def seed_model_draft(
        self,
        slug: str,
        abc: str,
        unresolved: list[str],
        model_name: str = "Astra",
        provenance: dict | None = None,
    ) -> dict:
        """Create one model-authored manuscript draft without touching generated artifacts."""
        if not isinstance(abc, str) or len(abc.encode("utf-8")) > MAX_BODY:
            raise ReviewError("ABC must be bounded text")
        if (
            not isinstance(unresolved, list)
            or len(unresolved) > 100
            or any(not isinstance(value, str) or len(value) > 2000 for value in unresolved)
        ):
            raise ReviewError("Invalid unresolved items")
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or len(model_name) > MAX_MODEL_NAME
        ):
            raise ReviewError("Model name must be bounded text")
        if provenance is None:
            provenance = {}
        if not isinstance(provenance, dict):
            raise ReviewError("Provenance must be a JSON object")
        try:
            encoded_provenance = json.dumps(provenance, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ReviewError("Provenance must be a JSON object") from exc
        if len(encoded_provenance.encode("utf-8")) > MAX_PROVENANCE:
            raise ReviewError("Provenance must be bounded JSON")
        provenance = json.loads(encoded_provenance)

        with self.lock:
            target = self.path(slug, "overrides/review.json")
            if target.exists() or target.is_symlink():
                raise ReviewError("Review already exists; refusing to overwrite", 409)
            validation = self.validate(abc)
            if not validation["valid"] or not validation["note_count"]:
                raise ReviewError("Model draft requires valid notation with notes", 422)
            base, _, _ = self._base_info(slug)
            payload = {
                "chord_source": "model_from_manuscript" if has_chord_labels(abc) else "none",
                "draft_source": "model_from_manuscript",
                "model_name": model_name.strip(),
                "provenance": provenance,
                "version": 1,
                "abc": abc,
                "revision": 1,
                "review_state": "draft",
                "unresolved": unresolved,
                "active_review_ms": 0,
                "base_abc_sha256": _hash(base),
                "base_abc": base,
                "save_metadata": _save_metadata("model_seed", "model", 0, b""),
            }
            self._write_new_review(target, payload)
            return self.work(slug)

    def state(self) -> dict:
        works = []
        for slug, item in self.works.items():
            saved = _json(self.path(slug, "overrides/review.json"))
            works.append(
                {
                    "slug": slug,
                    **item.metadata.model_dump(),
                    "review_state": saved.get("review_state", "unreviewed"),
                    "has_draft": bool(saved),
                }
            )
        return {
            "csrf_token": self.token,
            "renderer_available": self.renderer_available,
            "initial_slug": self.initial_slug,
            "works": works,
        }

    def save(self, slug: str, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ReviewError("Expected JSON object")
        abc, state = body.get("abc"), body.get("review_state")
        unresolved, elapsed = body.get("unresolved", []), body.get("review_ms", 0)
        if not isinstance(abc, str) or len(abc.encode("utf-8")) > MAX_BODY:
            raise ReviewError("ABC must be bounded text")
        if state not in ("draft", "reviewed"):
            raise ReviewError("Review state must be draft or reviewed")
        if (
            not isinstance(unresolved, list)
            or len(unresolved) > 100
            or any(not isinstance(v, str) or len(v) > 2000 for v in unresolved)
        ):
            raise ReviewError("Invalid unresolved items")
        if type(elapsed) is not int or elapsed < 0:
            raise ReviewError("review_ms must be a nonnegative integer")
        elapsed = min(elapsed, MAX_REVIEW_INTERVAL_MS)
        actor = body.get("reported_actor", "unknown")
        if actor not in ("human", "model", "system", "unknown"):
            raise ReviewError("Invalid reported actor")
        with self.lock:
            target = self.path(slug, "overrides/review.json")
            previous_bytes = target.read_bytes() if target.exists() else b""
            previous = json.loads(previous_bytes) if previous_bytes else {}
            if type(body.get("revision")) is not int or body["revision"] != previous.get(
                "revision", 0
            ):
                raise ReviewError("Stale revision; reopen the saved work before saving", 409)
            review_notes = body.get("review_notes", previous.get("review_notes", ""))
            if (
                not isinstance(review_notes, str)
                or len(review_notes.encode("utf-8")) > MAX_REVIEW_NOTES
            ):
                raise ReviewError("Review notes must be bounded text")
            validation = self.validate(abc)
            if state == "reviewed" and (
                not validation["valid"] or not validation["note_count"] or unresolved
            ):
                raise ReviewError(
                    "Reviewed requires valid notation with notes and no unresolved items", 422
                )
            base, _, chord_source = self._base_info(slug)
            payload = {
                "chord_source": (
                    self._saved_chord_source(slug, previous) if previous else chord_source
                ),
                "version": 1,
                "abc": abc,
                "revision": body["revision"] + 1,
                "review_state": state,
                "unresolved": unresolved,
                "review_notes": review_notes,
                "active_review_ms": previous.get("active_review_ms", 0) + elapsed,
                "base_abc_sha256": previous.get("base_abc_sha256", _hash(base)),
                "base_abc": previous.get("base_abc", base),
                "save_metadata": _save_metadata(
                    "human_save" if actor == "human" else "save", actor, elapsed, previous_bytes
                ),
            }
            if previous.get("draft_source") == "model_from_manuscript":
                payload.update(
                    draft_source="model_from_manuscript",
                    model_name=previous.get("model_name"),
                    provenance=previous.get("provenance", {}),
                )
            self._write_review(slug, target, payload)
            return self.work(slug)

    def export(self, slug: str) -> bytes:
        with self.lock:
            saved = _json(self.path(slug, "overrides/review.json"))
            if not saved:
                raise ReviewError("Save a valid draft before exporting", 422)
            validation = self.validate(saved["abc"])
            if not validation["valid"] or not validation["note_count"]:
                raise ReviewError(
                    "Saved notation cannot be exported: "
                    + "; ".join(validation["errors"] or ["No notes found"]),
                    422,
                )
            return saved["abc"].encode("utf-8")


def create_server(app: ReviewApp, host: str = "127.0.0.1", port: int = 0):
    if host != "127.0.0.1":
        raise ValueError("Review server must bind to 127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, data, content_type="application/json", status=200, filename=None):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
            )
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self, mutation=False):
            try:
                authority = f"127.0.0.1:{self.server.server_port}"
                if self.headers.get("Host") != authority:
                    raise ReviewError("Invalid Host", 403)
                origin = self.headers.get("Origin")
                if origin and origin != f"http://{authority}":
                    raise ReviewError("Cross-origin request rejected", 403)
                path = unquote(urlsplit(self.path).path)
                if mutation:
                    if self.headers.get("X-Review-Token") != app.token:
                        raise ReviewError("Invalid review token", 403)
                    if self.headers.get_content_type() != "application/json":
                        raise ReviewError("Expected application/json", 415)
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_BODY:
                        raise ReviewError("Request too large or empty", 413)
                    match = re.fullmatch(r"/api/work/([^/]+)", path)
                    if not match:
                        raise ReviewError("Unknown endpoint", 404)
                    return self.respond(app.save(match[1], json.loads(self.rfile.read(size))))
                if path == "/api/state":
                    return self.respond(app.state())
                match = re.fullmatch(r"/api/work/([^/]+)(/export\.abc|/history)?", path)
                if match:
                    if match[2] == "/history":
                        return self.respond(app.history(match[1]))
                    if match[2] == "/export.abc":
                        with app.lock:
                            exported = app.export(match[1])
                            saved = _json(app.path(match[1], "overrides/review.json"))
                            suffix = "reviewed" if saved["review_state"] == "reviewed" else "draft"
                            return self.respond(
                                exported,
                                "text/vnd.abc; charset=utf-8",
                                filename=f"{match[1]}-{suffix}.abc",
                            )
                    return self.respond(app.work(match[1]))
                match = re.fullmatch(r"/assets/([^/]+)/([^/]+)", path)
                if match:
                    asset = app.assets(match[1]).get(match[2])
                    if not asset:
                        raise ReviewError("Unknown asset", 404)
                    return self.respond(
                        asset[0].read_bytes(),
                        mimetypes.guess_type(asset[0])[0] or "application/octet-stream",
                    )
                if path in ("/", "/review_ui.js", "/review_ui.css", "/review_playback.js"):
                    file = PACKAGE / ("review_ui.html" if path == "/" else path[1:])
                elif path in ("/renderer/abc2svg-1.js", "/renderer/toaudio-1.js"):
                    if not app.renderer_dir:
                        raise ReviewError("Renderer unavailable", 404)
                    file = app.renderer_dir / path.rsplit("/", 1)[1]
                else:
                    raise ReviewError("Unknown endpoint", 404)
                if not file.is_file():
                    raise ReviewError("Asset unavailable", 404)
                return self.respond(
                    file.read_bytes(), mimetypes.guess_type(file)[0] or "text/plain"
                )
            except ReviewError as exc:
                self.respond({"error": str(exc)}, status=exc.status)
            except (ValueError, OSError, KeyError):
                self.respond({"error": "Invalid request or unavailable local artifact"}, status=400)

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch(mutation=True)

    return ThreadingHTTPServer((host, port), Handler)


def run_review(
    out_dir: Path, slug: str | None = None, port: int = 8766, open_browser: bool = False
) -> int:
    app = ReviewApp(out_dir)
    if slug is not None:
        app.path(slug)
    app.initial_slug = slug
    server = create_server(app, port=port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Local collection review: {url} (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
