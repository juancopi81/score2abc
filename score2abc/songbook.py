"""Pinned private collections and the publisher's decisions for a songbook build."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .edition import asset, digest, read_json, verify_release, write_json
from .study import new_directory

PERMISSIONS = ("listing", "metadata", "abc", "images", "alignment", "audio")
IDENTITY = ("collection_id", "edition_id", "title")
LEGACY_COLUMNS = (*IDENTITY, *PERMISSIONS, "decision")
BASIS = ("composition_basis", "piano_setting_basis", "scan_basis")
COLUMNS = (*LEGACY_COLUMNS, *BASIS)
STATES = {"pending", "cleared", "withheld"}
VERSION = 3


def identifier(key: str) -> str:
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", key):
        raise ValueError(f"Invalid songbook identifier {key!r}")
    return key


@dataclass
class Collection:
    root: Path
    manifest: str
    pin: str
    data: dict
    pairs: dict

    @property
    def id(self) -> str:
        return self.data["collections"][0]["collection_id"]

    def descriptor(self, master: Path) -> dict:
        return {
            "collection_id": self.id,
            "path": os.path.relpath(self.root, master),
            "release": self.data["release_version"],
            "manifest": self.manifest,
            "sha256": self.pin,
        }


def check_sections(row: dict, source_route: list[int]) -> None:
    """Sections partition performed visits. A return need not increase the written bar."""
    if "sections" not in row:
        return
    seen = set()
    start = 1
    for section in row["sections"]:
        if set(section) != {
            "section_id",
            "kind",
            "label",
            "first_visit",
            "last_visit",
            "source_bars",
            "completeness",
        }:
            raise ValueError("Unexpected section fields")
        key = identifier(section["section_id"])
        stop = section["last_visit"]
        if (
            key in seen
            or not key.startswith(row["work_id"] + "-")
            or type(section["first_visit"]) is not int
            or section["first_visit"] != start
            or type(stop) is not int
            or not start <= stop <= len(source_route)
            or section["kind"] not in {"movement", "introduction", "coda", "return", "ending"}
            or set(section["label"]) != {"es", "en"}
            or not all(isinstance(v, str) and v.strip() for v in section["label"].values())
            or any(type(n) is not int for n in section["source_bars"])
            or section["source_bars"] != sorted(set(source_route[start - 1 : stop]))
            or section["completeness"] not in {"complete", "fragment", "gap"}
        ):
            raise ValueError(f"Invalid section {key}")
        seen.add(key)
        start = stop + 1
    if not seen or start != len(source_route) + 1:
        raise ValueError(f"Incomplete section route for {row['work_id']}")


def _piano_edition(root: Path, manifest: dict) -> tuple[dict, dict]:
    """Read the portable, paired piano edition, never the earlier study catalogs."""
    pins = manifest["sha256"]
    for name, sha in pins.items():
        if digest(asset(root, name)) != sha:
            raise ValueError(f"Changed portable file {name}")
    data = read_json(asset(root, "library/catalog.json"))
    pairs = read_json(asset(root, "pairs.json"))
    if not (
        data["visibility"] == manifest["visibility"] == "private"
        and pairs["private"] is True
        and all(t["publication_authorized"] is False for t in (data, pairs, manifest))
        and pairs["catalog_sha256"] == pins["library/catalog.json"] == manifest["library_sha256"]
        and pairs["version"] == manifest["edition"] == data["release_version"]
        and "pairs.json" in pins
        and manifest["collection"] == data["collections"][0]["collection_id"]
    ):
        raise ValueError("Inconsistent piano edition manifest")
    by_work = {p["work_id"]: p for p in pairs["works"]}
    if (
        len(by_work) != len(pairs["works"])
        or len(by_work) != len(data["works"])
        or by_work.keys() != {r["work_id"] for r in data["works"]}
    ):
        raise ValueError("Expected one source pair per lead sheet")
    for row in data["works"]:
        pair = by_work[row["work_id"]]
        files = pair["files"]
        if not (
            (
                row["source_kind"] == "printed_piano"
                or (
                    row["source_kind"] == "manuscript"
                    and row.get("source_instrumentation") == "piano"
                    and row.get("arrangement") == "editorial_lead_sheet"
                )
            )
            and row["chord_origin"] == "editorial"
            and row["approved"] is False
            and pair["approved"] is False
            and row["publication_authorized"] is False
            and set(row["publication"].values()) == {"pending"}
            and pair["revision"] == row["edition_revision"] == row["revision"]
            and pair["id"] == row["id"]
            and pair["title"] == row["title"]
            # A reduction can repeat source bars as explicit navigation links.
            and pair["written"] == row["written_source_bars"]
            and pair["visits"] == row["played"]
            and files["lead"]["sha256"] == row["abc_sha256"] == row["hashes"][row["abc"]]
            and files["pdf"]["sha256"] == row["source_sha256"]
            and files["piano"]["path"].endswith(".musicxml")
            and all(pins[f"library/{k}"] == v for k, v in row["hashes"].items())
            and all(pins[f["path"]] == f["sha256"] for f in files.values())
        ):
            raise ValueError(f"Inconsistent piano pair for {row['edition_id']}")
        mapping = read_json(asset(root / "library", row["alignment"]))
        pages = (
            mapping["display_pages"] if "display_pages" in mapping else [mapping["display_page"]]
        )
        systems = {(s["page"], s["system"]): s["written"] for s in mapping["systems"]}
        if (
            len(systems) != len(mapping["systems"])
            or not pages
            or ("images" in row and len(pages) != len(row["images"]))
            or any(page["source_sha256"] != row["source_sha256"] for page in pages)
            or any(not 1 <= page <= len(pages) for page, _ in systems)
            or [b["bar"] for b in mapping["bars"]] != list(range(1, row["written"] + 1))
            or {b["written"] for b in mapping["bars"]} != set(range(1, pair["written"] + 1))
        ):
            raise ValueError(f"Invalid source mapping for {row['edition_id']}")
        for bar in mapping["bars"]:
            region = systems.get((bar["page"], bar["system"]))
            if not region or not region[0] <= bar["written"] <= region[1]:
                raise ValueError(f"Invalid source system for {row['edition_id']} bar {bar['bar']}")
        if "sections" in row:
            written = [b["written"] for b in mapping["bars"]]
            route = row["route"]
            if len(route) != row["played"] or any(not 1 <= b <= len(written) for b in route):
                raise ValueError("Invalid section playback route")
            check_sections(row, [written[b - 1] for b in route])
        # The study used revision for editorial versions, not musician approvals.
        row.update(revision=None, status="draft", bpm=row["tempo"]["bpm"])
        row.setdefault("alternative_titles", [])
        for credit in row["credits"]:
            credit.setdefault("source", "edition_catalog")
    return data, by_work


def collection(path: Path, expected: dict | None = None) -> Collection:
    root = path.resolve(strict=True)
    manifest = "release.json" if (root / "release.json").exists() else "manifest.json"
    pin = digest(asset(root, manifest))
    if expected and (pin != expected["sha256"] or manifest != expected["manifest"]):
        raise ValueError("Source manifest changed. Create a new master for a different edition.")
    if manifest == "release.json":
        data, pairs = verify_release(root), {}
    else:
        data, pairs = _piano_edition(root, read_json(root / manifest))
    if data["schema_version"] != "1.1" or len(data["collections"]) != 1 or not data["works"]:
        raise ValueError("Expected one nonempty schema 1.1 collection per source")
    result = Collection(root, manifest, pin, data, pairs)
    identifier(result.id)
    if any(w["collection_id"] != result.id for w in data["works"]):
        raise ValueError("Work refers to a different collection")
    return result


def records(sources: list[Collection]) -> dict[str, dict]:
    """Local numbers and titles can legitimately repeat across collections."""
    if not sources or len({c.id for c in sources}) != len(sources):
        raise ValueError("Expected distinct source collections")
    rows = {}
    for source in sources:
        for row in source.data["works"]:
            key = identifier(row["edition_id"])
            identifier(row["work_id"])
            if key in rows:
                raise ValueError(f"Duplicate edition ID {key}")
            rows[key] = row
    return rows


def initial(row: dict) -> dict:
    state = {k: row["publication"].get(k, "pending") for k in PERMISSIONS}
    if "audio" not in row["publication"] and "recording" in row["publication"]:
        state["audio"] = row["publication"]["recording"]
    if not set(state.values()) <= STATES:
        raise ValueError("Unknown source permission")
    return state


def check_destination(path: Path, sources: list[Collection]) -> None:
    destination = path.resolve()
    if any(destination.is_relative_to(c.root) for c in sources) or any(
        (p / name).is_file() for p in destination.parents for name in ("master.json", "build.json")
    ):
        raise ValueError("Choose a new directory outside sources, master and previous builds")


def apply_printed_credits(sources: list[Collection], credits: dict) -> None:
    """Project sealed piano studies onto durable lead-sheet IDs and reviewed bylines."""
    if not isinstance(credits, dict):
        raise ValueError("Expected printed credits keyed by work ID")
    seen = set()
    for source in sources:
        if not source.pairs:
            continue
        for row in source.data["works"]:
            work = identifier(row["work_id"])
            if work in seen:
                raise ValueError(f"Ambiguous piano work {work}")
            seen.add(work)
            # The source manifest keeps its original IDs. Each paired work
            # has one lead sheet, even across successive study releases.
            row["edition_id"] = f"{work}-lead"
            entry = credits.get(work, {"text": None, "status": "unreviewed"})
            if not isinstance(entry, dict) or entry.keys() != {"text", "status"}:
                raise ValueError(f"Unexpected printed credit fields for {work}")
            text, status = entry["text"], entry["status"]
            if status in ("present", "partial"):
                if not isinstance(text, str) or not text.strip() or text != text.strip():
                    raise ValueError(f"Missing printed name for {work}")
            elif status not in ("absent", "unreviewed") or text is not None:
                raise ValueError(f"Inconsistent printed credit for {work}")
            row.update(printed_credit=text, printed_credit_status=status)
    if credits.keys() - seen:
        raise ValueError("Unknown work in printed credits")


def initialize(master: Path, roots: list[Path]) -> None:
    sources = [collection(p) for p in roots]
    apply_printed_credits(sources, {})
    rows = records(sources)
    check_destination(master, sources)
    with new_directory(master) as stage:
        write_json(
            stage / "master.json",
            {
                "schema": VERSION,
                "sources": [c.descriptor(master.resolve()) for c in sources],
                "printed_credits": {},
            },
        )
        with (stage / "permissions.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for row in rows.values():
                writer.writerow({**{k: row[k] for k in IDENTITY}, **initial(row), "decision": ""})


def read_permissions(path: Path, rows: dict, *, legacy: bool = False) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(LEGACY_COLUMNS if legacy else COLUMNS):
            raise ValueError("Unexpected permission columns")
        for line in reader:
            key = line["edition_id"]
            if key not in rows or key in result or None in line or None in line.values():
                raise ValueError(f"Unknown, malformed or duplicate permission row {key}")
            row = rows[key]
            if any(line[k] != str(row[k]) for k in IDENTITY):
                raise ValueError(f"Permission identity changed for {key}")
            policy = {k: line[k] for k in PERMISSIONS}
            if not set(policy.values()) <= STATES:
                raise ValueError(f"Invalid permission for {key}")
            original = initial(row)
            added = [k for k in policy if policy[k] == "cleared" and original[k] != "cleared"]
            if added and not line["decision"].strip():
                raise ValueError(f"Record the decision for {key} before clearing {added}")
            result[key] = policy
    if rows.keys() != result.keys():
        raise ValueError("Missing permissions for " + ", ".join(rows.keys() - result.keys()))
    return result


def load_master(master: Path) -> tuple[list[Collection], dict]:
    master = master.resolve(strict=True)
    spec = read_json(asset(master, "master.json"))
    if spec["schema"] not in (1, 2, VERSION):
        raise ValueError("Unsupported master format")
    sources = []
    for entry in spec["sources"]:
        source = collection(master / entry["path"], entry)
        if source.descriptor(master) != entry:
            raise ValueError("Master does not match its pinned source")
        sources.append(source)
    legacy = spec["schema"] == 1
    if not legacy:
        apply_printed_credits(sources, spec["printed_credits"])
    policies = read_permissions(asset(master, "permissions.csv"), records(sources), legacy=legacy)
    if spec["schema"] >= 3:
        # Resolve the names-only default once for the plan, private preview and
        # public exporter. Older snapshots require explicit listing clearance.
        for policy in policies.values():
            if policy["listing"] == "pending" and visibility(policy) != "playable":
                policy["listing"] = "cleared"
    return sources, policies


def visibility(policy: dict) -> str:
    if policy["metadata"] == policy["abc"] == "cleared":
        return "playable"
    if policy["listing"] == "cleared":
        return "listed"
    return "private"
