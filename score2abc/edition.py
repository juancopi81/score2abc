"""Portable performing editions. Publication permission is separate from approval."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path

from .score_eval_abc import normalize_abc

SCHEMA = "1.1"
# Optional fields added in 1.1.4. Keep older catalogs reproducible and never
# infer how a review was performed from the musician's approval flag.
REVIEW_FIELDS = ("review_release", "visual_reviewer", "listening_reviewer", "listening_scope")
EDITION_FIELDS = ("alternative_titles", *REVIEW_FIELDS)
# Only structured editorial decisions can be selected. Keep raw notes private.
ASSETS = (
    "abc",
    "score",
    "scan",
    "images",
    "audio",
    "canonical",
    "events",
    "alignment",
    "editorial",
)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_bytes())


def asset(library: Path, name: str) -> Path:
    relative = Path(name)
    path = library / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or path.resolve() != library.resolve() / relative
        or not path.is_file()
    ):
        raise ValueError(f"Missing or unsafe edition file: {name}")
    return path


def file_list(row: dict, kind: str) -> list[str]:
    return row[kind] if kind == "images" else [row[kind]]


def _validate_titles(record: dict) -> None:
    titles = record.get("alternative_titles", [])
    if not isinstance(titles, list) or any(
        not isinstance(title, str) or not title.strip() or title != title.strip()
        for title in titles
    ):
        raise ValueError("Invalid alternative titles")
    folded = {title.casefold() for title in titles}
    if len(folded) != len(titles) or record.get("title", "").strip().casefold() in folded:
        raise ValueError("Duplicate alternative title")


def _validate_review(row: dict) -> None:
    release, visual, listener, scope = (row.get(k) for k in REVIEW_FIELDS)
    if all(v is None for v in (release, visual, listener, scope)):
        return
    if (
        not isinstance(release, str)
        or not re.fullmatch(r"\d+\.\d+\.\d+", release)
        or visual not in (None, "ai", "human")
        or listener not in (None, "ai", "human")
        or (visual is None and listener is None)
        or (listener is None) != (scope is None)
        or scope not in (None, "full_route_with_and_without_written_chords", "excerpts")
    ):
        raise ValueError("Invalid review provenance")


def music_fields(abc: str, canonical: dict, performance: dict, tempo_source: str) -> dict:
    """Preserve ABC declarations and distinguish them from the effective opening pulse."""
    locations = sorted((int(index), bar) for index, bar in performance["locations"].items())
    signatures, marks, metres = [], [], []
    for match in re.finditer(r"(?:^|\[)([KQ]):[ \t]*([^\]\n%]+)", abc, re.M):
        field, value = match.groups()
        value = value.strip()
        # abc2svg indexes JavaScript strings in UTF-16 code units.
        pos = len(abc[: match.start()].encode("utf-16-le")) // 2
        bar = next((n for index, n in locations if index >= pos), None)
        if bar is None:
            raise ValueError("Musical direction has no following note or rest")
        item = {"bar": bar, "abc_offset": pos, "raw": value}
        if field == "K":
            key = value.split()[0]
            if key.startswith("clef="):
                continue
            key = re.sub(r"min$", "m", key)
            if not signatures or signatures[-1]["key"] != key:
                signatures.append({**item, "key": key})
        else:
            numeric = re.search(r"(\d+/\d+)\s*=\s*(\d+)", value)
            marks.append(
                {
                    **item,
                    "beat_unit": numeric[1] if numeric else None,
                    "bpm": int(numeric[2]) if numeric else None,
                    "source": tempo_source if numeric else "text",
                }
            )
    if not any(m["bpm"] for m in marks):
        tempo_source = "playback_default"
    for measure in canonical["measures"]:
        meter = measure["meter"]
        name = f"{meter['numerator']}/{meter['denominator']}"
        if not metres or metres[-1]["metre"] != name:
            metres.append({"bar": measure["number"], "metre": name})
    return {
        "key": signatures[0]["key"],
        "key_signatures": signatures,
        "metre": metres[0]["metre"],
        "metres": metres,
        "tempo": {
            "bpm": performance["bpm"],
            "beat_unit": "1/4",
            "source": tempo_source,
            "marks": marks,
        },
        "route": canonical["route"],
        "counts": canonical["counts"],
    }


def editorial_decisions(notes: dict) -> list[dict]:
    """A/B order was randomized. Use the version tag, never the first choice."""
    decisions = []
    for choice in notes["decisions"]:
        options = choice["comparison"]
        (adopted,) = [o["name"] for o in options if o["version"] == "proposal"]
        decisions.append(
            {
                "id": choice["id"],
                "bar": choice["bar"],
                "title": choice["title"],
                "adopted": adopted,
                "alternatives": [o["name"] for o in options if o["version"] != "proposal"],
                "confidence": choice["confidence"].split()[0].lower(),
                "confidence_detail": choice["confidence"],
                "evidence": choice["source"],
                "reason": choice["musical_reason"],
                "cue_seconds": choice["cue_seconds"],
                "priority": choice["priority"],
            }
        )
    return decisions


def download_abc(abc: str) -> str:
    """Remove private notes and source comments while retaining P, Q and music directives."""
    return "".join(
        (
            line.replace(
                "%%text Cifrado editorial. Uso privado.", "%%text Cifrado editorial. Tinta y Aire."
            )
            if line.rstrip() == "%%text Cifrado editorial. Uso privado."
            else line
        )
        for line in abc.splitlines(keepends=True)
        if not re.match(r"^\s*(?:%(?!%)|[NS]:)", line)
    )


def align_grace_chords(canonical: dict, played: dict) -> None:
    """Reproduce the piano studies' written chord clock without moving note attacks.

    abc2svg places a symbol on the principal attack after its grace group.
    Accept only that specific displacement, including the previous chord's
    end. The caller still compares the full result against the saved events.
    """
    bpm = played["bpm"]
    quarter = canonical["ticks_per_quarter"]
    edges = []
    for visit in played["visits"]:
        measure = canonical["measures"][visit["measure"] - 1]
        for chord in measure["chords"]:
            tick = chord["onset_ticks"]
            time = visit["time"] + float(Fraction(tick * 2, quarter)) * 30 / bpm
            edges.append((chord["symbol"], time, measure, tick))

    def align(before, position):
        if position == len(edges):
            if abs(before - played["dur"]) >= 0.001:
                raise ValueError("Unexpected last chord end")
            return before
        _, time, measure, tick = edges[position]
        if abs(before - time) < 0.001:
            return before
        attacks = [n for n in played["melody"] if time - 0.00025 <= n["time"] <= before + 0.00025]
        if (
            before > time
            and any(abs(n["time"] - time) < 0.00025 for n in attacks)
            and any(
                note["onset_ticks"] == tick
                and abs(before - time - note["duration_ticks"] * 20 / (quarter * bpm)) < 0.00025
                and any(
                    a["midi"] == note["pitch_midi"] and abs(a["time"] - before) < 0.00025
                    for a in attacks
                )
                for note in measure["notes"]
            )
        ):
            return time
        raise ValueError("Chord edge does not match a delayed grace-group attack")

    sounding = (i for i, edge in enumerate(edges) if edge[0] != "N.C.")
    for event, i in zip(played["chords"], sounding, strict=True):
        if edges[i][0] != event["symbol"]:
            raise ValueError("Unexpected chord symbol")
        start = event["start"]
        end = start + event["duration"]
        left, right = align(start, i), align(end, i + 1)
        if right <= left:
            raise ValueError("Invalid written chord duration")
        if (left, right) != (start, end):
            event.update(start=left, duration=right - left)


def check_download(abc: str, canonical: dict, performance: dict, *, chord_timing=None) -> str:
    """Reparse the standalone file and compare music, including ties and tempo."""
    clean = download_abc(abc)
    check_performance(clean, canonical, performance, chord_timing=chord_timing)
    return clean


def check_performance(text: str, canonical: dict, performance: dict, *, chord_timing=None) -> None:
    """Compare notation and performed events after a header or offset change."""
    parsed = normalize_abc(text, include_performance=True)
    played = parsed.pop("performance", None)
    if not played or played["errors"] or played["warnings"] or parsed != canonical:
        raise ValueError("Download changes written music or play order")
    if chord_timing == "written_at_graces":
        align_grace_chords(parsed, played)
    elif chord_timing is not None:
        raise ValueError("Unknown chord timing convention")

    def musical(items):
        return [{k: v for k, v in item.items() if k != "index"} for item in items]

    for field in ("visits", "melody", "chords"):
        if musical(played[field]) != musical(performance[field]):
            raise ValueError(f"Download changes performed {field}")
    if (played["bpm"], played["dur"]) != (performance["bpm"], performance["dur"]):
        raise ValueError("Download changes tempo or length")


def validate_catalog(library: Path) -> dict:
    """Check joins, edition identity, paths, audio timeline and approval provenance."""
    library = library.resolve()
    catalog = read_json(asset(library, "catalog.json"))
    if catalog["schema_version"] != SCHEMA or not catalog["works"]:
        raise ValueError("Empty or unsupported library")

    def identities(table: str, key: str) -> set:
        ids = {r[key] for r in catalog[table]}
        if len(ids) != len(catalog[table]) or not all(ids):
            raise ValueError(f"Invalid or duplicate {key}")
        return ids

    collections = identities("collections", "collection_id")
    people = identities("people", "person_id")
    # A retired ID can point to just one current person. Credits must still
    # join directly against the active table, including in selected exports.
    reserved = people.copy()
    for person in catalog["people"]:
        previous = person.get("previous_ids", [])
        if not isinstance(previous, list):
            raise ValueError("Invalid previous_ids")
        for old in previous:
            if not isinstance(old, str) or not old.strip() or old in reserved:
                raise ValueError("Invalid or conflicting previous person ID")
            reserved.add(old)
    works = identities("compositions", "work_id")
    for composition in catalog["compositions"]:
        _validate_titles(composition)
    identities("works", "edition_id")
    for row in catalog["works"]:
        _validate_titles(row)
        _validate_review(row)
        if row["collection_id"] not in collections or row["work_id"] not in works:
            raise ValueError("Unresolved collection or work")
        if any(c["person_id"] not in people for c in row["credits"] if c["person_id"]):
            raise ValueError("Unresolved contributor")
        for link in row["links"]:
            if "reader_label" in link:
                label = link["reader_label"]
                if not isinstance(label, dict) or not all(
                    isinstance(label.get(lang), str) and label[lang].strip()
                    for lang in ("es", "en")
                ):
                    raise ValueError(f"Incomplete bilingual link for {row['edition_id']}")
        if (
            row["approved"] != (row["revision"] is not None)
            or row["status"] != ("approved" if row["approved"] else "draft")
            or type(row["edition_revision"]) is not int
            or row["edition_revision"] < 1
        ):
            raise ValueError("Inconsistent approval history")
        if len(row["images"]) != row["pages"]:
            raise ValueError("Missing manuscript image")
        names = set()
        for field in (*ASSETS, "download", "notes"):
            for name in file_list(row, field):
                names.add(name)
                if digest(asset(library, name)) != row["hashes"][name]:
                    raise ValueError(f"Changed asset: {name}")
        if names != row["hashes"].keys():
            raise ValueError("Unexpected file in work inventory")
        for field, pin in (
            ("abc", "abc"),
            ("score", "score"),
            ("scan", "source"),
            ("audio", "audio"),
        ):
            if row["hashes"][row[field]] != row[pin + "_sha256"]:
                raise ValueError(f"Inconsistent {pin} hash")
        canon, perf, mapping = (
            read_json(library / row[f]) for f in ("canonical", "events", "alignment")
        )
        editorial = read_json(library / row["editorial"])
        route = row["route"]
        visits = perf["visits"]
        times = [v["time"] for v in visits]
        if not (
            canon["valid"]
            and canon["route_status"] == "resolved"
            and mapping["edition_id"] == row["edition_id"] == editorial["edition_id"]
            and len(editorial["decisions"]) == row["decision_count"]
            and [a["written_bar"] for a in mapping["bars"]] == list(range(1, row["written"] + 1))
            and row["written"] == len(canon["measures"]) == len(mapping["bars"])
            and row["played"] == len(route) == len(visits)
            and all(type(n) is int and 1 <= n <= row["written"] for n in route)
            and route == canon["route"] == [v["measure"] for v in visits]
            and route == read_json(library / row["notes"])["route"]
            and row["tempo"]["bpm"] == row["bpm"] == perf["bpm"] > 0
            and row["partial_bars"] == [b["bar"] for b in row["bar_exceptions"]]
            and row["partial_bars"]
            == [
                m["number"] for m in canon["measures"] if m["duration_ticks"] != m["expected_ticks"]
            ]
            and row["counts"] == canon["counts"]
            and not (perf["errors"] or perf["warnings"] or row["meter_errors"])
            and times
            and times[0] == 0
            and times[-1] < perf["dur"]
            and all(b > a for a, b in zip(times, times[1:], strict=False))
        ):
            raise ValueError(f"Inconsistent musical data for {row['edition_id']}")
        for event in perf["melody"]:
            visit = bisect_right(times, event["time"] + 1e-6) - 1
            if (
                visit < 0
                or event["bar"] != route[visit]
                or not 0 < event["midi"] <= 127
                or event["duration"] <= 0
                or event["time"] + event["duration"] > perf["dur"] + 1e-6
            ):
                raise ValueError(f"Invalid melody event for {row['edition_id']}")
    return catalog


def verify_release(root: Path) -> dict:
    """A completed release pins its library, validation reports and review files."""
    manifest = read_json(asset(root, "release.json"))
    return _verify_manifest(root, manifest)


def seal(root: Path) -> None:
    """Create an immutable inventory after the build and its checks, without promotion."""
    root = root.resolve(strict=True)
    output = root / "release.json"
    if output.exists() or output.is_symlink() or root.name == "latest":
        raise ValueError("Choose an unsealed edition directory")
    pins = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in release: {path.name}")
        if path.is_file() and path.name != ".DS_Store" and "__pycache__" not in path.parts:
            pins[path.relative_to(root).as_posix()] = digest(path)
    manifest = {"edition": root.name, "status": "complete", "sha256": pins}
    _verify_manifest(root, manifest)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def _verify_manifest(root: Path, manifest: dict) -> dict:
    if manifest["status"] != "complete" or manifest["edition"] != root.resolve().name:
        raise ValueError("Unfinished edition or wrong directory")
    pins = manifest["sha256"]
    required = {
        "library/catalog.json",
        "library/index.html",
        "library/metadata.parquet",
        "checks/playback.json",
        "checks/final.json",
    }
    if not required <= pins.keys():
        raise ValueError("Incomplete release inventory")
    for path in (root / "library").rglob("*"):
        if path.is_symlink() or (
            path.is_file()
            and path.name != ".DS_Store"
            and path.relative_to(root).as_posix() not in pins
        ):
            raise ValueError(f"Unexpected library file: {path.name}")
    for name, expected in pins.items():
        if digest(asset(root, name)) != expected:
            raise ValueError(f"Changed release file: {name}")
    catalog = validate_catalog(root / "library")
    if catalog["edition"] != manifest["edition"]:
        raise ValueError("Wrong edition in catalog")
    final = read_json(root / "checks/final.json")
    if (
        final["status"] != "pass"
        or final["catalog_sha256"] != pins["library/catalog.json"]
        or final["works"] != len(catalog["works"])
    ):
        raise ValueError("Final checks do not match the catalog")
    checked = read_json(root / "checks/playback.json")["results"]
    reports = {r["edition_id"]: r for r in checked}
    if len(checked) != len(catalog["works"]) or len(reports) != len(checked):
        raise ValueError("Missing independent playback checks")
    for row in catalog["works"]:
        if any(pins.get(f"library/{k}") != v for k, v in row["hashes"].items()):
            raise ValueError("Release inventory does not match work")
        check = reports.get(row["edition_id"])
        if (
            not check
            or check["written"] != row["counts"]["noteheads"]
            or check["visits"] != row["played"]
            or check["attacks"] != len(read_json(root / "library" / row["events"])["melody"])
            or check["inputs"]
            != {
                k: row["hashes"][row[k]]
                for k in ("abc", "canonical", "events", "notes", "download")
            }
        ):
            raise ValueError(f"Stale playback check for {row['edition_id']}")
    return catalog


def activate(root: Path) -> None:
    """Swap a relative symlink only after a complete independent validation."""
    root = root.resolve(strict=True)
    catalog = verify_release(root)
    latest = root.parent / "latest"
    if latest.is_symlink():
        if latest.resolve() == root:
            return
        if latest.resolve() != root.parent / catalog["predecessor"]:
            raise ValueError("Another release is current, check predecessor")
    elif latest.exists():
        raise ValueError("latest is not a release link")
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        pending = Path(tmp) / "latest"
        pending.symlink_to(root.name, target_is_directory=True)
        os.replace(pending, latest)


def subset(library: Path, selection: dict[str, list[str]], output: Path, *, preview: bool) -> None:
    """Create an exact, local subset. Every edition and asset must be named."""

    def without_offsets(items):
        return [{k: v for k, v in item.items() if k != "abc_offset"} for item in items]

    library = library.resolve(strict=True)
    if library.name != "library":
        raise ValueError("Select the verified library directory")
    catalog = verify_release(library.parent)
    rows = {r["edition_id"]: r for r in catalog["works"]}
    if not isinstance(selection, dict) or not selection or not selection.keys() <= rows.keys():
        raise ValueError("Specify known edition IDs")
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(library.parent):
        raise ValueError("Choose a new path outside the edition")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "library"
        dest.mkdir()
        records = []
        for key, kinds in sorted(selection.items()):
            row = rows[key]
            if (
                not isinstance(kinds, list)
                or not kinds
                or not all(isinstance(k, str) for k in kinds)
                or len(kinds) != len(set(kinds))
                or not set(kinds) <= set(ASSETS)
            ):
                raise ValueError("Select distinct, supported assets")
            policy = row["publication"]
            if not preview and (
                policy["metadata"] != "cleared" or any(policy[k] != "cleared" for k in kinds)
            ):
                raise ValueError(f"Uncleared release selection for {key}")
            record = {
                k: row[k]
                for k in (
                    "id",
                    "collection_id",
                    "work_id",
                    "edition_id",
                    "edition_revision",
                    "title",
                    "composer",
                    "composer_certainty",
                    "credits",
                    "author",
                    "genre",
                    "country",
                    "country_scope",
                    "work_country",
                    "key",
                    "metre",
                    "metres",
                    "tonal_center",
                    "tonal_note",
                    "status",
                    "approved",
                    "revision",
                    "book_url",
                    "book_pages",
                    "book_page",
                    "links",
                    "bpm",
                    "written",
                    "played",
                    "seconds",
                    "slug",
                    "partial_bars",
                    "bar_exceptions",
                    "partial_joins",
                    "meter_errors",
                    "route",
                    "counts",
                    "decision_count",
                    "chord_symbols",
                    "has_simultaneous_pitches",
                    "instrumentation",
                )
            }
            record["publication"] = {k: policy[k] for k in ("metadata", *kinds)}
            record.update({k: row[k] for k in EDITION_FIELDS if k in row})
            if "source_credit" in row:
                record["source_credit"] = row["source_credit"]
            # A clean download has different source offsets. Rebind every event
            # index to that exact file even in a standalone events-only export.
            if "events" in kinds or "abc" in kinds:
                abc = (library / row["download"]).read_text(encoding="utf-8")
                parsed = normalize_abc(abc, include_performance=True)
                perf = parsed.pop("performance", None)
                if not perf or parsed != read_json(library / row["canonical"]):
                    raise ValueError("Standalone events failed to reparse")
                fields = music_fields(abc, parsed, perf, row["tempo"]["source"])
                record["key_signatures"] = fields["key_signatures"]
                record["tempo"] = {**row["tempo"], **fields["tempo"]}
                if "events" in kinds:
                    write_json(dest / row["events"], perf)
            else:
                record["key_signatures"] = without_offsets(row["key_signatures"])
                record["tempo"] = {**row["tempo"], "marks": without_offsets(row["tempo"]["marks"])}
            hashes = {}
            for kind in sorted(kinds):
                names = file_list(row, "download" if kind == "abc" else kind)
                record[kind] = names if kind == "images" else names[0]
                for name in names:
                    target = dest / name
                    if kind != "events":
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(asset(library, name), target)
                    hashes[name] = digest(target)
            if "abc" in kinds:
                record["abc_sha256"] = hashes[record["abc"]]
                # Minimal adapter for the current site's route and book reader.
                name = f"Notes/{len(records)+1:04}.json"
                record["notes"] = name
                write_json(
                    dest / name,
                    dict(
                        route=row["route"],
                        bpm=row["tempo"]["bpm"],
                        book_url=row["book_url"],
                        book_page=row["book_page"],
                    ),
                )
                hashes[name] = digest(dest / name)
            record["hashes"] = hashes
            records.append(record)
        result = {k: catalog[k] for k in ("schema_version", "edition", "release_version")}
        result.update(scope="private_preview" if preview else "cleared_selection", works=records)
        for table, field in (
            ("collections", "collection_id"),
            ("compositions", "work_id"),
            ("people", "person_id"),
        ):
            ids = (
                {c[field] for r in records for c in r["credits"]}
                if table == "people"
                else {r[field] for r in records}
            )
            result[table] = [x for x in catalog[table] if x[field] in ids]
        write_json(dest / "catalog.json", result)
        dest.rename(output)
