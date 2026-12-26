"""Prepare or verify a private Hub dataset from a sealed edition. No upload or login."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score2abc.assembly import _table_rows  # noqa: E402
from score2abc.edition import (  # noqa: E402
    EDITION_FIELDS,
    asset,
    digest,
    file_list,
    read_json,
    verify_release,
    write_json,
)
from score2abc.study import new_directory  # noqa: E402
from scripts.check_edition_site import audit  # noqa: E402

# An allowlist keeps future desk fields and assets out until explicitly selected.
TABLE = """collection_id work_id edition_id edition_revision title genre composer
composer_certainty country country_scope key metre tonal_center bpm chord_symbols status
approved revision written played book_url book_pages route abc images events canonical
alignment download abc_sha256 source_sha256""".split()
EXTRA = """id author seconds pages partial_bars slug description instrumentation credits
tonal_note book_page links bar_exceptions meter_errors partial_joins key_signatures metres
tempo counts has_simultaneous_pitches source_pages manuscript_pages source_credit publication
decision_count""".split() + list(EDITION_FIELDS)
JOINS = {
    "collections": (
        "collection_id title country source_collection_id source_volume_sha256 source_credit"
    ),
    "people": "person_id name aliases identity previous_ids",
    "compositions": "work_id title alternative_titles",
}
FILES = {
    "abc": ("ABC", ".abc"),
    "download": ("Downloads", ".abc"),
    "canonical": ("Events", "/canonical.json"),
    "events": ("Events", "/events.json"),
    "alignment": ("Alignments", ".json"),
    "images": ("Images", ".png"),
}
PRIVATE = re.compile(
    r"/(?:Users|home|private|tmp|var/folders)/|[A-Z]:[\\/]Users[\\/]|file://|"
    r"(?:^|[\s\"'])(?:\.\./|~/|out/collection/)|localhost\b|127\.0\.0\.1|"
    r"\b(?:hf_|sk-)[\w-]{16,}|[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    re.I | re.M,
)


def projection(source: dict, catalog_hash: str) -> dict:
    data = {k: source[k] for k in ("edition", "release_version", "schema_version", "as_of")}
    data.update(scope="private_dataset", source_catalog_sha256=catalog_hash, works=[])
    for table, fields in JOINS.items():
        data[table] = [{k: r[k] for k in fields.split() if k in r} for r in source[table]]
    for original in source["works"]:
        row = {k: original[k] for k in TABLE + EXTRA if k in original}
        row["hashes"] = {}
        for key, (directory, ending) in FILES.items():
            for name in file_list(row, key):
                parts = name.split("/")
                if (
                    parts[0] != directory
                    or len(parts) != (3 if directory == "Events" else 2)
                    or any(not p or p.startswith(".") or "\\" in p for p in parts)
                    or not name.endswith(ending)
                ):
                    raise ValueError(f"Unexpected private dataset path for {key}")
                row["hashes"][name] = original["hashes"][name]
        data["works"].append(row)
    return data


def card(data: dict, repo_id: str) -> str:
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo_id, re.ASCII):
        raise ValueError("Expected a repository ID such as owner/dataset")
    works = data["works"]
    approved = sum(w["approved"] for w in works)
    listing_note = ""
    if any("listing" in w.get("publication", {}) for w in works):
        listing_note = (
            "\n\nEl permiso para anunciar una obra por su nombre no autoriza a publicar su música."
            "\n\nA cleared `publication.listing` allows only a short catalog entry with names and "
            "credits. Each score and image needs separate permission. The public selection is "
            "generated separately from the same private edition."
        )
    template = Path(__file__).with_name("private_dataset_card.md").read_text("utf-8")
    return Template(template).substitute(
        title=" · ".join(c["title"] for c in data["collections"]),
        version=data["release_version"],
        schema=data["schema_version"],
        works=len(works),
        approved=approved,
        drafts=len(works) - approved,
        listing_note=listing_note,
        pages=sum(len(w["images"]) for w in works),
        repo_id=repo_id,
    )


def check_text(name: str, text: str):
    if PRIVATE.search(text):
        raise ValueError(f"Inspect possible local or sensitive content in {name}")


def verify_files(root: Path, data: dict, readme: str, credit_hash: str) -> dict:
    """Require an exact upload tree. Treat local receipts and client caches as external."""
    import pyarrow.parquet as pq

    expected = {n: h for w in data["works"] for n, h in w["hashes"].items()}
    expected["Credits.md"] = credit_hash
    names = set(expected) | {"catalog.json", "metadata.parquet", "README.md"}
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or (not path.is_dir() and name not in names):
            raise ValueError(f"Unexpected dataset entry: {name}")
    for name, sha in expected.items():
        if digest(asset(root, name)) != sha:
            raise ValueError(f"Changed dataset file: {name}")
    if read_json(asset(root, "catalog.json")) != data:
        raise ValueError("Unexpected catalog content")
    if asset(root, "README.md").read_text("utf-8") != readme:
        raise ValueError("Unexpected dataset card")
    rows = list(_table_rows(data, TABLE))
    if pq.read_table(asset(root, "metadata.parquet")).to_pylist() != rows:
        raise ValueError("Unexpected Parquet content")
    for name in names:
        if name.endswith((".md", ".abc", ".json")):
            check_text(name, (root / name).read_text("utf-8"))
    return {name: digest(root / name) for name in sorted(names)}


def prepare(edition: Path, output: Path, repo_id: str, website: Path, *, verify_only=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    edition = edition.resolve(strict=True)
    source = verify_release(edition)
    library = edition / "library"
    pins = read_json(edition / "release.json")["sha256"]
    data = projection(source, pins["library/catalog.json"])
    readme = card(data, repo_id)

    def check(root):
        hashes = verify_files(root, data, readme, pins["library/Credits.md"])
        playback, result = audit(root, website)
        baseline = read_json(edition / "checks/playback.json")
        for row in baseline["results"]:
            # The source seal verifies this pin. The private export omits the file.
            del row["inputs"]["notes"]
        if playback != baseline:
            raise ValueError("Dataset playback differs from the sealed report")
        return {"release": data["release_version"], "site": result, "sha256": hashes}

    if verify_only:
        return check(output.resolve(strict=True))
    with new_directory(output) as stage:
        for row in data["works"]:
            for name in row["hashes"]:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(asset(library, name), target)
        shutil.copyfile(asset(library, "Credits.md"), stage / "Credits.md")
        write_json(stage / "catalog.json", data)
        (stage / "README.md").write_text(readme, encoding="utf-8")
        rows = list(_table_rows(data, TABLE))
        pq.write_table(pa.Table.from_pylist(rows), stage / "metadata.parquet")
        return check(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("website", type=Path)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--verify-only", action="store_true", help="Inspect an existing copy")
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
