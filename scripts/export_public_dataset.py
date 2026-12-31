"""Build a cleared manuscript and ABC selection locally. Never upload or change access."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score2abc.edition import (
    EDITION_FIELDS,
    asset,
    digest,
    read_json,
    subset,
    verify_release,
    write_json,
)  # noqa: E402
from score2abc.study import new_directory  # noqa: E402
from scripts.check_edition_site import check_site  # noqa: E402
from scripts.export_private_dataset import check_text  # noqa: E402

KINDS = {"abc": ("ABC", ".abc"), "images": ("Images", ".png"), "alignment": ("Alignments", ".json")}
JOINS = {
    "collections": "collection_id title country source_credit",
    "people": "person_id name aliases previous_ids",
    "compositions": "work_id title alternative_titles",
}
FIELDS = """id collection_id work_id edition_id edition_revision title genre composer
composer_certainty country country_scope key metre tonal_center bpm chord_symbols status
approved revision written played seconds decision_count book_url abc_sha256""".split()
CONFIGS = {
    "paired": "data/paired.parquet",
    "metadata": "metadata.parquet",
    "transcriptions": "data/transcriptions.parquet",
    "images": "data/images.parquet",
}
SONGBOOK_CONFIGS = {**CONFIGS, "sections": "data/sections.parquet"}
LISTING_FIELDS = """id edition_id work_id collection_id title alternative_titles genre
composer composer_certainty credits""".split()
CREDIT_FIELDS = {"person_id", "name", "role", "certainty", "source"}


def _label(value):
    """Reject embedded objects, paths and links in names-only fields."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or re.search(r"[/\\\r\n]|https?:|www\.|[0-9a-f]{40,}", value, re.I)
    ):
        raise ValueError("Inspect unsafe listing text")
    return value


def _names(values):
    if not isinstance(values, list):
        raise ValueError("Expected a list of names")
    return [_label(value) for value in values]


def include_listings(public: dict, private: dict) -> None:
    """Add only explicitly cleared listings. Never copy private work or person objects."""
    published = {w["edition_id"] for w in public["works"]}
    collections = {c["collection_id"] for c in public["collections"]}
    pending = []
    seen = set()
    for work in private["works"]:
        key = work["edition_id"]
        if key in seen:
            raise ValueError("Duplicate edition ID")
        seen.add(key)
        if key in published or work["publication"].get("listing") != "cleared":
            continue
        if work["collection_id"] not in collections:
            raise ValueError("A listing requires a public collection")
        row = {field: work[field] for field in LISTING_FIELDS}
        if type(row["id"]) is not int or not isinstance(row["credits"], list):
            raise ValueError("Invalid listing ID or credits")
        for field in set(LISTING_FIELDS) - {"id", "alternative_titles", "credits"}:
            _label(row[field])
        _names(row["alternative_titles"])
        for credit in row["credits"]:
            if not isinstance(credit, dict) or set(credit) != CREDIT_FIELDS:
                raise ValueError("Unexpected listing credit fields")
            for field in ("role", "certainty", "source"):
                if not re.fullmatch("[a-z_]+", _label(credit[field])):
                    raise ValueError("Expected categorical credit fields")
            if credit["person_id"] is None and credit["name"] is None:
                if credit["role"] != "unresolved":
                    raise ValueError("Missing named contributor")
            else:
                _label(credit["person_id"])
                _label(credit["name"])
        pending.append(row)
    ids = {
        c["person_id"]
        for w in public["works"] + pending
        for c in w["credits"]
        if c["person_id"] is not None
    }
    people = [
        dict(person_id=_label(p["person_id"]), name=_label(p["name"]), aliases=_names(p["aliases"]))
        for p in private["people"]
        if p["person_id"] in ids
    ]
    if {p["person_id"] for p in people} != ids or len(people) != len(ids):
        raise ValueError("Missing or duplicate credited person")
    public.update(pending_works=pending, people=people)


def copy_selection(source: Path, dest: Path) -> dict:
    """Use the checked download and its offsets. Leave site adapters in the temporary tree."""
    from PIL import Image

    catalog = read_json(source / "catalog.json")
    if catalog["scope"] != "cleared_selection":
        raise ValueError("A preview cannot become a public dataset")
    for table, keys in JOINS.items():
        catalog[table] = [{k: r[k] for k in keys.split() if k in r} for r in catalog[table]]
    for r in catalog["works"]:
        del r["notes"]
        hashes = r.pop("hashes")
        r["hashes"] = {}
        for key, (folder, suffix) in KINDS.items():
            names = []
            for name in r[key] if key == "images" else [r[key]]:
                original = asset(source, name)
                if original.suffix != suffix or original.name.startswith(".") or "\\" in name:
                    raise ValueError(f"Invalid {key} filename")
                relative = f"{folder}/{original.name}"
                path = dest / relative
                path.parent.mkdir(exist_ok=True)
                if path.exists():
                    raise ValueError(f"Duplicate public path {relative}")
                shutil.copyfile(original, path)
                if digest(path) != hashes[name]:
                    raise ValueError(f"Changed selection file {name}")
                if key == "images":
                    with Image.open(path) as image:
                        if image.format != "PNG" or set(image.info) - {"dpi"}:
                            raise ValueError(f"Inspect image metadata for {relative}")
                        image.verify()
                names.append(relative)
                r["hashes"][relative] = hashes[name]
            r[key] = names if key == "images" else names[0]
        if not r["images"] or r["hashes"][r["abc"]] != r["abc_sha256"]:
            raise ValueError("Unpaired image or mismatched public ABC")
    write_json(dest / "catalog.json", catalog)
    return catalog


def write_tables(root: Path, catalog: dict) -> dict[str, int]:
    """One row per edition for text, per page for images and per indexed section for navigation."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    configs = SONGBOOK_CONFIGS if catalog.get("songbook_version") else CONFIGS
    rows = {name: [] for name in configs}
    optional = [k for k in EDITION_FIELDS if any(k in r for r in catalog["works"])]
    if catalog.get("songbook_version"):
        optional += [
            "source_release",
            "source_kind",
            "chord_origin",
            "arrangement",
            "source_title",
            "source_date",
            "source_record",
            "issue",
            "written_source_bars",
        ]
        # Preserve the printed source credit and chord provenance in every
        # view, including downloads made without the JSON catalog.
        optional += [
            k
            for k in (
                "source_repository",
                "source_page",
                "printed_chords",
                "printed_credit",
                "printed_credit_status",
                "source_instrumentation",
                "completeness",
                "chord_timing",
            )
            if any(k in r for r in catalog["works"])
        ]
        optional += [
            k for k in ("piano", "audio", "download") if any(k in r for r in catalog["works"])
        ]
    for r in catalog["works"]:
        common = {k: r[k] for k in FIELDS}
        common.update({k: r.get(k) for k in optional})
        common.update(
            release_version=catalog["release_version"],
            tempo_source=r["tempo"]["source"],
            beat_unit=r["tempo"]["beat_unit"],
            composer_ids=[c["person_id"] for c in r["credits"] if c.get("role") == "composer"],
            abc_path=r["abc"],
            alignment_path=r.get("alignment"),
            image_paths=r.get("images", []),
            route=r["route"],
        )
        rows["metadata"].append(common)
        sections = r.get("sections", []) if "sections" in rows else []
        for section in sections:
            rows["sections"].append(
                {
                    **{
                        key: common[key]
                        for key in (
                            "collection_id",
                            "work_id",
                            "edition_id",
                            "release_version",
                            "title",
                        )
                    },
                    **section,
                }
            )
        text = {**common, "abc": (root / r["abc"]).read_text("utf-8")}
        rows["transcriptions"].append(text)
        alignment = (root / r["alignment"]).read_text("utf-8") if r.get("alignment") else None
        for page, name in enumerate(r.get("images", []), 1):
            image = dict(
                page=page,
                image_path=name,
                image_sha256=r["hashes"][name],
                image={"bytes": (root / name).read_bytes(), "path": Path(name).name},
            )
            rows["images"].append({**common, **image})
            rows["paired"].append({**text, **image, "alignment_json": alignment})

    (root / "data").mkdir()
    for config, name in configs.items():
        if not rows[config]:
            continue
        table = pa.Table.from_pylist(rows[config])
        if "image" in table.column_names:
            # HF Datasets infers the ordinary columns from Arrow and decodes this one as PIL.
            info = {"info": {"features": {"image": {"_type": "Image"}}}}
            table = table.replace_schema_metadata({b"huggingface": json.dumps(info).encode()})
        pq.write_table(table, root / name, compression="zstd")
        if pq.read_table(root / name).to_pylist() != rows[config]:
            raise ValueError(f"Changed Parquet content in {name}")
    return {k: len(v) for k, v in rows.items() if v}


def inventory(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Unexpected dataset symlink")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if path.suffix in {".abc", ".md", ".json"}:
                check_text(name, path.read_text("utf-8"))
            files[name] = digest(path)
    return files


def prepare(
    edition: Path,
    selection: Path,
    docs: Path,
    output: Path,
    website: Path,
    *,
    verify_only: bool = False,
    include_pending: bool = False,
) -> dict:
    """Require an exact per-work selection and separately reviewed card and rights terms."""
    edition = edition.resolve(strict=True)
    kinds = read_json(selection)
    if (
        not isinstance(kinds, dict)
        or not kinds
        or any(
            not isinstance(v, list) or len(v) != len(KINDS) or not all(kind in v for kind in KINDS)
            for v in kinds.values()
        )
    ):
        raise ValueError("Select exactly abc, images and alignment for each edition ID")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "selection"
        subset(edition / "library", kinds, source, preview=False)
        with new_directory(Path(tmp) / "expected" if verify_only else output) as stage:
            catalog = copy_selection(source, stage)
            if include_pending:
                include_listings(catalog, verify_release(edition))
                write_json(stage / "catalog.json", catalog)
            for name in ("README.md", "LICENSE.md"):
                shutil.copyfile(asset(docs, name), stage / name)
            write_tables(stage, catalog)
            files = inventory(stage)
            expected = {k for r in catalog["works"] for k in r["hashes"]}
            if files.keys() != expected | set(CONFIGS.values()) | {
                "catalog.json",
                "README.md",
                "LICENSE.md",
            }:
                raise ValueError("Unexpected export contents")
            (stage / "SHA256SUMS").write_text(
                "".join(f"{sha}  {name}\n" for name, sha in files.items()), encoding="utf-8"
            )
            files["SHA256SUMS"] = digest(stage / "SHA256SUMS")
            root = output if verify_only else stage
            if root.is_symlink() or inventory(root) != files:
                raise ValueError("The dataset does not match the cleared selection")
            site = check_site(root, website, reference=edition / "library")
            return {"release": catalog["release_version"], "site": site, "sha256": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("edition", "selection", "docs", "output", "website"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument(
        "--include-pending", action="store_true", help="Include explicitly cleared name listings"
    )
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
