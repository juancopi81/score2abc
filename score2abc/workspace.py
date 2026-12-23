"""Prepare new review workspaces. A released edition is an immutable input."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from .edition import digest, verify_release, write_json
from .manifest import load_metadata_csv, write_manifest_jsonl
from .render import create_system_crops, render_pdf_to_images
from .schemas import WorkItem, WorkMetadata
from .study import new_directory
from .utils import get_logger


def _entry(root: Path, slug: str, pdf: Path, metadata: WorkMetadata) -> WorkItem:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", slug):
        raise ValueError(f"Unsafe review slug: {slug}")
    work = root / slug
    work.mkdir()
    shutil.copyfile(pdf, work / "source.pdf")
    write_json(work / "metadata.json", metadata.model_dump(mode="json"))
    return WorkItem(slug=slug, pdf_path=work / "source.pdf", metadata=metadata)


def ingest(input_dir: Path, metadata: Path, output: Path, *, render: bool = False):
    items = load_metadata_csv(metadata, input_dir)
    if not items:
        raise ValueError("Empty inventory")
    logger = get_logger("score2abc.ingest")
    with new_directory(output) as root:
        works = []
        for item in items:
            work = _entry(root, item.slug, item.pdf_path, item.metadata)
            if render:
                folder = root / work.slug
                pages = render_pdf_to_images(work.pdf_path, folder / "pages", 300, logger)
                if not pages:
                    raise ValueError(f"Could not render {item.slug}")
                create_system_crops(pages, folder / "systems", logger)
            works.append(work)
        write_manifest_jsonl(works, root / "manifest.jsonl")
    return len(works)


def edition_desk(edition: Path, output: Path, selected: list[str] | None = None):
    """Start independent proposals. Never invent a save, history or approval."""
    edition = edition.resolve(strict=True)
    data = verify_release(edition)
    library = edition / "library"
    rows = {w["edition_id"]: w for w in data["works"]}
    if selected is not None and (
        not selected or set(selected) - rows.keys() or len(selected) != len(set(selected))
    ):
        raise ValueError("Specify unique known edition IDs")
    works = []
    with new_directory(output) as root:
        for key in selected or rows:
            w = rows[key]
            slug = w["slug"]
            meta = WorkMetadata(
                title=w["title"],
                composer=w["composer"] or "",
                rhythm=w["genre"],
                time_signature=w["metre"],
                key_hint=w["key"],
            )
            works.append(_entry(root, slug, library / w["scan"], meta))
            folder = root / slug
            (folder / "pages").mkdir()
            for i, img in enumerate(w["images"], start=1):
                shutil.copyfile(library / img, folder / "pages" / f"page_{i:03d}.png")
            for k, name in (
                ("abc", "base.abc"),
                ("editorial", "decisions.json"),
                ("alignment", "alignment.json"),
            ):
                shutil.copyfile(library / w[k], folder / name)
                if digest(folder / name) != w["hashes"][w[k]]:
                    raise ValueError(f"Changed source for {key}")
            write_json(
                folder / "edition.json",
                {
                    "edition": data["edition"],
                    "release": data["release_version"],
                    **{
                        k: w[k]
                        for k in (
                            "edition_id",
                            "edition_revision",
                            "abc_sha256",
                            "source_sha256",
                            "approved",
                            "revision",
                        )
                    },
                },
            )
        write_manifest_jsonl(works, root / "manifest.jsonl")
    return len(works)
