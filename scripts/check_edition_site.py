"""Test a website checkout in a temporary directory, including both languages."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score2abc.edition import (  # noqa: E402
    check_performance,
    digest,
    read_json,
    verify_release,
)


def node_check(script: str, library: Path, website: Path) -> dict:
    return json.loads(
        subprocess.check_output(["node", Path(__file__).with_name(script), library, website])
    )


def check_site(library: Path, website: Path, *, reference: Path | None = None) -> dict:
    """ABC-only subsets must still match the full edition's verified performance."""
    reference = reference or library
    originals = {r["edition_id"]: r for r in read_json(reference / "catalog.json")["works"]}
    report = node_check("check_edition_site.mjs", library, website)
    if report["catalog"] != digest(library / "catalog.json"):
        raise ValueError("Site used a different catalog")
    requested = {r["edition_id"] for r in read_json(library / "catalog.json")["works"]}
    files = report.pop("downloads")
    expected = {(i, lang) for i in requested for lang in ("es", "en")}
    if len(files) != len(expected) or {(f["id"], f["language"]) for f in files} != expected:
        raise ValueError("Incomplete site exports")

    def verify(d):
        row = originals[d["id"]]
        try:
            check_performance(
                d["text"],
                read_json(reference / row["canonical"]),
                read_json(reference / row["events"]),
                chord_timing=row.get("chord_timing"),
            )
        except ValueError as exc:
            raise ValueError(f"{d['id']} ({d['language']}): {exc}") from exc

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify, files))
    return {**report, "matched_downloads": len(files)}


def audit(library: Path, website: Path) -> tuple[dict, dict]:
    playback = node_check("check_edition_playback.mjs", library, website)
    site = check_site(library, website)
    return playback, site


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", type=Path)
    parser.add_argument("website", type=Path)
    args = parser.parse_args()
    root = args.edition.resolve(strict=True)
    catalog = verify_release(root)
    playback, site = audit(root / "library", args.website)
    if playback != read_json(root / "checks/playback.json"):
        raise ValueError("Website playback differs from the sealed report")
    print(json.dumps({"edition": catalog["edition"], **site}, indent=2))
