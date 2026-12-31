"""Inventory a verified master or rehearse a restore without modifying either tree."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score2abc.edition import asset, digest, read_json, write_json  # noqa: E402
from scripts.songbook import verify  # noqa: E402
from scripts.songbook_hub import _check_site, validate_receipt, version  # noqa: E402


def inventory(root: Path, tag: str) -> dict:
    """Use only release inventories. All paths must remain inside this copy of out/."""
    version(tag)
    root = root.resolve(strict=True)
    book = root / "songbook"
    edition = book / tag[1:]
    release = book / f"release-{tag}"
    alias = book / "master"
    if alias.is_symlink() and (
        alias.readlink().is_absolute() or alias.parent / alias.readlink() != alias.resolve()
    ):
        raise ValueError("Master link must be relative and point directly to its snapshot")
    master = alias.resolve(strict=True)
    paths = {}

    def pin(path, expected=None):
        name = path.relative_to(root).as_posix()
        checksum = digest(asset(root, name))
        if expected is not None and checksum != expected:
            raise ValueError(f"Changed pinned file {name}")
        paths[name] = checksum
        return path

    receipt = read_json(pin(release / "verified.json"))
    if receipt["tag"] != tag:
        raise ValueError("Wrong release receipt")
    config = read_json(pin(book / "hub.json"))
    if not isinstance(config, dict) or set(config) != {"private"}:
        raise ValueError("Expected only a private repository name in hub.json")
    pin(edition / "approval.json")
    pin(edition / "build.json", receipt["build"])
    build = validate_receipt(receipt, edition, restored_config=config)
    if build["inputs"] != receipt["inputs"]:
        raise ValueError("Unexpected master inputs")
    for name, checksum in build["files"].items():
        pin(edition / name, checksum)
    for name in ("master.json", "permissions.csv"):
        pin(master / name, receipt["inputs"][name])
    for source in read_json(master / "master.json")["sources"]:
        location = Path(source["path"])
        if location.is_absolute():
            raise ValueError("Source pins must be relative")
        folder = Path(os.path.abspath(master / location))
        if not folder.is_relative_to(root) or folder.resolve(strict=True) != folder:
            raise ValueError("Source must be inside the recovery tree without symlinks")
        manifest = pin(asset(folder, source["manifest"]), source["sha256"])
        for name, checksum in read_json(manifest)["sha256"].items():
            pin(asset(folder, name), checksum)
    result = verify(master, edition, require_approval=True)
    if result["digest"] != receipt["build"]:
        raise ValueError("Release changed during inventory")
    return {
        "tag": tag,
        "master": str(alias.readlink()) if alias.is_symlink() else None,
        "files": dict(sorted(paths.items())),
    }


def save_plan(root: Path, tag: str, destination: Path) -> None:
    base = root.resolve(strict=True)
    target = destination.resolve()
    if target.is_relative_to(base) and not target.is_relative_to(base / "maintenance"):
        raise ValueError("Write the plan outside the release tree or under out/maintenance")
    plan = inventory(root, tag)
    names = list(plan["files"])
    if plan["master"] is not None:
        names.append("songbook/master")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(destination / "inventory.json", plan)
    (destination / "files.raw").write_bytes(b"".join(os.fsencode(p) + b"\0" for p in names))


def check_restore(restored: Path, plan: dict, website: Path) -> dict:
    if inventory(restored, plan["tag"]) != plan:
        raise ValueError("Restore differs from original inventory")
    edition = restored / "songbook" / plan["tag"][1:]
    receipt = read_json(edition.parent / f"release-{plan['tag']}" / "verified.json")
    reports = {side: _check_site(side, edition, website, edition) for side in ("private", "public")}
    if any(report != receipt[side]["site"] for side, report in reports.items()):
        raise ValueError("Restored website differs from the release receipt")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Write a private file list relative to out/")
    plan.add_argument("out", type=Path)
    plan.add_argument("tag")
    plan.add_argument("destination", type=Path)
    check = commands.add_parser("check", help="Verify a restored copy against the original plan")
    check.add_argument("restored", type=Path)
    check.add_argument("inventory", type=Path)
    check.add_argument("--website", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        save_plan(args.out, args.tag, args.destination)
    else:
        print(json.dumps(check_restore(args.restored, read_json(args.inventory), args.website)))


if __name__ == "__main__":
    main()
