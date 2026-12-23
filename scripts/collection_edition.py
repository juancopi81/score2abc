"""Verify, select or atomically activate a local packaged edition. No network access."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score2abc.assembly import assemble  # noqa: E402
from score2abc.edition import (
    ASSETS,
    activate,
    digest,
    read_json,
    seal,
    subset,
    verify_release,
    write_json,
)  # noqa: E402
from score2abc.study import new_directory  # noqa: E402
from scripts.check_edition_site import audit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("build", "verify", "seal", "activate", "subset"):
        cmd = commands.add_parser(action)
        cmd.add_argument("edition", type=Path, help="Edition root containing library/")
        if action == "build":
            cmd.add_argument("spec", type=Path, help="Input catalog with prepared source assets")
            cmd.add_argument("website", type=Path, help="Tinta y Aire checkout")
        if action == "subset":
            cmd.add_argument("selection", type=Path, help=f"Edition IDs mapped to assets {ASSETS}")
            cmd.add_argument("output", type=Path)
            cmd.add_argument(
                "--private-preview", action="store_true", help="Local test with uncleared works"
            )
    args = parser.parse_args()
    if args.action == "build":
        with new_directory(args.edition) as stage:
            data = assemble(args.spec, stage)
            playback, site = audit(stage / "library", args.website)
            write_json(stage / "checks/playback.json", playback)
            write_json(stage / "checks/website.json", site)
            write_json(
                stage / "checks/final.json",
                {
                    "catalog_sha256": digest(stage / "library/catalog.json"),
                    "status": "pass",
                    "works": len(data["works"]),
                    "website": site,
                },
            )
        print(f"Built {args.edition} for private inspection. No seal or activation.")
        return
    root = args.edition.resolve(strict=True)
    if args.action == "seal":
        seal(root)
        print(f"Sealed {root} without moving latest")
    elif args.action == "activate":
        activate(root)
        print(f"Latest finished edition is {root}")
    elif args.action == "subset":
        subset(
            root / "library", read_json(args.selection), args.output, preview=args.private_preview
        )
        print(f"Local selection written to {args.output}")
    else:
        catalog = verify_release(root)
        print(f"Verified {len(catalog['works'])} entries in {catalog['edition']}")


if __name__ == "__main__":
    main()
