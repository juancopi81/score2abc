"""Verify, select or atomically activate a local packaged edition. No network access."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score2abc.edition import (
    ASSETS,
    activate,
    read_json,
    seal,
    subset,
    verify_release,
)  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("verify", "seal", "activate", "subset"):
        cmd = commands.add_parser(action)
        cmd.add_argument("edition", type=Path, help="Edition root containing library/")
        if action == "subset":
            cmd.add_argument("selection", type=Path, help=f"Edition IDs mapped to assets {ASSETS}")
            cmd.add_argument("output", type=Path)
            cmd.add_argument(
                "--private-preview", action="store_true", help="Local test with uncleared works"
            )
    args = parser.parse_args()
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
