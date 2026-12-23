"""Offline editorial tools. Model execution requires a separate explicit runner."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .review import ReviewError, run_review
from .study import compare, parse_music, study
from .utils import configure_logging
from .workspace import edition_desk, ingest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="score2abc", description=__doc__)
    parser.add_argument("--log-level", default=None)
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser(
        "ingest", help="Prepare a fresh manuscript desk from a PDF directory and CSV"
    )
    new.add_argument("input_dir", type=Path)
    new.add_argument("metadata_csv", type=Path)
    new.add_argument("output", type=Path)
    new.add_argument(
        "--render", action="store_true", help="Render pages and suggested staff crops with Poppler"
    )

    desk = commands.add_parser(
        "edition-desk", help="Copy a verified edition into a new proposal desk"
    )
    desk.add_argument("edition", type=Path)
    desk.add_argument("output", type=Path)
    desk.add_argument(
        "--only", action="append", metavar="EDITION_ID", help="Repeat to select specific editions"
    )

    review = commands.add_parser("review", help="Open a local review workspace")
    review.add_argument("out_dir", type=Path, help="Directory containing manifest.jsonl")
    review.add_argument("--slug", help="Melody to open initially")
    review.add_argument("--port", type=int, default=8766)
    review.add_argument("--open-ui", action="store_true")

    proof = commands.add_parser(
        "study", help="Engrave and render an ABC for visual and listening review"
    )
    proof.add_argument("abc", type=Path)
    proof.add_argument("output", type=Path)
    proof.add_argument(
        "--alternative", type=Path, help="Second reading for synchronized A/B playback"
    )

    diff = commands.add_parser("compare", help="Compare two ABCs by written music and repeat route")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)
    try:
        if args.command == "review":
            return run_review(
                args.out_dir, slug=args.slug, port=args.port, open_browser=args.open_ui
            )
        if args.command == "ingest":
            count = ingest(args.input_dir, args.metadata_csv, args.output, render=args.render)
        elif args.command == "edition-desk":
            count = edition_desk(args.edition, args.output, args.only)
        elif args.command == "study":
            study(args.abc, args.output, args.alternative)
            print(args.output / "index.html")
            return 0
        else:
            a, b = (
                parse_music(p.read_bytes().decode("utf-8"))[0]
                for p in (args.reference, args.candidate)
            )
            print(json.dumps(compare(a, b), indent=2))
            return 0
        print(f"Prepared {count} works in {args.output}")
        return 0
    except (ReviewError, OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")
