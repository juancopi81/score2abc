"""Build and review paired Tinta y Aire datasets. Only publish --execute writes to the Hub."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from score2abc.edition import asset, digest, read_json, write_json  # noqa: E402
from score2abc.songbook import (  # noqa: E402
    check_destination,
    initialize,
    load_master,
    visibility,
)
from score2abc.study import new_directory  # noqa: E402
from scripts.check_edition_site import audit, check_site  # noqa: E402
from scripts.export_songbook import export  # noqa: E402
from scripts.songbook_review import check_projection, compare_public, write_review  # noqa: E402


def inputs(master):
    return {k: digest(asset(master, k)) for k in ("master.json", "permissions.csv")}


def plan(sources, policies):
    return [
        dict(
            collection_id=c.id,
            release=c.data["release_version"],
            total=len(c.data["works"]),
            **Counter(visibility(policies[w["edition_id"]]) for w in c.data["works"]),
        )
        for c in sources
    ]


def files(root):
    inventory = {}
    for p in sorted(root.rglob("*")):
        name = p.relative_to(root).as_posix()
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError(f"Unsafe build entry {name}")
        if p.is_file() and name not in ("build.json", "approval.json"):
            inventory[name] = digest(p)
    return inventory


def check_pair(private, public, version):
    """Keep the website projection tied to the same songbook and source editions."""
    for catalog, scope in ((private, "private_dataset"), (public, "cleared_selection")):
        if (
            catalog["scope"] != scope
            or catalog["release_version"] != version
            or catalog["songbook_version"] != version
            or catalog["edition"] != f"tinta-y-aire-{version}"
        ):
            raise ValueError("Both catalogs must identify the same songbook version")
    originals = {row["edition_id"]: row for row in private["works"]}
    # Public ABCs omit desk annotations, so their byte hashes can legitimately differ.
    for row in public["works"]:
        key = row["edition_id"]
        original = originals.get(key)
        if original is None or any(
            original[field] != row[field]
            for field in (
                "collection_id",
                "work_id",
                "source_release",
                "edition_revision",
                "approved",
                "revision",
            )
        ):
            raise ValueError(f"Different source edition or approval for {key}")


def reproduce(root, sources, policies, data):
    """Check every delivered file against a second export from the sealed inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / root.name
        fresh.mkdir()
        docs = (
            None
            if "Supply a reviewed card and license before sign-off" in data["blockers"]
            else root / "public"
        )
        tables = export(sources, policies, fresh, docs)
        expected = {k: h for k, h in data["files"].items() if k.startswith(("private/", "public/"))}
        actual = files(fresh)
        changed = sorted(k for k in expected.keys() | actual if expected.get(k) != actual.get(k))
        if tables != data["tables"] or changed:
            raise ValueError(
                f"Export differs from master. Check writer versions and files {changed[:5]}"
            )


def verify(master, root, *, require_approval=False, rebuild=False):
    manifest = asset(root, "build.json")
    data = read_json(manifest)
    fingerprint = digest(manifest)
    if data["version"] != root.name or data["inputs"] != inputs(master):
        raise ValueError("Different version or changed master. Build a fresh candidate.")
    sources, policies = load_master(master)
    if (
        data["plan"] != plan(sources, policies)
        or data["files"] != files(root)
        or data["inputs"] != inputs(master)
    ):
        raise ValueError("Build no longer matches its inputs or inventory")
    if any(data["files"].get("checks/" + k) != v for k, v in data["inputs"].items()):
        raise ValueError("Build snapshots differ from master")
    full = read_json(asset(root, "private/catalog.json"))
    selected = read_json(asset(root, "public/catalog.json"))
    check_pair(full, selected, root.name)
    check_projection(root, sources, policies, full, selected)
    approval = root / "approval.json"
    if approval.exists():
        if data["blockers"] or read_json(asset(root, approval.name)) != {"reviewed": fingerprint}:
            raise ValueError("Invalid local approval")
    elif require_approval:
        raise ValueError("Awaiting explicit publisher approval")
    if rebuild:
        reproduce(root, sources, policies, data)
        if inputs(master) != data["inputs"] or files(root) != data["files"]:
            raise ValueError("Master or build changed during reproduction")
    return dict(digest=fingerprint, approved=approval.exists(), blockers=data["blockers"])


def approve(master, root, fingerprint):
    result = verify(master, root, rebuild=True)
    if result["digest"] != fingerprint or result["blockers"]:
        raise ValueError("Incorrect review digest or unresolved public site checks")
    with (root / "approval.json").open("x", encoding="utf-8") as f:
        json.dump({"reviewed": fingerprint}, f)
    return {**result, "approved": True}


def site_issues(report):
    p = report.get("printed", {})
    issues = [f"Site needs collection terms for {key}" for key in report.get("missingTerms", [])]
    for key, label in [
        ("incorrectSources", "incorrect source credits"),
        ("missingEditorialCredits", "missing editorial reduction credits"),
        ("mismatchedRegions", "page regions different from the supplied coordinates"),
    ]:
        value = p.get(key)
        if value:
            issues.append(f"{len(value) if isinstance(value, list) else value} {label}")
    for b in p.get("barDetails", []):
        issues.append(
            f"{b['title']} bar {b['bar']} links to written bar {b['written']} "
            f"on system {b['expected']}. The site shows system {b['actual']}."
        )
    if p.get("mismatchedBars", 0) != len(p.get("barDetails", [])):
        issues.append("Incomplete source mapping diagnostics")
    return issues


def build(master: Path, output: Path, website: Path, baseline: Path | None, card_dir=None):
    if not re.fullmatch(r"\d+\.\d+\.\d+", output.name):
        raise ValueError("Name the new output directory MAJOR.MINOR.PATCH")
    before = inputs(master)
    sources, policies = load_master(master)
    check_destination(output, sources)
    if output.resolve().is_relative_to(website.resolve()) or (
        baseline and output.resolve().is_relative_to(baseline.resolve())
    ):
        raise ValueError("Write the build outside the website and baseline")
    with new_directory(output) as stage:
        tables = export(sources, policies, stage, card_dir)
        private, public = stage / "private", stage / "public"
        delta = compare_public(public, baseline, policies)
        playback, internal = audit(private, website)
        if [r["edition_id"] for r in playback["results"]] != [
            w["edition_id"] for w in read_json(private / "catalog.json")["works"]
        ]:
            raise ValueError("Incomplete playback check")
        external = check_site(public, website, reference=private)
        write_json(stage / "checks/playback.json", playback)
        write_json(stage / "checks/private.json", internal)
        write_json(stage / "checks/public.json", external)
        for name, sha in before.items():
            snapshot = stage / "checks" / name
            snapshot.write_bytes(asset(master, name).read_bytes())
            if digest(snapshot) != sha:
                raise ValueError("Inputs changed during the build")
        report = dict(
            version=stage.name,
            inputs=before,
            plan=plan(sources, policies),
            tables=tables,
            changes=delta,
            warnings=site_issues(internal),
            blockers=site_issues(external),
        )
        if card_dir is None:
            report["blockers"].append("Supply a reviewed card and license before sign-off")
        write_review(stage, report)
        report["files"] = files(stage)
        write_json(stage / "build.json", report)
        result = verify(master, stage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "plan", "build", "verify", "approve", "publish"):
        p = actions.add_parser(name)
        p.add_argument("master", type=Path)
        if name == "init":
            p.add_argument("sources", type=Path, nargs="+")
        if name in ("build", "verify", "approve", "publish"):
            p.add_argument("candidate", type=Path)
        if name in ("build", "publish"):
            p.add_argument("--website", type=Path, required=True)
        if name == "build":
            p.add_argument("--baseline", type=Path)
            p.add_argument("--card-dir", type=Path, help="Public README.md and LICENSE.md")
        if name == "verify":
            p.add_argument("--require-approval", action="store_true")
            p.add_argument("--live-receipt", type=Path, help="Also verify both live heads and tags")
            p.add_argument(
                "--rebuild", action="store_true", help="Reproduce both exports in temporary storage"
            )
        if name in ("approve", "publish"):
            p.add_argument("--digest", required=True, help="Full digest of the reviewed build")
        if name == "publish":
            p.add_argument(
                "--previous", type=Path, required=True, help="Last verified pair receipt"
            )
            p.add_argument(
                "--execute", action="store_true", help="Upload and verify both approved datasets"
            )
    args = parser.parse_args()
    master = args.master
    if args.command == "init":
        initialize(master, args.sources)
    if args.command in ("init", "plan"):
        result = plan(*load_master(master))
    elif args.command == "build":
        result = build(master, args.candidate, args.website, args.baseline, args.card_dir)
    elif args.command == "verify":
        result = verify(
            master, args.candidate, require_approval=args.require_approval, rebuild=args.rebuild
        )
        if args.live_receipt:
            from scripts.songbook_hub import check_live, client, validate_receipt

            receipt = read_json(args.live_receipt)
            previous = validate_receipt(receipt, args.candidate)
            check_live(client(), receipt, previous, args.candidate)
            result["remote_pair_verified"] = receipt["tag"]
    elif args.command == "publish":
        from scripts.songbook_hub import publish

        result = publish(
            master, args.candidate, args.previous, args.digest, args.website, execute=args.execute
        )
    else:
        result = approve(master, args.candidate, args.digest)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
