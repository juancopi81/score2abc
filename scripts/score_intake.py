"""Collect a reviewed shortlist into an isolated, resumable local PDF inbox."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import plistlib
import re
import subprocess
import tempfile
import unicodedata
import urllib.request
import urllib.robotparser
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from PIL import Image

AGENT = "score2abc"
MAX_PDF = 128 * 1024**2
MANUAL = {
    "imslp.org": "IMSLP reserves its score download handler for interactive use.",
    "www.bibliotecadigitaldebogota.gov.co": "Select “Ir a este contenido” on the Bogotá record.",
    "catalogoenlinea.bibliotecanacional.gov.co": "The catalogue excludes automated access.",
}


def read_list(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    seen, ranks = set(), set()
    for row in rows:
        url = urlsplit(row["url"])
        key = (row["library"], row["record"])
        rank = int(row["rank"])
        if (
            row["rank"] != str(rank)
            or not url.hostname
            or url.scheme != "https"
            or url.username is not None
            or not row["record"]
            or key in seen
            or rank < 1
            or rank in ranks
            or not row["title"].strip()
        ):
            raise ValueError(f"Invalid or duplicate catalogue entry at {rank}")
        if row["pages"] and int(row["pages"]) < 1:
            raise ValueError("Invalid expected pages")
        seen.add(key)
        ranks.add(rank)
    if not rows:
        raise ValueError("Empty shortlist")
    return rows


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def get(url, limit):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=40) as stream:
        content = stream.read(limit + 1)
        if stream.status != 200 or len(content) > limit:
            raise ValueError("Incomplete or oversized response")
        return content


def fetch(row, grant):
    """Only for an independently reviewed public-domain edition and permitted direct PDF."""
    catalogue = urlsplit(row["url"])
    for host, reason in MANUAL.items():
        if (
            catalogue.hostname.rstrip(".").endswith("." + host)
            or catalogue.hostname.rstrip(".") == host
        ):
            raise ValueError(reason)
    link = urlsplit(grant["pdf"])
    if (
        link.scheme != "https"
        or link.netloc != catalogue.netloc
        or link.fragment
        or grant["catalogue"] != row["url"]
        or grant["record"] != row["record"]
        or grant["edition"] != row["imprint"]
        or not grant["edition"].strip()
        or row["catalogue_rights"] not in {"Public Domain", "Dominio Público"}
        or not grant["public_domain_evidence"].strip()
        or not grant["automated_access_basis"].strip()
        or not 1000 <= int(grant["year"]) < date.today().year - 95
    ):
        raise ValueError("No verified historical edition and automated access for this record")
    policy = get(f"https://{link.netloc}/robots.txt", 512 * 1024).decode()
    rules = urllib.robotparser.RobotFileParser()
    rules.parse(policy.splitlines())
    # Python's parser cannot reliably enforce wildcard paths or crawl rates.
    if (
        re.search(r"(?im)^\s*(?:dis)?allow\s*:.*[*$]", policy)
        or not rules.can_fetch(AGENT, grant["pdf"])
        or rules.crawl_delay(AGENT)
        or rules.request_rate(AGENT)
    ):
        raise ValueError("Provider restrictions require manual review")
    return get(grant["pdf"], MAX_PDF)


def normalize(text):
    s = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode()
    return " ".join(re.findall("[0-9a-z]+", s))


def origin_ids(path):
    """Read only the record IDs from macOS download metadata. Never store raw URLs."""
    try:
        urls = plistlib.loads(os.getxattr(path, "com.apple.metadata:kMDItemWhereFroms"))
    except (AttributeError, OSError, ValueError, plistlib.InvalidFileException):
        return set()
    ids = set()
    for url in urls if isinstance(urls, list) else []:
        if not isinstance(url, str):
            continue
        try:
            link = urlsplit(url)
        except ValueError:
            continue
        if link.hostname == "www.bibliotecadigitaldebogota.gov.co":
            ids.update(re.findall(r"/resources/(\d+)", link.path))
        if link.hostname == "imslp.org":
            ids.update(
                "#" + str(int(i)) for i in re.findall(r"ImagefromIndex/(\d+)", unquote(link.path))
            )
    return ids


def match(path, rows):
    name = unquote(path.stem)
    ids = origin_ids(path)
    ids.update("#" + str(int(i)) for i in re.findall(r"(?i)IMSLP[-_ ]*([0-9]+)", name))
    ids.update(re.findall(r"(?i)BDB[-_ ]*([0-9]+)", name))
    if ids:
        exact = [r for r in rows if re.sub(r"^#0*", "#", r["record"]) in ids]
        return (
            (exact[0]["rank"], "catalogue number")
            if len(ids) == len(exact) == 1
            else (None, "check record number")
        )
    candidates = []
    words = " " + normalize(name) + " "
    for row in rows:
        rank = row["rank"]
        if name == f"{int(rank):02}" or path.name.casefold() == row["proposed_file"].casefold():
            return rank, "supplied name"
        for title in (row["title"], row["alias"], row["title"].split(" · ")[0]):
            if title and " " + normalize(title) + " " in words:
                candidates.append((len(normalize(title)), rank))
    if candidates:
        longest = max(length for length, _ in candidates)
        choices = {rank for length, rank in candidates if length == longest}
        if len(choices) == 1:
            return choices.pop(), "title hint"
    return None, "inspect first page"


def inspect_pdf(path, tmp):
    def run(*args):
        proc = subprocess.run(
            args, capture_output=True, timeout=90, env={**os.environ, "LC_ALL": "C"}
        )
        if proc.returncode or b"Syntax Error" in proc.stderr:
            raise ValueError("Poppler could not read every page")
        return proc.stdout

    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-" or path.stat().st_size > MAX_PDF:
            raise ValueError("Expected PDF data within the size limit")
        stream.seek(max(0, path.stat().st_size - 2048))
        if b"%%EOF" not in stream.read():
            raise ValueError("Missing PDF end marker")
    info = run("pdfinfo", str(path.resolve()))
    pages = re.search(rb"(?m)^Pages:\s+(\d+)", info)
    if not pages or not 1 <= int(pages[1]) <= 200 or re.search(rb"Encrypted:\s+yes", info):
        raise ValueError("Review document length or encryption")
    count = int(pages[1])
    run("pdftoppm", "-scale-to", "440", "-png", str(path.resolve()), str(tmp / "page"))
    previews = sorted(tmp.glob("page-*.png"))
    if len(previews) != count:
        raise ValueError("Missing rendered pages")
    for file in previews:
        with Image.open(file) as im:
            im.verify()
    return count, previews[0].read_bytes()


def save_once(dest, data):
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if dest.is_symlink():
        raise ValueError("Unsafe intake destination")
    if dest.exists():
        if dest.read_bytes() != data:
            raise ValueError("Existing object differs from its hash")
        return
    with dest.open("xb") as out:
        out.write(data)


def record(path, destination):
    if path.stat().st_size > MAX_PDF:
        raise ValueError("Oversized file")
    content = path.read_bytes()
    sha = hashlib.sha256(content).hexdigest()
    with tempfile.TemporaryDirectory(dir=destination) as folder:
        tmp = Path(folder)
        pdf = tmp / "source.pdf"
        pdf.write_bytes(content)
        count, first = inspect_pdf(pdf, tmp)
        name = f"objects/{sha}.pdf"
        save_once(destination / name, content)
        save_once(destination / f"objects/{sha}.png", first)
    return dict(sha256=sha, pages=count, path=name)


def refresh(shortlist, inbox, destination, grants=None, matches=None):
    rows = read_list(shortlist)
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.resolve() == inbox.resolve() or not inbox.is_dir():
        raise ValueError("Choose a separate, existing inbox folder")
    marker = destination / ".score-intake"
    if (
        any((destination / name).exists() for name in ("queue.json", "index.html"))
        and not marker.exists()
    ):
        raise ValueError("Choose a fresh intake folder")
    for folder in (
        destination,
        destination / "objects",
        destination / "runs",
        destination / "receipts",
        inbox,
    ):
        if folder.is_symlink():
            raise ValueError("Unsafe intake folder")
    save_once(marker, b"score2abc intake v1\n")
    if matches:
        by_rank = {row["rank"]: row for row in rows}
        for sha, decision in matches.items():
            row = by_rank.get(decision["rank"])
            if (
                not re.fullmatch("[a-f0-9]{64}", sha)
                or not row
                or decision["url"] != row["url"]
                or not decision["evidence"].strip()
            ):
                raise ValueError(f"Invalid visual match for {sha}")
    objects, issues, attempts = {}, [], {}
    for path in sorted(inbox.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".pdf":
            continue
        try:
            info = record(path, destination)
        except (ValueError, subprocess.TimeoutExpired) as e:
            issues.append(dict(file=path.name, problem=str(e)))
            continue
        rank, basis = match(path, rows)
        decision = (matches or {}).get(info["sha256"])
        if decision and basis not in {"catalogue number", "check record number"}:
            rank, basis = decision["rank"], "visual identification"
        item = objects.setdefault(info["sha256"], dict(**info, names=[], matches={}))
        item["names"].append(path.name)
        if rank:
            item["matches"][rank] = basis
        elif basis == "check record number":
            item["conflict"] = True
        if decision:
            item["identification"] = decision
            if rank != decision["rank"]:
                item["conflict"] = True
    if grants is not None:
        if grants.keys() - {r["rank"] for r in rows}:
            raise ValueError("Retrieval manifest contains unknown ranks")
        for row in rows:
            key = row["rank"]
            if key not in grants or any(key in i["matches"] for i in objects.values()):
                continue
            try:
                data = fetch(row, grants[key])
                with tempfile.TemporaryDirectory(dir=destination) as folder:
                    tmp = Path(folder) / "download.pdf"
                    tmp.write_bytes(data)
                    inspect_pdf(tmp, Path(folder))
                save_once(inbox / f"{int(key):02}.pdf", data)
                source = inbox / f"{int(key):02}.pdf"
                info = record(source, destination)
                item = objects.setdefault(info["sha256"], dict(**info, names=[], matches={}))
                item["matches"][key] = "reviewed edition"
                item["names"].append(source.name)
                # Preserve the exact reviewed evidence separately from catalogue fields.
                receipt = dict(sha256=info["sha256"], rank=key, grant=grants[key])
                save_once(
                    destination / "receipts" / (info["sha256"] + ".json"),
                    json.dumps(receipt, sort_keys=True).encode(),
                )
                attempts[key] = "Fetched from the reviewed direct link"
            except (KeyError, OSError, TypeError, ValueError, subprocess.TimeoutExpired) as e:
                attempts[key] = MANUAL.get(
                    urlsplit(row["url"]).hostname, f"Review direct source ({type(e).__name__})"
                )
    hits = defaultdict(list)
    for item in objects.values():
        if len(item["matches"]) != 1 or item.get("conflict"):
            issues.append(dict(file=", ".join(item["names"]), problem="Inspect identity", **item))
        for key in item["matches"]:
            hits[key].append(item)
    for row in rows:
        key = row["rank"]
        row["access"] = attempts.get(key) or MANUAL.get(
            urlsplit(row["url"]).hostname, "Needs a reviewed direct download grant"
        )
        found = hits[key]
        row["files"] = found
        row["status"] = "needs_file"
        if found:
            item = found[0]
            row["status"] = "inspect"
            if len(found) > 1 or len(item["matches"]) > 1 or item.get("conflict"):
                row["status"] = "conflict"
            elif row["pages"] and int(row["pages"]) != item["pages"]:
                row["status"] = "page_check"
    report = dict(
        shortlist_sha256=hashlib.sha256(shortlist.read_bytes()).hexdigest(),
        items=rows,
        issues=issues,
        unique_pdfs=len(objects),
        duplicate_copies=sum(len(i["names"]) - 1 for i in objects.values()),
    )
    body = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode()
    save_once(destination / "runs" / (hashlib.sha256(body).hexdigest() + ".json"), body)
    template = Path(__file__).with_name("score_intake.html").read_text(encoding="utf-8")
    href = quote(os.path.relpath(inbox, destination)) + "/"
    page = template.replace("@@INBOX@@", href).replace(
        "@@QUEUE@@", body.decode().replace("<", "\\u003c")
    )
    for name, data in (("queue.json", body), ("index.html", page.encode())):
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as handle:
            handle.write(data)
        Path(handle.name).replace(destination / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shortlist", type=Path)
    parser.add_argument("inbox", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--matches", type=Path, help="Visual identifications keyed by PDF SHA-256")
    parser.add_argument(
        "--fetch-approved", type=Path, help="Reviewed local JSON grants for automated retrieval"
    )
    args = parser.parse_args()
    grants = json.loads(args.fetch_approved.read_bytes()) if args.fetch_approved else None
    matches = json.loads(args.matches.read_bytes()) if args.matches else None
    report = refresh(args.shortlist, args.inbox, args.destination, grants, matches)
    missing = [r["rank"] for r in report["items"] if r["status"] == "needs_file"]
    print(
        json.dumps(
            dict(
                candidates=len(report["items"]),
                unique_pdfs=report["unique_pdfs"],
                needs_file=missing,
                issues=len(report["issues"]),
            )
        )
    )
    print(args.destination / "index.html")


if __name__ == "__main__":
    main()
