"""Local, create-once proof and comparison packets for a complete ABC draft."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .edition import check_download, digest, write_json
from .score_eval import compare_normalized
from .score_eval_abc import normalize_abc


@contextmanager
def new_directory(output: Path):
    """Only expose a newly created directory after the operation succeeds."""
    output = output.parent.resolve() / output.name
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    for parent in output.parents:
        if (parent / "release.json").is_file():
            raise ValueError("Choose a destination outside sealed editions")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        yield stage
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)


def parse_music(abc: str) -> tuple[dict, dict]:
    written = normalize_abc(abc, include_performance=True)
    performance = written.pop("performance", None)
    if not written["valid"] or not performance or not performance["melody"]:
        raise ValueError(written["errors"] or "Expected a resolved route and sounding notes")
    if performance["errors"] or performance["warnings"]:
        raise ValueError(performance["errors"] + performance["warnings"])
    return written, performance


def compare(first: dict, second: dict) -> dict:
    result = compare_normalized(first, second)
    return {
        "different_bars": result["mismatches"],
        "same_route": first["route"] == second["route"],
        "metrics": result["metrics"],
    }


def _render(source: Path, dest: Path) -> tuple[dict, dict]:
    dest.mkdir()
    abc = source.read_bytes()
    text = abc.decode("utf-8")
    written, perf = parse_music(text)
    (dest / "score.abc").write_bytes(abc)
    (dest / "download.abc").write_text(check_download(text, written, perf), encoding="utf-8")
    write_json(dest / "events.json", perf)
    write_json(dest / "canonical.json", written)
    renderer = Path(shutil.which("abc2svg")).resolve().parent
    subprocess.run(
        ["node", Path(__file__).with_name("study.js"), dest, renderer], timeout=90, check=True
    )
    return written, perf


def study(source: Path, output: Path, alternative: Path | None = None) -> dict:
    """Produce material for actual visual and listening review. Never infer approval."""
    report = {"readings": {}, "review": "pending"}
    cards = []
    with new_directory(output) as stage:
        for label, path in (("A", source), ("B", alternative)):
            if path is None:
                continue
            folder = stage / label
            written, perf = _render(path, folder)
            if label == "A":
                first, clock = written, perf
            else:
                report["comparison"] = compare(first, written)
                if (
                    perf["bpm"] != clock["bpm"]
                    or [v["time"] for v in perf["visits"]] != [v["time"] for v in clock["visits"]]
                    or written["route"] != first["route"]
                ):
                    raise ValueError("Use equal tempo, bar timing and route for A/B listening")
            report["readings"][label] = {
                "abc_sha256": digest(folder / "score.abc"),
                "written": len(written["measures"]),
                "played": len(written["route"]),
                "bpm": perf["bpm"],
                "warnings": written["warnings"],
                "check_lengths": [
                    m["number"]
                    for m in written["measures"]
                    if m["duration_ticks"] != m["expected_ticks"]
                ],
            }
            images = "".join(
                f'<img alt="System {i}" src="{label}/system-{i}.svg">'
                for i in range(1, len(list(folder.glob("system-*.svg"))) + 1)
            )
            cards.append(f"""<section><h2>Reading {label}</h2>
            <p><a href="{label}/score.abc">ABC</a> ·
            <a href="{label}/events.json">Playback events</a></p>
            <label>Melody<audio controls preload="none" src="{label}/melody.wav"></audio></label>
            <label>With written chords
            <audio controls preload="none" src="{label}/with-chords.wav"></audio></label>
            {images}</section>""")
        write_json(stage / "review.json", report)
        visits = json.dumps([[v["time"], v["measure"]] for v in clock["visits"]])
        page = (
            """<!doctype html><html lang="en"><meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Score study</title><style>
        body{max-width:1100px;margin:auto;padding:2rem;color:#1c3036;font:16px system-ui}
        h1,h2{font-family:Georgia,serif} a{color:#086458}
        main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(430px,100%),1fr));gap:2rem}
        header{position:sticky;top:0;padding:.7em;background:#ecf4ed}
        audio,img{display:block;width:100%;margin:.5em 0 1em}label{font-size:.9rem}
        </style><h1>Score study</h1><header><strong id="where">Choose a reading</strong>
        · Switch tracks at the same position · <a href="review.json">Checks</a></header>
        <main>"""
            + "".join(cards)
            + """</main><script>
        const visits = """
            + visits
            + """;
        const tracks = document.querySelectorAll('audio');
        let active;
        for(const player of tracks){
          player.onplay=()=>{
            if(active && active!==player){
              active.pause(); player.currentTime=active.ended ? 0 : active.currentTime;
            }
            active=player;
          };
          player.ontimeupdate=()=>{
            if(active!==player)return;
            const i=visits.findLastIndex(([t])=>t<=player.currentTime);
            if(i>=0) document.querySelector('#where').textContent=
              'Bar '+visits[i][1]+' · Visit '+(i+1)+' of '+visits.length;
          };
        }</script></html>"""
        )
        (stage / "index.html").write_text(page, encoding="utf-8")
    return report
