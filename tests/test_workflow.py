"""Only synthetic scores and fresh directories are used by the editorial CLI tests."""

import json
import shutil
import wave

import pytest

from score2abc.cli import main
from score2abc.review import ReviewApp
from score2abc.study import new_directory, study

RENDERER = pytest.mark.skipif(
    not (shutil.which("node") and shutil.which("abc2svg")), reason="requires the local renderer"
)
ABC = 'X:1\nT:Example\nM:3/4\nL:1/4\nQ:1/4=110\nK:C\n"C"c3 & F3 | [K:D] "D"c3 & F3 |]\n'


def test_ingest_creates_only_source_material(tmp_path):
    pdf = tmp_path / "my-score.pdf"
    pdf.write_bytes(b"PDF fixture")
    table = tmp_path / "table.csv"
    table.write_text("title,composer,rhythm,pdf_file\nExample,Composer,Waltz,my-score.pdf\n")
    dest = tmp_path / "desk"
    args = ["ingest", str(tmp_path), str(table), str(dest)]
    assert main(args) == 0
    assert (dest / "my-score/source.pdf").read_bytes() == pdf.read_bytes()
    desk = ReviewApp(dest, renderer_dir=tmp_path)
    entry = desk.work("my-score")
    assert entry["source_status"] == "no_recognition"
    assert entry["review_state"] == "unreviewed"
    assert not list(dest.rglob("*.abc"))
    assert not list(dest.rglob("events.json"))
    with pytest.raises(SystemExit):
        main(args)
    for action in ("run", "qa", "eval", "export"):
        with pytest.raises(SystemExit) as exc:
            main([action, str(dest)])
        assert exc.value.code == 2


def test_new_workspace_cannot_be_nested_in_release(tmp_path):
    (tmp_path / "release.json").write_text("{}")
    with pytest.raises(ValueError, match="sealed"):
        with new_directory(tmp_path / "library" / "desk"):
            pytest.fail("Unexpected workspace")
    assert not (tmp_path / "library").exists()


@RENDERER
def test_study_generates_separate_audio_and_retains_exact_abc(tmp_path, capsys):
    original, alternative, dest = (tmp_path / s for s in ("a.abc", "b.abc", "comparison"))
    original.write_text(ABC)
    alternative.write_text(ABC.replace("c3", "d3", 1))
    assert main(["study", str(original), str(dest), "--alternative", str(alternative)]) == 0
    capsys.readouterr()
    report = json.loads((dest / "review.json").read_bytes())
    assert report["comparison"]["same_route"]
    assert report["comparison"]["different_bars"][0]["measure"] == 1
    assert report["review"] == "pending"
    assert (dest / "A/score.abc").read_bytes() == original.read_bytes()
    assert (dest / "B/score.abc").read_bytes() == alternative.read_bytes()
    events = json.loads((dest / "A/events.json").read_bytes())
    assert [e["midi"] for e in events["melody"] if e["bar"] == 2] == [73, 66]
    for label in ("A", "B"):
        folder = dest / label
        assert "<svg" in (folder / "system-1.svg").read_text()
        assert f"{label}/with-chords.wav" in (dest / "index.html").read_text()
        assert (folder / "melody.wav").read_bytes() != (folder / "with-chords.wav").read_bytes()
        for name in ("melody.wav", "with-chords.wav"):
            with wave.open(str(folder / name)) as sound:
                assert sound.getnchannels() == 1
                assert sound.getnframes() / sound.getframerate() == pytest.approx(
                    events["dur"] + 0.1, abs=0.001
                )
                assert any(sound.readframes(sound.getnframes()))
    assert main(["compare", str(original), str(alternative)]) == 0
    assert json.loads(capsys.readouterr().out) == report["comparison"]
    with pytest.raises(FileExistsError):
        study(original, dest)


@RENDERER
def test_failed_study_does_not_leave_partial_results(tmp_path):
    first, other = tmp_path / "one", tmp_path / "two"
    first.write_text(ABC)
    other.write_text(ABC.replace("110", "120"))
    output = tmp_path / "proof"
    with pytest.raises(ValueError, match="equal tempo"):
        study(first, output, other)
    assert not output.exists()
    other.write_text("no music")
    with pytest.raises(ValueError):
        study(other, output)
    assert not output.exists()
