import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "audible2text", Path(__file__).parent.parent / "audible2text" / "audible2text.py")
a2t = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a2t)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg fehlt")


def test_parse_duration():
    assert a2t.parse_duration("10:23") == 10 * 3600 + 23 * 60
    assert a2t.parse_duration("1:02:03") == 3723
    assert a2t.parse_duration("5h30m") == 5.5 * 3600
    assert a2t.parse_duration("90m") == 5400
    with pytest.raises(ValueError):
        a2t.parse_duration("lang")


def test_atempo_chain_stays_in_range():
    for speed in (1.5, 2, 2.5, 3, 3.5):
        product = 1.0
        for part in a2t.atempo_chain(1 / speed).split(","):
            value = float(part.split("=")[1])
            assert 0.5 <= value <= 1
            product *= value
        assert product == pytest.approx(1 / speed, rel=1e-4)


def test_plan_cuts_prefers_silence():
    cuts = a2t.plan_cuts(3000, [1150.0, 1300.0, 2390.0], chunk=1200, window=120)
    assert cuts == [1150.0, 2390.0]
    # ohne Pause in Reichweite: harter Schnitt
    assert a2t.plan_cuts(3000, [], chunk=1200, window=120) == [1200, 2400]
    # kurze Aufnahme: kein Schnitt
    assert a2t.plan_cuts(600, [300.0]) == []


def test_drop_repeats():
    segs = [{"text": t} for t in ["a", "b", "b", "b", "b", "b", "c"]]
    assert [s["text"] for s in a2t.drop_repeats(segs)] == ["a", "b", "b", "b", "c"]


def test_markdown_chapters_paragraphs_timestamps():
    segs = [
        {"start": 0, "end": 2, "text": "Kapitel 1."},
        {"start": 3, "end": 6, "text": "Es war früh am Morgen."},
        {"start": 6.2, "end": 9, "text": "Niemand war wach."},
        {"start": 12, "end": 15, "text": "Später kam der Regen."},
        {"start": 3700, "end": 3702, "text": "Kapitel 2"},
        {"start": 3703, "end": 3706, "text": "Kapitel um Kapitel las sie das ganze Buch an einem einzigen langen Abend durch."},
    ]
    md = a2t.build_markdown(segs, "Testbuch")
    assert md.startswith("# Testbuch\n")
    assert "## Kapitel 1\n" in md and "## Kapitel 2\n" in md
    assert "`[00:00:03]` Es war früh am Morgen. Niemand war wach." in md
    assert "`[00:00:12]` Später kam der Regen." in md       # Pause -> neuer Absatz
    assert "`[01:01:43]` Kapitel um Kapitel" in md           # langer Satz ist keine Überschrift
    assert "`[" not in a2t.build_markdown(segs, "T", timestamps=False)


@needs_ffmpeg
def test_pipeline_with_fake_backend(tmp_path, monkeypatch):
    """Ganzer Ablauf mit echtem ffmpeg, aber ohne Whisper."""
    audio = tmp_path / "buch.flac"
    # 30 s Ton mit einer Pause; gilt als mit 2x aufgenommen -> 60 s Buch
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=30", "-af", "volume=enable='between(t,14,16)':volume=0",
         "-ar", "16000", "-ac", "1", str(audio)], check=True)
    monkeypatch.setattr(a2t, "CHUNK_SECONDS", 30)
    monkeypatch.setattr(a2t, "CUT_WINDOW", 10)
    calls = []

    def backend(path):
        calls.append(path.name)
        return [{"start": 1.0, "end": 2.0, "text": f" Text aus {path.stem}."}]

    monkeypatch.setattr(a2t, "load_backend", lambda model, language: backend)
    out = a2t.transcribe(audio, None, 2.0, "m", "de", "Buch", True, keep=True)

    work = tmp_path / ".buch_work"
    assert a2t.audio_duration(work / "normal.wav") == pytest.approx(60, abs=0.5)
    assert calls == ["chunk_000.wav", "chunk_001.wav"]
    md = out.read_text(encoding="utf-8")
    assert "`[00:00:01]` Text aus chunk_000." in md
    # zweiter Abschnitt beginnt in der Pause (um 30 s Buchzeit), Zeitstempel verschoben
    assert "`[00:00:31]` Text aus chunk_001." in md or "`[00:00:30]`" in md or "`[00:00:32]`" in md

    # zweiter Lauf nutzt den Cache
    calls.clear()
    a2t.transcribe(audio, None, 2.0, "m", "de", "Buch", True, keep=False)
    assert calls == [] and not work.exists()
