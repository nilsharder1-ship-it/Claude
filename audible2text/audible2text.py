#!/usr/bin/env python3
"""Hörbuch-Aufnahme -> Markdown-Text (für macOS mit Apple Silicon).

Ablauf:
  1. record      nimmt den Ton vom virtuellen Audiogerät (BlackHole) mit ffmpeg auf,
                 während das Hörbuch beschleunigt im Browser läuft.
  2. transcribe  streckt die Aufnahme auf Normaltempo zurück, zerlegt sie an
                 Sprechpausen, transkribiert mit Whisper und schreibt Markdown
                 mit Kapiteln und Zeitstempeln.
  run            macht beides nacheinander.

Nur die Standardbibliothek plus ffmpeg; für die Transkription mlx-whisper
(Apple Silicon) oder ersatzweise faster-whisper.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_DEVICE = "BlackHole 2ch"
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
CHUNK_SECONDS = 20 * 60        # Zielgröße eines Transkriptions-Abschnitts
CUT_WINDOW = 120               # so weit darf ein Schnitt zur nächsten Pause wandern
PARAGRAPH_GAP = 1.2            # Pause (s), die einen neuen Absatz auslöst
PARAGRAPH_CHARS = 700          # Absatzlänge, ab der am Satzende umbrochen wird

HEADING_RE = re.compile(
    r"^\s*(kapitel|chapter|teil|part|buch|book|prolog|prologue|epilog|epilogue|"
    r"vorwort|nachwort|einleitung|einführung|introduction|foreword|afterword|"
    r"danksagung|anhang)\b",
    re.IGNORECASE,
)
HEADING_MAX_WORDS = 10


# ---------------------------------------------------------------- Hilfen

def die(msg: str) -> None:
    sys.exit(f"Fehler: {msg}")


def need_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            die(f"{tool} nicht gefunden. Installieren mit: brew install ffmpeg")


def parse_duration(text: str) -> float:
    """'10:23:45', '10:23' (Std:Min) oder '5h30m' / '90m' -> Sekunden."""
    text = text.strip().lower()
    if ":" in text:
        parts = [float(p) for p in text.split(":")]
        if len(parts) == 2:
            parts.append(0.0)
        if len(parts) != 3:
            raise ValueError(text)
        h, m, s = parts
        return h * 3600 + m * 60 + s
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?", text)
    if not m or not any(m.groups()):
        raise ValueError(text)
    h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s


def fmt_ts(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def atempo_chain(factor: float) -> str:
    """ffmpeg-Filterkette für einen Tempofaktor; ein atempo kann nicht unter 0.5."""
    parts = []
    while factor < 0.5:
        parts.append("atempo=0.5")
        factor /= 0.5
    parts.append(f"atempo={factor:.6f}")
    return ",".join(parts)


def audio_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


# ---------------------------------------------------------------- Aufnahme

def list_devices() -> None:
    need_ffmpeg()
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True, text=True,
    )
    print(proc.stderr)


def record(out: Path, device: str, speed: float, length: float | None) -> None:
    need_ffmpeg()
    if sys.platform != "darwin":
        die("Die Aufnahme funktioniert nur unter macOS (avfoundation).")
    if out.exists():
        die(f"{out} existiert schon. Anderen Namen wählen oder die Datei löschen.")
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats",
           "-f", "avfoundation", "-i", f":{device}", "-ac", "1", "-ar", "16000"]
    if length:
        seconds = length / speed + 60          # eine Minute Puffer zum Starten
        cmd += ["-t", f"{seconds:.0f}"]
        print(f"Aufnahme stoppt automatisch nach {fmt_ts(seconds)}.")
    else:
        print("Keine Buchlänge angegeben: Aufnahme mit q oder Ctrl+C beenden.")
    cmd.append(str(out))
    # caffeinate hält den Mac wach, solange ffmpeg läuft.
    if shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i", "-m"] + cmd

    print(f"Aufnahme von '{device}' -> {out}")
    print(f"Jetzt das Hörbuch im Browser mit {speed:g}x starten.")
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass
    if not out.exists() or out.stat().st_size < 10_000:
        die("Keine Aufnahme entstanden. Stimmt der Gerätename? (--list-devices)")
    check_not_silent(out)
    print(f"Fertig: {out} ({fmt_ts(audio_duration(out))} aufgenommen)")


def check_not_silent(path: Path) -> None:
    """Warnt, wenn die ersten Minuten stumm sind (falsches Ausgabegerät)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-t", "300", "-i", str(path),
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r"max_volume: (-?[\d.]+|-inf) dB", proc.stderr)
    if m and (m.group(1) == "-inf" or float(m.group(1)) < -60):
        print("WARNUNG: Die Aufnahme ist stumm. Die Tonausgabe des Macs lief "
              "vermutlich nicht über das Aufnahmegerät.", file=sys.stderr)


# ---------------------------------------------------------------- Vorbereitung

def restore_tempo(src: Path, dst: Path, speed: float) -> None:
    """Streckt die Aufnahme auf Normaltempo, 16 kHz mono."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if abs(speed - 1.0) > 1e-6:
        cmd += ["-af", atempo_chain(1.0 / speed)]
    cmd += ["-ac", "1", "-ar", "16000", str(dst)]
    subprocess.run(cmd, check=True)


def find_silences(path: Path) -> list[float]:
    """Mittelpunkte aller Sprechpausen (s)."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path),
         "-af", "silencedetect=noise=-35dB:d=0.5", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.]+)", proc.stderr)]
    return [(s + e) / 2 for s, e in zip(starts, ends)]


def plan_cuts(duration: float, silences: list[float],
              chunk: float = CHUNK_SECONDS, window: float = CUT_WINDOW) -> list[float]:
    """Schnittpunkte etwa alle `chunk` Sekunden, möglichst in einer Sprechpause."""
    cuts: list[float] = []
    target = chunk
    while target < duration - chunk / 4:
        near = [s for s in silences if abs(s - target) <= window]
        cut = min(near, key=lambda s: abs(s - target)) if near else target
        cuts.append(cut)
        target = cut + chunk
    return cuts


def split_audio(src: Path, cuts: list[float], workdir: Path) -> list[tuple[Path, float]]:
    """Zerlegt in Abschnitte; liefert (Datei, Startzeit)."""
    bounds = [0.0] + cuts + [audio_duration(src)]
    chunks = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        part = workdir / f"chunk_{i:03d}.wav"
        if not part.exists():
            tmp = part.with_suffix(".tmp.wav")
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(src),
                 "-ac", "1", "-ar", "16000", str(tmp)],
                check=True,
            )
            tmp.rename(part)
        chunks.append((part, start))
    return chunks


# ---------------------------------------------------------------- Transkription

def load_backend(model: str, language: str | None):
    """Liefert eine Funktion Datei -> [{start, end, text}]."""
    try:
        import mlx_whisper  # type: ignore

        def run(path: Path) -> list[dict]:
            result = mlx_whisper.transcribe(
                str(path), path_or_hf_repo=model, language=language,
                condition_on_previous_text=False, verbose=None,
            )
            return [{"start": s["start"], "end": s["end"], "text": s["text"]}
                    for s in result["segments"]]
        return run
    except ImportError:
        pass
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        die("Kein Whisper installiert. Auf dem Mac: pip install mlx-whisper")
    name = "large-v3-turbo" if model == DEFAULT_MODEL else model
    print(f"mlx-whisper nicht gefunden, nutze faster-whisper ({name}).")
    fw = WhisperModel(name, compute_type="int8")

    def run(path: Path) -> list[dict]:
        segments, _ = fw.transcribe(str(path), language=language,
                                    condition_on_previous_text=False, vad_filter=True)
        return [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    return run


def transcribe_chunks(chunks: list[tuple[Path, float]], backend) -> list[dict]:
    """Transkribiert alle Abschnitte; fertige werden aus dem Cache gelesen."""
    segments: list[dict] = []
    for i, (part, offset) in enumerate(chunks, 1):
        cache = part.with_suffix(".json")
        if cache.exists():
            local = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print(f"  Abschnitt {i}/{len(chunks)} (ab {fmt_ts(offset)}) ...", flush=True)
            local = backend(part)
            tmp = cache.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(local, ensure_ascii=False), encoding="utf-8")
            tmp.rename(cache)
        for seg in local:
            text = seg["text"].strip()
            if text:
                segments.append({"start": seg["start"] + offset,
                                 "end": seg["end"] + offset, "text": text})
    return drop_repeats(segments)


def drop_repeats(segments: list[dict], limit: int = 3) -> list[dict]:
    """Whisper hängt sich bei Stille manchmal auf und wiederholt einen Satz."""
    out: list[dict] = []
    run = 0
    for seg in segments:
        if out and seg["text"] == out[-1]["text"]:
            run += 1
            if run >= limit:
                continue
        else:
            run = 0
        out.append(seg)
    return out


# ---------------------------------------------------------------- Markdown

def is_heading(text: str) -> bool:
    return bool(HEADING_RE.match(text)) and len(text.split()) <= HEADING_MAX_WORDS


def build_markdown(segments: list[dict], title: str, timestamps: bool = True) -> str:
    lines = [f"# {title}", ""]
    para: list[str] = []
    para_start = 0.0
    prev_end: float | None = None

    def flush() -> None:
        if para:
            prefix = f"`[{fmt_ts(para_start)}]` " if timestamps else ""
            lines.extend([prefix + " ".join(para), ""])
            para.clear()

    for seg in segments:
        text = seg["text"]
        if is_heading(text):
            flush()
            lines.extend([f"## {text.rstrip('.')}", ""])
            prev_end = seg["end"]
            continue
        gap = seg["start"] - prev_end if prev_end is not None else 0.0
        long_enough = sum(len(p) for p in para) >= PARAGRAPH_CHARS
        ends_sentence = bool(para) and para[-1].rstrip("\"'»“”").endswith((".", "!", "?"))
        if para and (gap >= PARAGRAPH_GAP or (long_enough and ends_sentence)):
            flush()
        if not para:
            para_start = seg["start"]
        para.append(text)
        prev_end = seg["end"]
    flush()
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- Befehle

def transcribe(audio: Path, out: Path | None, speed: float, model: str,
               language: str | None, title: str | None, timestamps: bool,
               keep: bool) -> Path:
    need_ffmpeg()
    if not audio.exists():
        die(f"{audio} nicht gefunden.")
    out = out or audio.with_suffix(".md")
    workdir = audio.parent / f".{audio.stem}_work"
    workdir.mkdir(exist_ok=True)

    # Tempo gehört zum Cache: bei anderem --speed alles neu berechnen.
    meta = workdir / "meta.json"
    settings = {"speed": speed, "size": audio.stat().st_size}
    if meta.exists() and json.loads(meta.read_text()) != settings:
        shutil.rmtree(workdir)
        workdir.mkdir()
    meta.write_text(json.dumps(settings))

    normal = workdir / "normal.wav"
    if not normal.exists():
        print(f"Strecke Aufnahme von {speed:g}x auf Normaltempo ...")
        tmp = workdir / "normal.tmp.wav"
        restore_tempo(audio, tmp, speed)
        tmp.rename(normal)

    duration = audio_duration(normal)
    print(f"Buchlänge: {fmt_ts(duration)}. Suche Sprechpausen ...")
    cuts_file = workdir / "cuts.json"
    if cuts_file.exists():
        cuts = json.loads(cuts_file.read_text())
    else:
        cuts = plan_cuts(duration, find_silences(normal), CHUNK_SECONDS, CUT_WINDOW)
        cuts_file.write_text(json.dumps(cuts))
    chunks = split_audio(normal, cuts, workdir)

    print(f"Transkribiere {len(chunks)} Abschnitte ...")
    segments = transcribe_chunks(chunks, load_backend(model, language))

    out.write_text(build_markdown(segments, title or audio.stem, timestamps), encoding="utf-8")
    headings = sum(is_heading(s["text"]) for s in segments)
    words = sum(len(s["text"].split()) for s in segments)
    print(f"Fertig: {out} ({words} Wörter, {headings} Kapitelüberschriften)")
    if not keep:
        shutil.rmtree(workdir)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common_record(sp):
        sp.add_argument("--device", default=DEFAULT_DEVICE, help="Aufnahmegerät (Standard: %(default)s)")
        sp.add_argument("--speed", type=float, default=2.0, help="Abspieltempo im Player (Standard: 2)")
        sp.add_argument("--length", help="Buchlänge bei 1x, z. B. 10:23 (Std:Min) oder 10h23m; stoppt automatisch")

    def common_transcribe(sp):
        sp.add_argument("--model", default=DEFAULT_MODEL, help="Whisper-Modell (Standard: %(default)s)")
        sp.add_argument("--language", default="de", help="Sprache, z. B. de, en; 'auto' erkennt selbst")
        sp.add_argument("--title", help="Titel im Dokument (Standard: Dateiname)")
        sp.add_argument("--no-timestamps", action="store_true", help="keine Zeitstempel an den Absätzen")
        sp.add_argument("--keep-work", action="store_true", help="Zwischendateien behalten")

    r = sub.add_parser("record", help="Hörbuch aufnehmen")
    r.add_argument("output", type=Path, nargs="?", help="Zieldatei, z. B. buch.flac")
    r.add_argument("--list-devices", action="store_true", help="Audiogeräte anzeigen")
    common_record(r)

    t = sub.add_parser("transcribe", help="Aufnahme in Markdown umwandeln")
    t.add_argument("audio", type=Path)
    t.add_argument("-o", "--output", type=Path, help="Markdown-Datei (Standard: neben der Aufnahme)")
    t.add_argument("--speed", type=float, default=2.0, help="Tempo, mit dem aufgenommen wurde (Standard: 2)")
    common_transcribe(t)

    a = sub.add_parser("run", help="aufnehmen und danach transkribieren")
    a.add_argument("output", type=Path, help="Zieldatei der Aufnahme, z. B. buch.flac")
    common_record(a)
    common_transcribe(a)

    args = p.parse_args(argv)
    if not 0.5 <= getattr(args, "speed", 1.0) <= 4:
        die("--speed muss zwischen 0.5 und 4 liegen.")

    length = None
    if getattr(args, "length", None):
        try:
            length = parse_duration(args.length)
        except ValueError:
            die(f"Buchlänge '{args.length}' nicht verstanden. Beispiel: 10:23 oder 10h23m")

    if args.cmd == "record":
        if args.list_devices:
            return list_devices()
        if not args.output:
            die("Zieldatei fehlt, z. B.: record buch.flac")
        return record(args.output, args.device, args.speed, length)

    lang = None if args.language == "auto" else args.language
    if args.cmd == "run":
        if not length:
            die("'run' braucht --length, damit die Aufnahme von selbst endet.")
        record(args.output, args.device, args.speed, length)
        audio, out = args.output, None
    else:
        audio, out = args.audio, args.output
    transcribe(audio, out, args.speed, args.model, lang, args.title,
               not args.no_timestamps, args.keep_work)


if __name__ == "__main__":
    main()
