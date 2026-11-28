# audible2text

Nimmt ein Hörbuch beim (beschleunigten) Abspielen auf dem Mac auf und macht daraus eine
Markdown-Datei mit Kapiteln und Zeitstempeln. Es wird kein Kopierschutz umgangen: Aufgenommen
wird nur der Ton, den der Mac ohnehin ausgibt. Das Ergebnis ist für den eigenen Gebrauch gedacht.

Für macOS mit Apple Silicon (M1 oder neuer).

## Einmalige Einrichtung

```bash
brew install ffmpeg blackhole-2ch     # danach den Mac einmal neu starten
python3 -m venv ~/.venvs/a2t && source ~/.venvs/a2t/bin/activate
pip install mlx-whisper
```

Beim ersten Transkribieren lädt Whisper das Modell herunter (ca. 1,6 GB).

## Ein Buch aufnehmen und umwandeln

1. **Tonausgabe umstellen:** Systemeinstellungen → Ton → Ausgabe → **BlackHole 2ch**.
   Die Lautstärke auf Maximum stellen. Der Mac bleibt dabei stumm; das ist richtig so.
2. **Buch öffnen:** Im Browser die Audible-Bibliothek aufrufen, das Buch im Webplayer öffnen,
   an den Anfang springen, Tempo auf **2x** stellen, noch nicht starten.
3. **Aufnahme starten** (Buchlänge bei normalem Tempo angeben, hier 10 Std. 23 Min.):

   ```bash
   source ~/.venvs/a2t/bin/activate
   python audible2text.py run ~/Hoerbuecher/mein-buch.flac --length 10:23 --speed 2 --title "Mein Buch"
   ```

   Beim ersten Mal fragt macOS, ob das Terminal das Mikrofon nutzen darf: erlauben.
4. **Im Browser auf Play drücken.** Den Mac eingeschaltet und am Strom lassen; der Ruhezustand
   wird während der Aufnahme verhindert. Die Aufnahme endet von selbst, danach läuft die
   Transkription, und am Ende liegt `mein-buch.md` neben der Aufnahme.
5. Tonausgabe wieder auf die Lautsprecher zurückstellen.

## Vor dem ersten ganzen Buch: 10-Minuten-Test

```bash
python audible2text.py run test.flac --length 0:20 --speed 2
```

Das nimmt 10 Minuten auf (20 Buchminuten bei 2x). Kommt die Warnung „Die Aufnahme ist stumm“,
lief die Tonausgabe nicht über BlackHole. Stimmt der Text, kannst du auch `--speed 2.5` oder `3`
ausprobieren und vergleichen; je höher das Tempo, desto mehr Fehler bei Namen und Zahlen.

## Einzelschritte

```bash
python audible2text.py record --list-devices               # Gerätenamen anzeigen
python audible2text.py record buch.flac --length 10:23     # nur aufnehmen
python audible2text.py transcribe buch.flac --speed 2      # nur umwandeln
```

Nützliche Optionen für `transcribe` und `run`:

| Option | Wirkung |
|---|---|
| `--speed 2.5` | Tempo, mit dem abgespielt wurde; muss zum Player passen |
| `--language en` | Sprache des Buchs (Standard `de`, `auto` erkennt selbst) |
| `--no-timestamps` | Absätze ohne Zeitstempel |
| `--model mlx-community/whisper-large-v3-mlx` | größeres Modell: langsamer, bei hohem Tempo genauer |
| `--keep-work` | Zwischendateien behalten |

Eine abgebrochene Transkription macht beim nächsten Aufruf dort weiter, wo sie stand.

## Was im Ergebnis steht

- Die Zeitstempel (`[01:23:45]`) entsprechen der Hörposition im Buch bei normalem Tempo; damit
  findest du die Stelle in der Audible-App wieder.
- Kapitelüberschriften entstehen dort, wo der Sprecher sie ansagt („Kapitel 7“, „Prolog“ …).
  Bücher mit Kapiteln ohne Ansage bekommen keine Überschriften.
- Eigennamen und Fachbegriffe schreibt Whisper gelegentlich falsch.

## Hinweise

- Während der Aufnahme keinen anderen Ton abspielen (Videos, Anrufe), sonst landet er im Text.
- Mithören während der Aufnahme: im Programm „Audio-MIDI-Setup“ ein „Gerät mit mehreren
  Ausgängen“ aus Lautsprechern und BlackHole anlegen und als Ausgabe wählen.
- Die Aufnahme braucht etwa 50–100 MB pro aufgenommener Stunde.
