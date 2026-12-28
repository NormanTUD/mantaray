# MANTA

<p align="center">
  <img src="docs/assets/manta_ray_cc_by_sa_4.jpg" width="240" alt="Ein majestätischer Mantarochen (Manta birostris) im blauen Wasser">
</p>

<p align="center">
  <strong>Ein lebender Atlas der Transformergeometrie</strong><br>
  Vietoris–Rips-Manigfaltigkeiten kleiner Sprachmodelle – Schicht für Schicht, im Browser.
</p>

<p align="center">
  <img src="docs/screenshots/01_manifold_real.png" width="900" alt="MANTA mit echtem DistilGPT-2-Lauf: Manifold, 3D-Grid und Token-Labels">
</p>

<p align="center">
  <em>Den Mantarochen gewidmet – aus persönlicher Liebe und tiefem Respekt.</em>
</p>

Dieses Werkzeug ist eine Verbeugung vor den Mantarochen. Ihre flügelartigen Brustflossen
bewegen sich mit einer Eleganz, die man kaum in Worte fasst; sie ziehen durch tiefes Wasser,
als würde der Raum selbst unter ihnen atmen. Genau diese Bewegung war die Inspiration für
MANTA: eine Wolke aus Token-Punkten, die durch die Schichten eines Transformers wandert,
sich faltet, öffnet und einen Vietoris–Rips-Komplex bildet, der aussieht wie ein lebendiger
Flügel. Der synthetische Kontrollfall ist deshalb bewusst flügelartig gebaut – aber die
erste Ansicht ist immer ein **echtes Modell**, kein gestelltes Bild.

## Das exportierte GIF

Dieses GIF wurde direkt aus der Website exportiert – über **Export → GIF** in der
Transportleiste (Taste `G` öffnet das Menü), aus einem echten **TinyStories-8M**-Lauf
(GPT-Neo, 8 Schichten, 256d; Prompt: *„A little manta ray named Momo danced in the waves
with her friends.“*, PCA). Das winzige Modell wurde unter anderem wegen seiner breiten,
flügelartigen Manifold-Form gewählt; mit β₁ bis 3 und 55 Flächen im mittleren Snapshot
sieht der Rips-Komplex dort am ehesten wie ein Mantarochen aus. Der Export läuft
vollständig lokal im Browser: 960 × 600 px, 20 fps, bis zu 132 Frames, 256er-Globalpalette
ohne Dithering, sanfte Kamera-Drehung und mehr Rand für Manifold und Labels. Die Caption
zeigt nur die aktuelle Schicht (z. B. „Schicht 4“), keine Pfeile.

<p align="center">
  <img src="docs/screenshots/05_manifold_real.gif" width="820" alt="Aus MANTA exportiertes animiertes GIF: TinyStories-8M-Manifold morpht vorwärts durch die Schichten">
</p>

> Der View läuft nur in eine Richtung: vom Embedding bis zur letzten Schicht. Danach bleibt
> er stehen; ein erneuter Klick auf Play startet den Flug wieder von vorn. Slider und
> Schicht-Ticks erlauben manuelles Erkunden.

## Was MANTA macht

- **Echte kleine Transformer, lokal auf der CPU.** DistilGPT-2, GPT-2, Pythia, OPT,
  SmolLM2, Qwen2.5 und winzige TinyStories-Modelle (1M/8M) – alles über Hugging Face, ohne GPU.
- **Satz rein, Geometrie raus.** Jeder Token wird zu einem Punkt pro Schicht; die
  Hidden States werden L2-normalisiert, zentriert, pro Schicht auf RMS 1 skaliert und in
  3D projiziert.
- **Morph nur vorwärts.** Catmull-Rom-Interpolation zwischen den Schicht-Snapshots, sanft
  und ohne Rückwärtspendeln.
- **Fixes virtuelles Zentrum.** Der Schwerpunkt jeder Schicht bleibt bei `(0, 0, 0)`;
  die Kamera kreist um den Ursprung, und ein angedeutetes 3D-Gitter (Boden + Rückwand)
  gibt Räumlichkeit, ohne den Blick zu verstellen.
- **Vietoris–Rips-Komplex live.** Kante bei `d ≤ ε`, Dreieck sobald alle drei Kanten
  `≤ ε`; β₀ und β₁ werden im Browser exakt über GF(2)-Ränge berechnet. Atmen moduliert
  ε optional um ±5,5 %.
- **Echte Forschungsdaten, live berechnet.** Intrinsische Dimension (TwoNN), effektiver
  Rang, Anisotropie, Logit-Lens-Entropie, H₁-Persistenz, H₁-Barcode und die Top-5 der
  nächsten-Token-Verteilung – pro Schicht, aus genau diesem Lauf.
- **Literatur zum Anfassen.** Sechs publizierte Befunde (u. a. Ethayarajh 2019,
  Valeriani et al. 2023, nostalgebraist 2020) als Kontextkarten im Panel.
- **Export als Video oder GIF.** **Video** liefert Truecolor mit 30 fps (WebM/MP4 über
  `MediaRecorder`, 1280 px lange Kante, smooth auf hardwarebeschleunigten Browsern);
  **GIF** liefert 960 × 600 px, 20 fps, bis zu 132 Frames und eine 256er-Globalpalette ohne Dithering – mit
  Labels, Schicht-Caption, Grid und Manifold, so wie im Browser.
- **Synthetischer Kontrollfall.** Ein deterministischer Flügel aus Seed + Prompt, ohne
  Gewichte, ohne Download – als Nullvergleich und für den `--demo`-Modus.
- **CLI-Debug.** Das Terminal sagt fortlaufend, was passiert: Modus, Cache, geladene
  Dateien, Forward-Pass, Projektion, Topologie, β-Zahlen und Metriken.

## Schnellstart

Der Hauptartikel ist eine einzige, sich selbst installierende Datei:
[`manta_manifold.py`](manta_manifold.py).

```bash
# Mit uv: Abhängigkeiten installieren sich selbst, dann startet der lokale Server
uv run manta_manifold.py

# Oder als normales Python-Skript (startet bei fehlenden Paketen automatisch per uv neu)
python3 manta_manifold.py

# Sofort ausprobieren, ohne Modell-Download und ohne PyTorch
python3 manta_manifold.py --demo

# oder über uv (installiert alle Abhängigkeiten aus dem Skriptkopf)
uv run manta_manifold.py --demo
```

> `--demo` selbst braucht nur `numpy`, `scipy` und `scikit-learn`; `uv run` installiert
> anhand des Skriptkopfs trotzdem alle gelisteten Pakete.

Beim ersten echten Lauf wird das Standardmodell **DistilGPT-2** (~353 MB) von Hugging Face
geladen und danach im Speicher gehalten. Der Browser öffnet sich automatisch; mit
`--no-browser` bleibt es beim Terminal-Link. Weitere Optionen:

| Option | Bedeutung |
| --- | --- |
| `--host`, `--port` | Bind-Adresse und Startport (Standard `127.0.0.1:8765`; belegt → nächster freier Port) |
| `--no-browser` | Browser nicht automatisch öffnen |
| `--demo` | Nur synthetische Kontrollfälle, keine Gewichte, kein PyTorch nötig |
| `--verbose` | HTTP-Request-Logs, Dateipfade, Tracebacks |
| `--no-bootstrap` | Nicht automatisch per uv neu starten |

### Exportieren: Video oder GIF

1. Lauf mit gewünschtem Modell, Prompt und Projektion öffnen.
2. **Labels** ist standardmäßig **an**; über den Schalter *Labels* im Panel lässt es sich
   ausblenden – beide Exporte übernehmen den aktuellen Zustand.
3. Auf **Export** in der Transportleiste klicken (oder `G` drücken) und wählen:
   - **Video · WebM/MP4** – 1280 px lange Kante, 30 fps, Truecolor, sanfte Kamera-Drehung.
     Der Browser nimmt den View in Echtzeit über `MediaRecorder` auf (VP9/VP8, sonst
     H.264/MP4, falls verfügbar). Auf hardwarebeschleunigten Browsern ist das der
     smoothste Export; er hat keine 256-Farben-Grenze.
   - **GIF · 256 Farben** – 960 × 600 px, 20 fps, bis zu 132 Frames, 256er-Globalpalette
     aus vier Schichten, ohne Dithering. Universell kompatibel, aber naturgemäß auf 256
     Farben begrenzt.
4. Beide Exporte rendern den Flug vom Embedding bis zur letzten Schicht, brennen Labels
   und Schicht-Caption ein, geben Manifold und Text mehr Rand (Kamera 16 % weiter weg,
   dezenter Orbit) und laden `manta_<modell>_seed<seed>_<projektion>.<ext>` herunter.
   Nichts wird hochgeladen.

## Screenshots

| | |
| --- | --- |
| <img src="docs/screenshots/01_manifold_real.png" width="440" alt="Manifold-Ansicht mit echtem DistilGPT-2"> **01 · Echter DistilGPT-2-Lauf** – Manifold, 3D-Gitter, Labels, fixiertes Zentrum. | <img src="docs/screenshots/02_research_real.png" width="440" alt="Feldnotizen mit Logit-Lens-Kurve"> **02 · Feldnotizen** – Logit-Lens-Kurve, β-Zahlen, nächste-Token-Verteilung. |
| <img src="docs/screenshots/03_synthetic_control.png" width="440" alt="Synthetischer Kontrollfall mit H1-Barcode"> **03 · Synthetischer Kontrollfall** – bewusst gebauter Flügel mit H₁-Kurve und Barcode. | <img src="docs/screenshots/04_mobile.png" width="220" alt="MANTA auf dem Smartphone"> **04 · Mobil** – derselbe View auf 390 × 844. |

Die Screenshots 01–04 wurden mit `tools/capture_screenshots.py` aus echten Läufen erzeugt
(DistilGPT-2 über den NumPy-GPT-2-Fallback der Testumgebung); das exportierte GIF in
Abschnitt „Das exportierte GIF“ stammt aus einem TinyStories-8M-Lauf über den
NumPy-GPT-Neo-Fallback. Mit PyTorch laufen dieselben Forward-Pässe über Transformers.

## Modelle und Projektionen

| Modell | Parameter | Schichten | Hidden | Hinweis |
| --- | ---: | ---: | ---: | --- |
| `roneneldan/TinyStories-1M` | 1M | 8 | 64 | extrem winzig, GPT-Neo, Kindergeschichten |
| `roneneldan/TinyStories-8M` | 8M | 8 | 256 | sehr leicht, GPT-Neo, Kindergeschichten; GIF-Modell |
| `distilgpt2` | 82M | 6 | 768 | Standard; schneller Einstieg |
| `EleutherAI/pythia-70m-deduped` | 70M | 6 | 512 | Interpretierbarkeits-Liebling |
| `gpt2` | 124M | 12 | 768 | klassische Referenz |
| `facebook/opt-125m` | 125M | 12 | 768 | OPT mit eigener finaler LayerNorm |
| `EleutherAI/pythia-160m-deduped` | 160M | 12 | 768 | 12 Schichten, 768d |
| `HuggingFaceTB/SmolLM2-135M` | 135M | 30 | 576 | tiefer Morph-Parcours |
| `Qwen/Qwen2.5-0.5B` | 0.5B | 24 | 896 | größer, erster Lauf braucht Geduld |
| `synthetic` | – | 12 | 64 | Kontrollfall ohne Gewichte |

Der **NumPy-Fallback** (ohne PyTorch) unterstützt die GPT-2-Familie sowie TinyStories
(GPT-Neo) und lädt bei Bedarf auch `pytorch_model.bin` ohne Torch.

**Projektionen in 3D**

- **PCA · gemeinsame Basis** – eine 3D-Basis für alle Schichten (Default).
- **PCA · pro Schicht** – eigene Hauptebene je Schicht, per orthogonalem Procrustes an die
  Vorschicht ausgerichtet.
- **Kernel-PCA (RBF)**, **Isomap** (geodätisch), **MDS** (metrisch),
  **Laplacian Eigenmaps** (Spectral Embedding) – je Schicht gefittet und Procrustes-aligniert.
- **Random Projection** – seed-gesteuerte orthogonale Kontrollprojektion.

Bei entarteten Nachbarschaftsgraphen fällt eine Schicht automatisch auf PCA zurück; der
Lauf zeigt das als Hinweis-Pill.

## Was die Feldnotizen wirklich berechnen

Alle Zahlen entstehen aus dem aktuellen Lauf – keine Deko-Daten.

- **β₀ / β₁ / F** – Inseln, unabhängige Schleifen und Dreiecke des Rips-Komplexes bei
  aktueller Schwelle ε. β₀ aus Union-Find, β₁ = E − V + β₀ − rank<sub>GF(2)</sub>(∂₂).
- **H₁-Persistenz** – Summe der endlichen H₁-Balkenlängen der vollen Filtration bis zur
  2-Skeleton (Tetraeder würden H₁ nicht verändern). Der Barcode zeigt die längsten Balken
  der aktuellen Schicht.
- **Intrinsische Dimension** – TwoNN-Schätzer auf den zentrierten Hidden States. Bei
  höchstens 32 Tokens ist er bewusst noisy; relative Schicht-Trends lesen, keine
  Populationswerte.
- **Effektiver Rang** – exp(Entropie der normierten Kovarianz-Eigenwerte).
- **Anisotropie** – mittlere paarweise Kosinusähnlichkeit der rohen Hidden States.
- **Logit-Lens-Entropie** – Entropie der nächste-Token-Verteilung, wenn finale Norm plus
  Unembedding auf jede Zwischenschicht angewendet werden.
- **Nächstes Token** – Top-5 und Entropie aus den finalen Logits.

## Torus-Check: Was bei echten Modellen passiert

Die erste Fassung zeigte beim Öffnen eine synthetische Vorschau – die war bewusst
flügelartig gebaut und wirkte dadurch schnell wie ein Torus. Das war ein irreführender
erster Eindruck. Zwei Dinge wurden daraufhin geändert und geprüft:

1. **Die Startansicht ist jetzt ein echtes Modell** (bzw. im `--demo`-Modus der klar
   benannte synthetische Kontrollfall). Der synthetische Flügel ist offener und weniger
   symmetrisch; er ist als Kontrollfall gekennzeichnet.
2. **Echte DistilGPT-2-Läufe über mehrere Prompts** zeigen keine wiederkehrende
   Torusform. Gemessen wurde unter anderem:
   - Default-Prompt: β₁ @ ε₀ über die 7 Snapshots `[1, 2, 1, 1, 0, 0, 0]`,
     H₁-Gesamtpersistenz 0,089–0,309, Anisotropie 0,56–0,97.
   - Andere Prompts liefern andere Betti-Verläufe und H₁-Persistenzen – im Test deutlich
     weniger Schleifen bis hin zu durchgehend 0.
   - Die letzte Schicht kollabiert oft auf nahezu eine Linie (93–99 % der Varianz in PC1),
     während frühe und mittlere Schichten breiter streuen. Das ist genau die
     Expandieren-und-Kontrahieren-Signatur, die Valeriani et al. (2023) beschreiben.
3. **Der NumPy-GPT-2-Fallback wurde stichprobenartig gegen Transformers.js/ONNX
   (distilgpt2) geprüft**: bekannte Tendenzen wie „…grass is“ → „ green“ oder
   „Paris is the capital of“ → „ the …“ stimmen überein. DistilGPT-2 ist schlicht ein
   kleines, schwaches Modell – kein Grund, an der Pipeline zu zweifeln.

## CLI-Debug

MANTA erzählt im Terminal, was es tut. Beispiel eines echten Laufs:

```text
[manta 21:21:37] Anfrage: Modell=distilgpt2 · Projektion=pca · Seed=42 · Prompt='The manta ray glides through the deep blue ocean like a living wing.'
[manta 21:21:37] NumPy-GPT-2-Fallback · lade Dateien für 'distilgpt2' · Cache: /home/…/.cache/huggingface
[manta 21:21:37]   Hugging Face: distilgpt2/config.json …
[manta 21:21:38]     → config.json (0.0 MB, 0.55s)
[manta 21:21:38]   Hugging Face: distilgpt2/tokenizer.json …
[manta 21:21:38]     → tokenizer.json (1.4 MB, 0.15s)
[manta 21:21:38]   Hugging Face: distilgpt2/model.safetensors …
[manta 21:21:38]     → model.safetensors (352.8 MB, 0.14s)
[manta 21:21:39]   NumPy-GPT-2 bereit (1.67s) · 6 Schichten · 768d · 12 Heads · 88.2M Parameter
[manta 21:21:39] Tokens (16): The · m · anta · ray · gl · ides · through · the · deep · blue · ocean · like · a · living · wing · .
[manta 21:21:39] Forward-Pass: 16 Tokens durch distilgpt2 (NumPy-GPT-2, CPU) …
[manta 21:21:40]   Forward fertig (0.72s) · 7 Hidden-State-Snapshots · 768d
[manta 21:21:40]   Logit-Lens: verfügbar · Top-1 nächstes Token: 'The' (13.9 %)
[manta 21:21:40] Projektion: pca · 16 Punkte × 7 Snapshots …
[manta 21:21:40]   Projektion fertig (0.33s) · dmax=3.110 · ε₀=0.794 (26 %) · extent=2.11
[manta 21:21:40]   Topologie fertig · H₁-Persistenz 0.089–0.309 · β₁@ε₀ max 2
[manta 21:21:40] Fertig in 3281 ms · DistilGPT-2 · 16 Tokens · 7 Ebenen · Reduktion pca
[manta 21:21:40]   Topologie @ε₀: β₀=[2, 2, 2, 2]… β₁=[1, 2, 1, 1]… · H₁-Persistenz 0.089–0.309
[manta 21:21:40]   Metriken: intrinsische Dim 5.51–15.00 · Anisotropie 0.56–0.97
[manta 21:21:40]   Nächstes Token: 'The' 13.9 %, 'It' 13.8 %, '␣' 13.3 % · Entropie 4.522 nats
```

Mit `--verbose` kommen HTTP-Request-Logs, volle Dateipfade und Tracebacks dazu. Der
Ladebildschirm im Browser zeigt dieselben Stufen als echten Fortschritt – keine
Endlosschleife aus Floskeln.

## Wissenschaftlicher Hintergrund

- **Ghrist (2008)**, *Barcodes: The persistent topology of data* – persistente Homologie
  einer Vietoris–Rips-Filtration liest H₀ und H₁ über alle Distanzskalen.
  [doi:10.1090/S0273-0979-07-01191-3](https://doi.org/10.1090/S0273-0979-07-01191-3)
- **Ethayarajh (2019)**, *How Contextual are Contextualized Word Representations?* –
  Anisotropie und Kontextspezifität in ELMo, BERT und GPT-2.
  [arXiv:1909.00512](https://arxiv.org/abs/1909.00512)
- **Valeriani, Doimo, Cuturello, Laio, Ansuini, Cazzaniga (2023)**, *The geometry of hidden
  representations of large transformer models* – intrinsische Dimension expandiert, dann
  kontrahiert sie; semantische Information am Ende des ersten Peaks.
  [arXiv:2302.00294](https://arxiv.org/abs/2302.00294)
- **nostalgebraist (2020)**, *interpreting GPT: the logit lens* – finale Norm plus
  Unembedding auf Zwischenschichten.
  [LessWrong](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- **Tenney, Das, Pavlick (2019)**, *BERT Rediscovers the Classical NLP Pipeline* –
  linguistische Verarbeitungsschritte in geordneter Schichtfolge.
  [arXiv:1905.05950](https://arxiv.org/abs/1905.05950)
- **Gurnee & Tegmark (2023)**, *Language Models Represent Space and Time* – lineare
  Repräsentationen räumlicher und zeitlicher Koordinaten in Llama-2.
  [arXiv:2310.02207](https://arxiv.org/abs/2310.02207)

**Caveats.** Jede 3D-Projektion verzerrt. Hohe ε kollabieren den Rips-Komplex zu einem
Simplex. Ein Satz mit ≤ 32 Tokens ist keine Population; TwoNN und H₁ sind entsprechend
klein-N-noisy. Die Literaturkarten sind publizierte Befunde, keine auf dieses Modell
kalibrierten Sollwerte.

## Projektstruktur

```text
manta_manifold.py          # fertiges, eigenständiges Skript (aus src/ gebaut)
src/
  core.py                  # Backend: Modelle, Hidden States, Projektion, PH, HTTP, CLI
  body.html, style.css     # UI-Markup und Gestaltung
  app_00_gifenc.js         # eingebettetes gifenc (MIT)
  app_01_core.js …         # WebGL-Renderer, Topologie, Forschungspanel, GIF-Export, Events
  build.py                 # baut src/ → manta_manifold.py
tools/
  capture_screenshots.py   # erzeugt die Screenshots und das Real-Modell-GIF
docs/
  assets/                  # CC-lizenziertes Mantarochen-Logo
  screenshots/             # Screenshots + exportiertes GIF
```

Nach Änderungen in `src/`:

```bash
python3 src/build.py
```

## Lizenz, Bildnachweis und Dank

- **Code:** GPL-2.0 (siehe [LICENSE](LICENSE)).
- **Logo / Mantarochen-Foto:** „Giant Manta AdF“ von **Arturo de Frias Marques**,
  lizenziert unter [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Giant_Manta_AdF.jpg)
  (1280-px-Thumbnail, unverändert übernommen). Das Foto steht unter CC BY-SA 4.0 und ist
  nicht Teil des Quellcodes.
- **GIF-Encoding:** [gifenc](https://github.com/mattdesl/gifenc) v1.0.3 von Matt DesLauriers,
  MIT-Lizenz; eingebettet in `src/app_00_gifenc.js` und `manta_manifold.py`.
- **Dank:** an die Mantarochen – für jede Flosse, jeden Flug, jede stille Bewegung durch
  tiefes Blau. Und an alle, die offene Modelle, offene Daten und offene Wissenschaft
  möglich machen.
