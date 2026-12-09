# Galaxy Brain

**Draw a galaxy. Watch a brain think.**

**Play it in your browser: <https://icg-innovation.github.io/galaxy-brain/>**
· [What does Galaxy Brain look for?](https://icg-innovation.github.io/galaxy-brain/dreams.html)

An interactive outreach exhibit. A visitor draws a galaxy shape on a
touchscreen. A big TV then replays the neural network's forward pass in slow
motion: the drawing is read pixel by pixel, the edge- and shape-detecting
layers light up, the "thinking" neurons glow, and the network announces which
kind of galaxy it thinks was drawn and how sure it is.

| Class | How to draw it | Real example |
|---|---|---|
| Elliptical | an oval, maybe with inner contours | M87 |
| Spiral | centre blob plus 2 or more curving arms (barred spirals count too) | M51 (Whirlpool) |
| Edge-on disk | thin flat lens, often with a central bulge | M104 (Sombrero) |
| Ring | circle with a dot in the middle | Hoag's Object |

Two more outputs are left off the handout cards: a secret **cat**, and
**other**, trained on random blobs and scribbles. Any answer the network is
50% sure of or less is shown as "???". The verdict card shows a real Euclid
DR1 galaxy of the predicted type (see `scripts/fetch_euclid.py`).

Printable handouts live in `handout/`. `galaxy-cards.pdf` has two A4 pages
of A6 cards: page 1 is the four shape cards (print a few sets for the stand),
page 2 is four copies of the take-away explainer card (print as many as
needed). `drawings-sign.pdf` is an A4 sign for the stand saying visitor
drawings are kept (see docs/pi-setup.md). `galaxy-zoo.pdf` is a two-page A5 explainer about Galaxy Zoo, Euclid
and Portsmouth (print double-sided). `how-it-works.pdf` is a two-page A5 explainer of
how the network works and learned, for interested visitors (print double-sided). `rse-poster.pdf` is an A1 landscape poster (draft: the CAST and disaster-response
panels are placeholders) on how the ICG research software engineers apply the same
methods in other fields. The kiosk TV also shows the four shapes
with real Euclid photos while idle, so the shape cards are optional.
`handout/example-shapes.png` shows examples of the training sketches for each
galaxy shape.

## How it works

```
touchscreen ──draw──► server (Raspberry Pi) ──activations──► TV display
  /                   preprocess → ONNX model              /display
                      ◄────────── "done" (unlocks touchscreen) ─┘
```

The tablet and TV are ordinary web pages (plain HTML and JavaScript, no
framework): the tablet draws on an HTML canvas, and the TV draws the whole
animation itself on another canvas. Both stay connected to a small Python
server on the Pi (or Chromebook) over a WebSocket, so the server can push
messages to either page at any time.

When a visitor presses Send:

1. The tablet sends the drawing to the server as a PNG.
2. The server crops it to the ink, pads it to a square and shrinks it to
   28×28 pixels.
3. The server runs the network on the CPU with ONNX Runtime, which takes a few
   milliseconds even on a Pi.
4. It sends the TV what every layer produced, not just the answer, and the TV
   animates those real values layer by layer.

The website version has no server: the same model file runs in the visitor's
browser with ONNX Runtime Web, so drawings never leave their device.

The network is our own. It is written in PyTorch from standard layer types
(`Conv2d`, `MaxPool2d`, `Linear`), but every weight, including every
convolutional filter, is trained from scratch on this project's data; nothing
is pretrained or downloaded. The "edge spotters" and "shape spotters" on the
TV are whatever patterns training found useful. Training (see
[Training](#training)) runs on a laptop in minutes and exports
`model/galaxy_brain.onnx`, a file of about 114 KB committed to git, so the Pi
gets a new model with `git pull` and needs ONNX Runtime but not PyTorch.

- **Server** (`src/galaxy_brain/server.py`): a FastAPI app that serves the
  pages and runs the model with ONNX Runtime. All pages talk over one
  WebSocket (`/ws`). Drawings from several tablets queue and play in turn; a
  tablet stays locked while its drawing animates, and unlocks when the display
  reports it has finished, or after 25 s. It also saves visitor drawings and
  serves the `/label` sorting page.
- **Model** (`src/galaxy_brain/model.py`): a deliberately tiny CNN whose every
  unit is shown on screen. Input 28×28 → conv 8 → conv 16 → dense 32 → 24 → 16 → 12 → 6
  outputs (elliptical, spiral, edge-on, ring, cat and "???"). The ONNX export
  returns every layer's activations.
- **Preprocessing** (`src/galaxy_brain/preprocess.py`): shared by training and
  the server. It crops to the ink, pads to a square, and shrinks to 28×28.
- **Display** (`web/js/display.js`): renders on a canvas, left to right at
  1920×1080 on wide screens and top to bottom at 1080×1920 on tall ones
  (portrait monitors, phones held upright, narrow side-by-side windows),
  chosen from the screen's shape. Lines between thinking neurons are worked
  out for each drawing: orange for the inputs that pushed a neuron on, purple
  for the one that pushed it off hardest (activation × weight, using the full
  weights exported in `meta.json`). Activations use the inferno colour map, which is perceptually uniform
  and colour-blind safe. When nobody has drawn for 15 s, it plays demo runs on
  a loop (attract mode).

## Quick start (laptop)

```bash
uv venv .venv && uv pip install --python .venv -e ".[train,test]"
.venv/bin/galaxy-brain --collect
```

Open <http://127.0.0.1:8000/display> in one window and
<http://127.0.0.1:8000/> in another, then draw. Or open
<http://127.0.0.1:8000/play> for the one-window version.

## Training

The model learns from four sources:

- procedurally generated sketches of every class (`src/galaxy_brain/synth.py`)
- crude tracings of real Euclid DR1 galaxies labelled by Zoobot
  (`training_data/traced/`, made by `scripts/trace_euclid.py`)
- real people's doodles from Google's Quick, Draw! dataset (CC BY 4.0): cats,
  and everyday objects for "???" (see `training_data/README.md`)
- drawings collected on the `/collect` page

Training into the default `model/` folder also remakes the website's "What does it look
for?" pictures (`dreams.html`, made by `src/galaxy_brain/dreams.py` with activation
maximisation), so they always match the shipped network.

15% of the real drawings are held back, and training reports accuracy on them
as well as on synthetic sketches. To add your own drawings:

1. Run the server with `--collect` and open <http://127.0.0.1:8000/collect>
   on the touchscreen.
2. Pick a class, draw it, and press Save. Drawings go to
   `data/drawings/<class>/`, which git ignores. Aim for a few hundred per
   class, from many different people.
3. Retrain and export (about ten minutes on a laptop CPU):
   ```bash
   .venv/bin/galaxy-brain-train          # writes model/galaxy_brain.onnx + meta.json
   ```
   Runs vary by chance, so for a network to ship, train several and keep the
   best: `.venv/bin/galaxy-brain-train --epochs 40 --runs 4`. It prints a table
   of every run, exports the winner and keeps the rest in `data/runs/`. The
   winner is picked on half the held-out real drawings and the table's
   accuracies come from the other half.
   Collected drawings are re-augmented every epoch with rotation, flips,
   scaling and stroke thickness. Synthetic sketches stay in the mix so every
   class remains covered. Training drawings are also roughened (blur, gaps,
   stray marks) and the loss uses label smoothing, so the network hedges
   on messy drawings instead of being confidently wrong.
4. Commit `model/`, pull it onto the Pi, and rerun the "Publish web
   version" workflow to update the website. The Pi never needs PyTorch.

The reported accuracy is measured on held-out *synthetic* sketches. Before
trusting the model at an event, check it against drawings from people who
were not in the training set.

## Web version

`/play` (and the static web build) puts the drawing pad and the network display
side by side in one browser window. Visitors can choose **Watch it think**
(the full slow-motion run) or **Instant answer**. The network runs in the
browser with ONNX Runtime Web, so drawings are never uploaded and no server
is needed:

```bash
.venv/bin/python scripts/build_static.py          # writes site/
python3 -m http.server -d site 8124               # preview at http://127.0.0.1:8124
```

`.github/workflows/pages.yml` builds and publishes `site/` with GitHub Pages
when run by hand from the Actions tab. It needs Pages enabled, with "GitHub
Actions" as the source. On a private repository that needs a paid GitHub plan.

## Raspberry Pi deployment

Hardware: a Pi 5 driving two HDMI outputs, with a USB-HID touchscreen and a
TV. Extra tablets can join over Wi-Fi as more drawing screens; their drawings
queue for the TV. Full step-by-step stand setup, event checklist and
troubleshooting:
**[docs/pi-setup.md](docs/pi-setup.md)**.

The same two-window setup also runs on a Chromebook, with the server in its
Linux environment: **[docs/chromebook-setup.md](docs/chromebook-setup.md)**.

## Options

| Flag | Purpose |
|---|---|
| `--collect` | enable the `/collect` page for gathering training drawings |
| `--log-visitors DIR` | where visitor drawings are saved (default `data/visitor_log/`; put up the consent sign) |
| `--no-log-visitors` | don't save visitor drawings |
| `--label DIR` | drawings to sort on the `/label` page (default `data/visitor_log/`) |
| `--model DIR` | use a different exported model |
| `--port N` / `PORT=N` | listening port (default 8000) |
| `-v` | debug logging |

## Verdict-card images

`scripts/fetch_euclid.py` picks the clearest examples of each class from the
Euclid DR1 Zoobot morphology catalogue, cuts them out of the MER mosaics
(VIS, NISP Y and H) and saves colour JPEGs with a `credits.json`. It needs
`astroquery`.

DR1's Zoobot ring column is empty, so ring galaxies come from
`scripts/find_rings.py`, which scores face-on disks for ring-like light and
writes a contact sheet. The rings confirmed by eye are listed in
`training_data/rings_confirmed.json` (object IDs, positions and scores); they
are traced for training and passed to `fetch_euclid.py --from-json` for
photos. The cat photos (Cosmo and Smokey) are in `assets/galaxies/cat/`.

## Tests

```bash
.venv/bin/python -m pytest
```

## Licence

GPL-3.0-or-later.
