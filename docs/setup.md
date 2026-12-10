# Setting up the Galaxy Brain stand

The stand is one laptop with a touchscreen: visitors draw on the laptop's
screen, and the network animation plays on a TV plugged into it. These steps
use a Chromebook, where the server runs in its built-in Linux environment;
any other laptop with a touchscreen works the same way (see "Other laptops"
below).

If you only need one screen, use the website instead; it needs no setup:
https://icg-innovation.github.io/galaxy-brain/

## 1. What you need

- A laptop with a touchscreen, such as a Chromebook.
- A TV or monitor and an HDMI or USB-C to HDMI cable (optional).
- Internet access for the first setup only.

## 2. Turn on Linux (once)

1. Open **Settings → About ChromeOS → Developers → Linux development
   environment → Turn on**. On older ChromeOS this is under **Settings →
   Advanced → Developers**.
2. Accept the defaults; 10 GB of disk is plenty.
3. When it finishes, a **Terminal** window opens. Later, find it in the
   launcher by searching for "Terminal".

If the option is missing or greyed out, the Chromebook is managed and its
administrator has blocked Linux. Use the website instead.

## 3. Install Python and git (once)

The Linux environment is Debian. In the Terminal:

```bash
sudo apt update
```

```bash
sudo apt install -y python3 python3-venv python3-pip git
```

## 4. Install Galaxy Brain (once)

```bash
git clone https://github.com/icg-innovation/galaxy-brain.git ~/galaxy-brain
```

```bash
cd ~/galaxy-brain && python3 -m venv .venv && .venv/bin/pip install -e .
```

`python3 -m venv` is part of Python, so uv and virtualenv are not needed.

## 5. Start the exhibit (every time)

1. In the Terminal:

   ```bash
   cd ~/galaxy-brain && .venv/bin/galaxy-brain --port 8000
   ```

   Wait for `Uvicorn running on http://127.0.0.1:8000`. Leave this window
   open; Ctrl+C stops the server.
2. Plug in the TV. In **Settings → Device → Displays**, make sure "Mirror
   built-in display" is **off**, so the TV is a second screen.
3. Open a Chrome window at `http://localhost:8000/display`, drag it onto the
   TV, and press the full-screen key (□ with arrows, above 5 and 6) or F4.
4. Open another Chrome window (Ctrl+N) at `http://localhost:8000/` on the
   Chromebook's own screen and make it full screen too.

ChromeOS forwards `localhost` to Linux automatically. If the pages don't
load, use `http://penguin.linux.test:8000/` instead.

**Check it works:** draw something and tap **Send!**. The network should
animate on the TV and the step buttons should appear under the drawing.
**Show me an example** should also play an animation.

## 6. Touchscreen and locking the keyboard

The drawing page works with touch (and a stylus) with no setup: draw with a
finger, and tap **Send!**, **Undo**, **Clear** and the step buttons.

To stop visitors using the keyboard and trackpad:

- **Recommended: laptop mode with the keyboard covered.** Keep the
  Chromebook open as a laptop, so the TV stays a separate screen, and
  cover or block the keyboard and trackpad physically (a sheet of card, or
  a stand that sits over them).
- **Folded into tablet mode:** folding a convertible all the way back turns
  off its keyboard and trackpad, but ChromeOS then mirrors the TV instead of
  using it as a second screen. Plugging in a USB mouse (or a wireless mouse's
  receiver) usually switches ChromeOS back to an extended desktop while
  folded; hide the mouse out of reach. This depends on the device and
  ChromeOS version, so check it before the event.

Then lock the drawing page: tap the Galaxy Brain logo or the
"Draw a galaxy!" heading and choose **Start kiosk**. The page
stays full screen and asks before leaving. **End session** in the same menu
turns this off. See "The staff menu" below for the details.

The arrow keys step through the network stages on the TV window; with the
keyboard covered, use the step buttons on the touchscreen instead.

Stop the Chromebook sleeping during the event: **Settings → System
preferences → Power** (or **Settings → Device → Power**) → "When idle" →
**Keep display on**, and keep it plugged in.

## Other laptops

Any Windows, Mac or Linux laptop with a touchscreen can run the stand. Install
Python 3.9 or newer and git, then follow steps 4 and 5 in a terminal
(on Windows the commands use `.venv\Scripts\` instead of `.venv/bin/`).
Use Chrome or Edge for the two windows, and turn off screen sleep in the
laptop's power settings.

## The staff menu: start, lock, end

The drawing page has a **staff menu**: tap the Galaxy Brain logo or the
"Draw a galaxy!" heading at the top. It has:

- **Start kiosk:** full screen, and stays full screen (if someone swipes out,
  the next tap brings it back). The back gesture is blocked, and the browser
  asks before leaving the page. The setting is remembered, so a reloaded page
  stays in kiosk mode.
- **End session:** leaves full screen and turns all of that off.
- **Clear screen and history:** for rude drawings. Straight away removes the
  drawing on the TV, the "Previously classified" drawings and the drawing on
  this screen. Drawings waiting in the queue still play. Saved drawings are
  not deleted.
- **Reload page:** reloads without the "leave this page?" question.

**Show me an example** plays an example drawing on the TV straight away,
instead of waiting for the idle demo. It is ignored while a visitor's drawing
is playing.

After an answer, step buttons (Pixels, Edges, Shapes, Thinking, Deciding,
Answer) highlight and explain each stage of the network on the TV.

## Visitor drawings: saving and sorting them

The network learns best from real visitors' drawings, so every drawing sent is
saved as `data/visitor_log/<time>_<what the network said>.png` (a few
kilobytes each). Copy them off and clear the folder every so often.

1. **Put up the sign.** Print `handout/drawings-sign.pdf` and display it on the
   stand. Check with your institution's data protection guidance first; the
   sign says only the drawing is kept.
2. **If someone asks for their drawing to be deleted,** it is the newest file:

   ```bash
   ls -t ~/galaxy-brain/data/visitor_log | head -3
   ```

   ```bash
   rm ~/galaxy-brain/data/visitor_log/<file name>
   ```

3. **To stop saving drawings,** start the server with `--no-log-visitors`.
4. **Copy the drawings to the training computer.** On a Chromebook, open the
   Files app, go to **Linux files → galaxy-brain → data**, and copy
   `visitor_log` to a USB stick or Google Drive. Put it in `data/` on the
   training computer, then delete it from the stand.
5. **Sort them.** On the training computer, start the server and open
   `http://localhost:8000/label`. For each drawing, pick what the visitor was
   trying to draw (keys 1–7 work too, U undoes). Drawings move into
   `data/visitor_drawings/<class>/`; "Not sure / scribble" goes to
   `_unclear/` and is not used. The page shows what the network said at the
   time and, if the visitor pressed **Wrong answer?**, what they said they
   drew. Nothing is used for training until someone sorts it here.
6. **Retrain** (see the README). Training reads `data/visitor_drawings/`
   automatically. Visitor drawings are never committed to git.

To collect drawings of a chosen shape on purpose, start the server with
`--collect` and use the `/collect` page; they are saved under
`data/drawings/<class>/`.

## Updating

With the server stopped:

```bash
cd ~/galaxy-brain && git pull && .venv/bin/pip install -e .
```

Then start it again as in step 5 and reload both windows.

## Troubleshooting

- **`localhost:8000` won't load:** check the Terminal still says Uvicorn is
  running; try `http://penguin.linux.test:8000/`.
- **Nothing happens on the TV after Send!:** reload the display window, then
  the drawing page, and send again.
- **Stuck screen:** stop the server with Ctrl+C and start it again; the
  pages reconnect by themselves.
- **Clean the touchscreen** regularly. Smudges cause stray strokes.
- **The TV shows the same as the Chromebook:** turn off mirroring in
  **Settings → Device → Displays**. If the Chromebook is folded into tablet
  mode, ChromeOS forces mirroring; see step 6.
- **`git pull` fails with `gnutls_handshake() failed` or `SSL_ERROR_SYSCALL`:**
  the Chromebook is usually not really online. Open any website in Chrome; if
  the Wi-Fi shows a sign-in or "accept terms" page, complete it, then pull
  again.
- **No sound:** plugging in a TV sends all sound to it; pick the output under
  the clock menu's volume slider (**›**). The drawing window plays the
  sounds, starting after its first tap.
