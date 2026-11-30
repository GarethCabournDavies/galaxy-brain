# Running Galaxy Brain on a Chromebook

A Chromebook can run the two-window exhibit: the drawing page on its own
touchscreen, and the network animation on a TV plugged into it. The server
runs in the Chromebook's built-in Linux environment.

If you only need one screen, use the website instead; it needs no setup:
https://icg-innovation.github.io/galaxy-brain/

## 1. What you need

- A Chromebook with a touchscreen. A convertible (the screen folds all the
  way back) is best, because folding it turns the keyboard off (see step 6).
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
cd ~/galaxy-brain && python3 -m venv .venv && .venv/bin/pip install -r requirements-pi.txt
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

- **Convertible Chromebook:** fold the screen all the way back, into tablet
  mode. ChromeOS turns off the keyboard and trackpad while it is folded.
  Stand it as a tent or lay it flat.
- **Laptop-only Chromebook:** ChromeOS cannot turn the keyboard off. Use
  the staff menu's kiosk mode (below) so the page stays full screen, and
  cover or block the keyboard physically, e.g. a sheet of card or a stand
  that sits over it.

Then lock the drawing page: press and hold the Galaxy Brain logo or the
"Draw a galaxy!" heading for 3 seconds and choose **Start kiosk**. The page
stays full screen and asks before leaving. **End session** in the same menu
turns this off. See "Tablet sessions" in [pi-setup.md](pi-setup.md) for the
details.

The arrow keys step through the network stages on the TV window, but with
the keyboard folded away use the step buttons on the touchscreen instead.

Stop the Chromebook sleeping during the event: **Settings → System
preferences → Power** (or **Settings → Device → Power**) → "When idle" →
**Keep display on**, and keep it plugged in.

## Updating

With the server stopped:

```bash
cd ~/galaxy-brain && git pull && .venv/bin/pip install -r requirements-pi.txt
```

Then start it again as in step 5 and reload both windows.

## Troubleshooting

- **`localhost:8000` won't load:** check the Terminal still says Uvicorn is
  running; try `http://penguin.linux.test:8000/`.
- **Nothing happens on the TV after Send!:** reload the display window, then
  the drawing page, and send again.
- **The TV shows the same as the Chromebook:** turn off mirroring in
  **Settings → Device → Displays**.
