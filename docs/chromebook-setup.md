# Running Galaxy Brain on a Chromebook

A Chromebook can run the two-window exhibit: the drawing page on its own
touchscreen, and the network animation on a TV plugged into it. The server
runs in the Chromebook's built-in Linux environment.

If you only need one screen, use the website instead; it needs no setup:
https://icg-innovation.github.io/galaxy-brain/

## 1. What you need

- A Chromebook with a touchscreen (or a separate tablet to draw on, see
  step 6).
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
3. Open a Chrome window at `http://localhost:8000/display?sound=draw`, drag
   it onto the TV, and press the full-screen key (□ with arrows, above 5 and
   6) or F4. `?sound=draw` makes the drawing window play the sounds: Chrome
   only plays sound in a window someone has tapped, and visitors tap that one.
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

If neither works, use the Chromebook only as the server and TV screen, out
of visitors' reach, and let them draw on a tablet over Wi-Fi:

1. Start the server with `--host 0.0.0.0`:

   ```bash
   cd ~/galaxy-brain && .venv/bin/galaxy-brain --host 0.0.0.0 --port 8000
   ```

2. In **Settings → About ChromeOS → Developers → Linux development
   environment → Port forwarding**, add port 8000 (TCP) and turn it on.
3. Find the Chromebook's IP address in **Settings → Network** (tap the
   connected network).
4. On the tablet, on the same Wi-Fi, open `http://<chromebook-ip>:8000/`.
   Lock it as described in "Tablet sessions" in [pi-setup.md](pi-setup.md).

Then lock the drawing page: tap the Galaxy Brain logo or the
"Draw a galaxy!" heading and choose **Start kiosk**. The page
stays full screen and asks before leaving. **End session** in the same menu
turns this off. See "Tablet sessions" in [pi-setup.md](pi-setup.md) for the
details.

The arrow keys step through the network stages on the TV window; with the
keyboard covered, use the step buttons on the touchscreen instead.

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
  **Settings → Device → Displays**. If the Chromebook is folded into tablet
  mode, ChromeOS forces mirroring; see step 6.
- **`git pull` fails with `gnutls_handshake() failed` or `SSL_ERROR_SYSCALL`:**
  the Chromebook is usually not really online. Open any website in Chrome; if
  the Wi-Fi shows a sign-in or "accept terms" page, complete it, then pull
  again.
- **No sound:** plugging in a TV sends all sound to it; pick the output under
  the clock menu's volume slider (**›**). Check the TV window's address ends
  in `?sound=draw`. Sound starts after the first tap on the drawing window.
