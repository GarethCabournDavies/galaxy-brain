# Setting up the Galaxy Brain stand on a Raspberry Pi

This guide takes a blank Raspberry Pi to a stand that boots straight into the
exhibit: the drawing page on the touchscreen and the network display on the TV.
Allow about an hour the first time.

> These steps have not yet been run end to end on a real stand. Note anything
> that differs and update this page.

## 1. What you need

| Item | Notes |
|---|---|
| Raspberry Pi 5 (4 GB or 8 GB) | Drives two HDMI screens. A Pi 4 also works but is slower to animate. |
| Official 27 W USB-C power supply | Pi 5s brown out on weaker supplies. |
| microSD card, 32 GB+ | Class A2 recommended. |
| Touchscreen, 10–15", HDMI + USB touch | Must be a USB-HID touchscreen (works without drivers). |
| TV or large monitor, HDMI | 1080p is ideal; the display scales to any size. |
| 2 × micro-HDMI → HDMI cables | Port 0 (next to USB-C power) → touchscreen; port 1 → TV. |
| USB cable for touch | Touchscreen's touch USB → any Pi USB port. |
| Keyboard and mouse | Setup only. |
| Case with cooling | The Pi 5 active cooler is recommended for all-day events. |
| Stylus on a tether (optional) | Helps small children and cuts down on smudges. |
| Screen holder | The GWPiano control-screen holder fits a small touchscreen. |

## 2. Install Raspberry Pi OS

1. On a laptop, use **Raspberry Pi Imager** to write **Raspberry Pi OS (64-bit)
   with desktop** to the SD card.
2. In Imager's settings (the cog), set:
   - username **`pi`** (the service file assumes `/home/pi`; if you choose
     another name, edit `deploy/galaxy-brain.service` and
     `deploy/galaxy-brain-kiosk.desktop`)
   - a password, your Wi-Fi details, locale `Europe/London`
   - enable SSH, so you can fix things at events without unplugging screens
3. Boot the Pi with both screens connected, then update it:

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y git python3-venv unclutter x11-xserver-utils xinput
```

## 3. Switch the desktop to X11

The kiosk script places one browser window on each screen. Recent Pi OS uses
Wayland by default, which can ignore window positions, so use X11:

```bash
sudo raspi-config
```

- **Advanced Options → Wayland → X11**
- **Display Options → Screen Blanking → No**, so the screens never sleep

Then reboot.

## 4. Arrange the screens

With both screens on, open **Screen Configuration** from the Pi menu
(Preferences). Put the touchscreen on the **left** and the TV on its right,
both at the top edge, then apply.

The display can be a landscape TV or a **portrait monitor** (on its side):
for portrait, right-click the display in Screen Configuration → Orientation →
Left or Right, then apply. The network display chooses its layout from the
screen's shape (left-to-right on wide screens, top-to-bottom on tall ones), so
nothing else needs changing. Check the layout:

```bash
xrandr | grep " connected"
```

Example output:

```
HDMI-1 connected primary 1280x800+0+0 ...
HDMI-2 connected 1920x1080+1280+0 ...
```

The touchscreen is `HDMI-1`, starting at x = 0. The TV is `HDMI-2`,
starting at x = 1280. Note both numbers.

Find the touchscreen's input name:

```bash
xinput list
```

Look for the touch device under "Virtual core pointer", e.g. `ILITEK ILITEK-TP`.

## 5. Install Galaxy Brain

The repository is private, so the Pi needs read access to it. The simplest
way is a read-only **deploy key**:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/galaxy_brain -N ""
cat ~/.ssh/galaxy_brain.pub
```

On GitHub, open the repository → **Settings → Deploy keys → Add deploy key**,
paste the key and leave "Allow write access" off. Then:

```bash
cat >> ~/.ssh/config <<'CFG'
Host github-galaxy-brain
  HostName github.com
  IdentityFile ~/.ssh/galaxy_brain
CFG
git clone git@github-galaxy-brain:icg-innovation/galaxy-brain.git ~/galaxy-brain
cd ~/galaxy-brain
python3 -m venv .venv
.venv/bin/pip install -r requirements-pi.txt
```

The Pi only installs the runtime (ONNX Runtime, FastAPI). It never needs
PyTorch: the trained model in `model/` is part of the repository.

Quick test:

```bash
.venv/bin/galaxy-brain --port 8000
```

Open `http://127.0.0.1:8000/display` in Chromium on the Pi: after about
15 seconds you should see a demo run. Stop the server with Ctrl+C.

## 6. Start the server at boot

```bash
sudo cp deploy/galaxy-brain.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now galaxy-brain
systemctl status galaxy-brain --no-pager
```

systemd restarts it within 2 seconds if it ever crashes.

## 7. Open the kiosk windows at login

Tell the kiosk script about your screens, using the numbers from step 4:

```bash
mkdir -p ~/.config/galaxy-brain
cp deploy/kiosk.env.example ~/.config/galaxy-brain/kiosk.env
nano ~/.config/galaxy-brain/kiosk.env
```

Set `TOUCH_X`, `TV_X`, `TOUCH_DEVICE` and `TOUCH_OUTPUT`. Then add the
autostart entry and make sure the desktop logs in automatically:

```bash
mkdir -p ~/.config/autostart
cp deploy/galaxy-brain-kiosk.desktop ~/.config/autostart/
sudo raspi-config   # System Options → Boot / Auto Login → Desktop Autologin
sudo reboot
```

After the reboot, the touchscreen should show "Draw a galaxy!" and the TV
the Galaxy Brain title screen with logos. If a browser window is closed or
crashes, the script reopens it within 2 seconds.

## 8. Check it works

1. Draw a spiral on the touchscreen and press **Send!**. It shows "Thinking…".
2. The TV plays the network layer by layer and shows a verdict with a real
   Euclid galaxy.
3. Once the verdict is shown, the touchscreen unlocks for the next visitor.
   The verdict stays on the TV until the next drawing is sent (or for 3
   minutes), then the TV returns to its idle screen and demos.
4. Draw a cat to check the surprise works.

## 9. Extra drawing tablets (optional)

Any number of tablets, phones or laptops can be extra drawing screens, as
well as the Pi's own touchscreen. Drawings go into a queue: the TV plays them
one at a time in order, and each tablet shows either "Your drawing is on the
big screen!" or how many drawings are ahead of it ("You're in the queue: 1
drawing before yours"). Each tablet unlocks for the next visitor once its own
drawing has played.

**1. Put the Pi and the tablets on one Wi-Fi network.** Venue Wi-Fi often
blocks devices from seeing each other, so the most reliable option is to make
the Pi its own hotspot (it then has no internet connection, which the exhibit
does not need):

```bash
sudo nmcli device wifi hotspot ifname wlan0 ssid GalaxyBrain password "choose-a-password"
sudo nmcli connection modify Hotspot connection.autoconnect yes
```

Use a different password from the Pi's login. Connect each tablet to the
`GalaxyBrain` network.

**2. Let the server accept connections from the network.** By default it
only listens on the Pi itself. Add `--host 0.0.0.0` to the service:

```bash
sudo sed -i 's|galaxy-brain --port 8000|galaxy-brain --host 0.0.0.0 --port 8000|' /etc/systemd/system/galaxy-brain.service
sudo systemctl daemon-reload && sudo systemctl restart galaxy-brain
```

Only do this on the hotspot or another private network: the drawing page has
no login.

**3. Open the drawing page on each tablet:** `http://<hostname>.local:8000/`,
using the hostname chosen in Raspberry Pi Imager (for example
`http://galaxy-brain.local:8000/`). If `.local` names don't work on a
tablet, use the Pi's address from `hostname -I` (on the hotspot it is usually
`http://10.42.0.1:8000/`).

**4. Run each tablet as a kiosk** (see "Tablet sessions" below).

The tablets need no setup beyond a browser: the network runs on the Pi.

## Tablet sessions: start, lock, end

The drawing page has a hidden **staff menu**: press and hold the Galaxy Brain
logo or the "Draw a galaxy!" heading at the top for 3 seconds. It has:

- **Start kiosk:** full screen, and stays full screen (if someone swipes out,
  the next tap brings it back). The back gesture is blocked, and the browser
  asks before leaving the page. The setting is remembered, so a reloaded page
  stays in kiosk mode.
- **End session:** leaves full screen and turns all of that off.
- **Clear screen and history:** for rude drawings. Straight away removes the
  drawing on the TV, the "Previously classified" drawings and the drawing on
  this tablet. Drawings waiting in the queue still play, and other tablets
  keep theirs. Saved drawings (`--log-visitors`) are not deleted.
- **Reload page:** reloads without the "leave this page?" question.

The tablet's **Show me an example** button plays an example drawing on the
TV straight away, instead of waiting for the idle demo. It is ignored while
a visitor's drawing is playing.

After an answer, the tablet shows step buttons (Pixels, Edges, Shapes,
Thinking, Deciding, Answer) that highlight and explain each stage of the
network on the TV. A keyboard on the Pi does the same with the arrow keys
(Escape goes back to the answer); click the TV window once so it has focus.

A web page can't stop the Home button or app switching, so for a fully
locked tablet also pin the browser using the tablet's own setting. Set this
up once per tablet:

- *iPad:* Settings → Accessibility → Guided Access → on, and set a passcode.
- *Android:* Settings → Security → App pinning (or Screen pinning) → on, with
  "Ask for PIN before unpinning".

**Starting a session (each tablet):**

1. Connect to the `GalaxyBrain` Wi-Fi and open the drawing page.
2. Hold the logo or heading for 3 seconds → **Start kiosk**.
3. Pin it:
   - *iPad:* triple-click the top (or Home) button → Start.
   - *Android:* open Recent apps, tap the browser's icon at the top of its
     card → Pin.
4. Turn off auto-lock/sleep and keep the tablet charging.

**Ending a session (each tablet):**

1. Unpin it:
   - *iPad:* triple-click the top (or Home) button, enter the passcode → End.
   - *Android:* hold Back and Recent apps (or swipe up and hold, with gesture
     navigation), then enter the PIN.
2. Hold the logo or heading for 3 seconds → **End session**. The tablet is now a normal
   browser page again.

On the Pi's own touchscreen none of this is needed: it already runs full
screen and locked (see step 7).

## At an event

- **Power on:** just plug it in. Everything starts on its own in about a minute.
- **Power off:** `sudo shutdown now` over SSH or from a terminal (Ctrl+Alt+T
  with a keyboard attached), then unplug. Pulling the power without shutting
  down risks corrupting the SD card.
- **Remote access:** `ssh pi@<hostname>.local` from a laptop on the same
  network.
- **Server logs:** `journalctl -u galaxy-brain -f`.
- **Stuck screen:** `sudo systemctl restart galaxy-brain`. The pages reconnect
  by themselves.
- **Clean the touchscreen** regularly. Smudges cause stray strokes.

## Updating

```bash
cd ~/galaxy-brain
git pull
.venv/bin/pip install -r requirements-pi.txt
sudo systemctl restart galaxy-brain
```

The browsers pick up new pages on their next reload. Reboot if in doubt. New
models are trained on a laptop (see the README) and arrive through `git pull`.

## Collecting drawings at an event (optional)

To gather training drawings, run the server with collection turned on and use
the `/collect` page:

```bash
sudo systemctl stop galaxy-brain
.venv/bin/galaxy-brain --port 8000 --collect
```

Drawings are saved under `data/drawings/<class>/` and are not committed to
git. Copy them to the training laptop with `scp -r`.

## Keeping visitor drawings to improve the network (optional)

The network learns best from real visitors' drawings. To keep them:

1. **Put up the sign.** Print `handout/drawings-sign.pdf` and display it on the
   stand whenever drawings are being kept. Check with your institution's data
   protection guidance first; the sign says only the drawing is kept.
2. **Turn on saving for the event:**

   ```bash
   sudo sed -i 's|galaxy-brain --|galaxy-brain --log-visitors /home/pi/galaxy-brain/data/visitor_log --|' /etc/systemd/system/galaxy-brain.service
   sudo systemctl daemon-reload && sudo systemctl restart galaxy-brain
   ```

   Each drawing sent from a tablet is saved as
   `data/visitor_log/<time>_<what the network said>.png`.
3. **If someone asks for their drawing to be deleted,** it is the newest file
   (or one of the newest, if several tablets are in use):

   ```bash
   ls -t ~/galaxy-brain/data/visitor_log | head -3
   rm ~/galaxy-brain/data/visitor_log/<file name>
   ```

4. **Turn saving off after the event:**

   ```bash
   sudo sed -i 's|--log-visitors [^ ]* ||' /etc/systemd/system/galaxy-brain.service
   sudo systemctl daemon-reload && sudo systemctl restart galaxy-brain
   ```

5. **Copy the drawings to the training laptop,** then delete them from the Pi:

   ```bash
   scp -r pi@<hostname>.local:galaxy-brain/data/visitor_log ./data/
   ```

6. **Sort them on the laptop.** Start the server with the labelling page and
   open `http://localhost:8000/label`:

   ```bash
   .venv/bin/galaxy-brain --port 8000 --label data/visitor_log
   ```

   For each drawing, pick what the visitor was trying to draw (keys 1–7 work
   too, U undoes). Drawings move into `data/visitor_drawings/<class>/`;
   "Not sure / scribble" goes to `_unclear/` and is not used. The page also
   shows what the network said at the time, and, if the visitor pressed
   **Wrong answer?** on the tablet, what they said they drew (outlined).
   Visitors' answers are only suggestions: nothing is used for training until
   someone sorts it here.
7. **Retrain** (see the README). `galaxy-brain-train` reads
   `data/visitor_drawings/` automatically, holding a quarter of them back to
   measure accuracy. Visitor drawings are never committed to git.

## Troubleshooting

| Problem | Fix |
|---|---|
| A tablet can't open the page | Check it is on the `GalaxyBrain` network, the service has `--host 0.0.0.0`, and try the address from `hostname -I`. |
| Both pages open on the same screen | Check `TOUCH_X`/`TV_X` against `xrandr`, and that the session is X11 (`echo $XDG_SESSION_TYPE` should print `x11`). |
| Touches land in the wrong place or on the TV | Check `TOUCH_DEVICE` exactly matches `xinput list`, and `TOUCH_OUTPUT` matches the touchscreen's output name. |
| TV shows "Draw a galaxy…" but nothing happens on submit | Check that both pages say the same host and port; `journalctl -u galaxy-brain` should show "classified drawing as …". |
| Black screen / no browser | `systemctl status galaxy-brain`; then check the autostart file is in `~/.config/autostart/`. |
| Screens go blank after a while | Screen Blanking must be off (step 3). Also turn off the TV's own eco/auto-off mode. |
| Slow or juddery animation | Use a Pi 5, keep it cool, and avoid 4K output on the TV. |
| Pi reboots under load | Use the official 27 W power supply. |
