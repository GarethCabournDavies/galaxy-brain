#!/usr/bin/env bash
# Open the two exhibit pages full-screen, one per display, and reopen them if
# they close. Run from the desktop session's autostart (see docs/pi-setup.md).
#
# Settings come from ~/.config/galaxy-brain/kiosk.env if it exists:
#   TOUCH_X / TV_X   left edge of each display in the combined desktop (xrandr)
#   TOUCH_DEVICE     touchscreen name from `xinput list`, to pin touches to it
#   TOUCH_OUTPUT     the touchscreen's output name from `xrandr`, e.g. HDMI-1
set -u
[ -f "$HOME/.config/galaxy-brain/kiosk.env" ] && . "$HOME/.config/galaxy-brain/kiosk.env"
URL="${GALAXY_BRAIN_URL:-http://127.0.0.1:8000}"
TOUCH_X="${TOUCH_X:-0}"
TV_X="${TV_X:-1280}"
BROWSER="$(command -v chromium-browser || command -v chromium)"

until curl -sf "$URL/api/meta" >/dev/null; do sleep 1; done

# Without this, X11 stretches touches across both screens.
if [ -n "${TOUCH_DEVICE:-}" ] && [ -n "${TOUCH_OUTPUT:-}" ] && command -v xinput >/dev/null; then
  xinput map-to-output "$TOUCH_DEVICE" "$TOUCH_OUTPUT" || echo "kiosk: could not map $TOUCH_DEVICE to $TOUCH_OUTPUT" >&2
fi
# Hide the mouse pointer when idle.
command -v unclutter >/dev/null && unclutter -idle 1 &

kiosk() {  # kiosk <profile> <x> <path>
  while true; do
    "$BROWSER" --user-data-dir="$HOME/.config/galaxy-brain-$1" --kiosk --noerrdialogs \
      --disable-infobars --autoplay-policy=no-user-gesture-required --disable-session-crashed-bubble --disable-pinch --overscroll-history-navigation=0 \
      --check-for-update-interval=31536000 --window-position="$2,0" "$URL$3"
    sleep 2
  done
}

kiosk touch "$TOUCH_X" / &
kiosk tv "$TV_X" /display &
wait
