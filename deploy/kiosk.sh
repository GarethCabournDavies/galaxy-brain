#!/usr/bin/env bash
# Open the two exhibit pages full-screen, one per display, and reopen them if
# they close. Run from the desktop session's autostart (see README).
#
# TOUCH_X / TV_X are the left edges of each display in the combined desktop;
# check them with `wlr-randr` (Wayland) or `xrandr` (X11).
set -u
URL="${GALAXY_BRAIN_URL:-http://127.0.0.1:8000}"
TOUCH_X="${TOUCH_X:-0}"
TV_X="${TV_X:-1280}"
BROWSER="$(command -v chromium-browser || command -v chromium)"

until curl -sf "$URL/api/meta" >/dev/null; do sleep 1; done

kiosk() {  # kiosk <profile> <x> <path>
  while true; do
    "$BROWSER" --user-data-dir="$HOME/.config/galaxy-brain-$1" --kiosk --noerrdialogs \
      --disable-infobars --disable-session-crashed-bubble --disable-pinch --overscroll-history-navigation=0 \
      --check-for-update-interval=31536000 --window-position="$2,0" "$URL$3"
    sleep 2
  done
}

kiosk touch "$TOUCH_X" / &
kiosk tv "$TV_X" /display &
wait
