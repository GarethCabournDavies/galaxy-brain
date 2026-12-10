// Sounds for the network animation, in the style of an old arcade game
// (square waves, no sound files): a quick upward "bloop" as each convolution
// feature map lights up, a short blip for each thinking neuron as it fires
// (louder for stronger neurons, higher for later layers), and a stepped
// "power-up" climb while the answer's percentages grow.
//
// Browsers only allow sound after the page has been tapped, clicked or typed
// in (or with Chromium's --autoplay-policy flag, see deploy/kiosk.sh), so the
// first such event on the page switches sound on.
let audio = null;
function ready() {
  try {
    audio ||= new AudioContext({ latencyHint: "interactive" });
    if (audio.state === "suspended") audio.resume();
    return audio;
  } catch (e) { console.debug("no sound", e); return null; }
}
["pointerdown", "keydown"].forEach((ev) => addEventListener(ev, ready, { once: true }));

// Pentatonic notes (C D E G A) over three octaves: every mix sounds pleasant.
export const NOTES = [0, 2, 4, 7, 9].flatMap((s) => [0, 12, 24].map((o) => 523.25 * 2 ** ((s + o - 12) / 12))).sort((a, b) => a - b);

function tone(t0, freq, length, vol, slideTo = freq) {
  // One square-wave note, optionally sliding in pitch.
  const osc = audio.createOscillator(), gain = audio.createGain();
  osc.type = "square";
  osc.frequency.setValueAtTime(freq, t0);
  if (slideTo !== freq) osc.frequency.exponentialRampToValueAtTime(slideTo, t0 + length);
  gain.gain.setValueAtTime(vol, t0);
  gain.gain.setValueAtTime(vol, t0 + length * 0.7);
  gain.gain.linearRampToValueAtTime(0, t0 + length);
  osc.connect(gain).connect(audio.destination);
  osc.start(t0); osc.stop(t0 + length + 0.01);
}

const SOUNDS = {
  plink: (freq, vol = 1) => tone(audio.currentTime, freq, 0.035, 0.035 * vol),
  bloop: (freq) => tone(audio.currentTime, freq, 0.07, 0.03, freq * 2),
  rise: (seconds) => {
    // Climbs the scale one note at a time, like a power-up.
    const step = 0.07, n = Math.floor(seconds / step), t0 = audio.currentTime;
    for (let i = 0; i < n; i++) tone(t0 + i * step, NOTES[Math.floor((i / n) * NOTES.length)], step * 0.9, 0.012 + 0.03 * (i / n));
  },
};

// Play one named sound now, e.g. play("plink", 523, 0.8).
export function play(kind, ...args) {
  if (SOUNDS[kind] && ready()) SOUNDS[kind](...args);
}
