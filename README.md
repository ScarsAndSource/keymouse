# KEYMOUSE

**One hand and your laptop webcam become a mouse and a keyboard made of light.**
Point to move. Join two fingers to click. Tap the air to type. No AI in between.

![A simulated hand wakes the halo, clicks into a chat, taps out "hello" and sends it](docs/demo.gif)

<sub>Rendered by the app's own drawing code from a simulated hand: `python -m keymouse.tools.demo`.</sub>

## Start

Windows 10 or 11, a webcam, and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/ScarsAndSource/keymouse
cd keymouse
uv sync
uv run keymouse
```

Hold up an open palm until the hand of light assembles. Before the first real use, spend 40 seconds on
`uv run python -m keymouse.tools.calibrate`: it measures how *you* join, tap and reach.

To try it bit by bit, `uv run keymouse --step 1` only moves the cursor, `--step 2` adds the keyboard,
`--step 3` adds click and scroll, and without `--step` you also get voice and the text box finder.

**`Ctrl+Alt+Q` lets go of every button and sleeps, whatever is going on.** Quit from the tray icon.

## Your hand

| Do this | and it |
|---|---|
| Open palm, held 0.6 s | wakes |
| Fist, held 0.8 s | sleeps |
| Index finger out | moves the cursor: it is your fingertip |
| Curl the index finger | parks the cursor, so you can move your hand back (your clutch) |
| Index and middle finger together, then apart, without moving | clicks |
| Index, middle and ring finger together, then apart, without moving | right-clicks |
| Fingers together, and move the hand | scrolls, and never clicks |
| On the keyboard: dip the index finger and lift it | types the lit key, once |

Double letters are two taps. The arrow at the bottom left is shift, for one character. There is no
dragging yet.

**The keyboard** comes in any of these ways:

| Do this | and it |
|---|---|
| Open palm, quick swipe up or down | comes, or goes |
| Say "virtual keyboard" or "open keyboard"; "hide keyboard" or "close keyboard" | comes, or goes, even from sleep |
| Thumb and little finger out, held 0.4 s | comes, or goes |
| Thumbs up, held 0.5 s | finds the text box nearest to the cursor, puts the caret in it, and the keyboard comes |

If the text box is at the bottom of the screen, the keyboard hangs at the top.

## What it will not do

- Camera frames are never saved or sent. With `--trace`, and only then, it saves the 21 points of your hand,
  to find out why a gesture misfired. Someone could work out from them what you typed, so treat the file
  like the text itself.
- It listens for the four phrases above with the speech recogniser built into Windows, on this computer.
  Sound is never saved or sent. `enabled = false` under `[voice]` leaves the microphone alone.
- The text box finder reads the kind, place and state of controls, never their text.
- One thing outside our control: Google's MediaPipe library, which finds your hand, sends Google usage and
  performance metrics, never images ([privacy notice](https://developers.google.com/edge/mediapipe/solutions/privacy)).
  We found no documented way to turn that off. KEYMOUSE works the same with the network unplugged.
- What you type goes to the window in front and is not logged. No model ever clicks or types.
- Other programs can run `keymouse wake`, `keymouse sleep` or `keymouse quit`, and nothing more.
- Windows blocks input into administrator windows. Leave KEYMOUSE unelevated.
- It is for pointing, short replies and show. It doesn't replace your keyboard for long text.

## Settings

Every threshold lives in [`keymouse/config.toml`](keymouse/config.toml). Put only what you want to change in
`~/.keymouse/config.toml`; a typo there is an error, not a silent default.

| When | Change |
|---|---|
| the cursor trembles at rest | lower `pointer.min_cutoff` |
| the cursor lags on fast moves | raise `pointer.beta` |
| clicks land off target | raise `pointer.rewind_ms` |
| clicks fire by themselves | `join.close = 0.24`, `join.frames = 3` |
| a click or right click turns into a scroll | raise `join.move` |
| taps are missed | lower `tap.press` |
| keys type by themselves | raise `tap.press` |
| scrolling runs the wrong way | `scroll.natural = false` |
| your arm aches | elbow on the desk, and calibrate a smaller reach |
| the frame rate halves at night | put more light on your hand |

## How it works

```
webcam -> eyes -> reflex -> touch -> Windows      one thread, no queue between hand and cursor
                    |  ^
                    |  +--- ears, finder          "virtual keyboard", and where the text box is
                    |
                    +-> halo                      draws at 60 Hz, never delays input
```

| Part | Job |
|---|---|
| [`eyes`](keymouse/eyes) | newest camera frame to 21 hand points (MediaPipe Hand Landmarker) |
| [`reflex`](keymouse/reflex) | smoothing, poses and the state machine; pure, no clock and no OS |
| [`touch`](keymouse/touch) | the only code that moves the mouse or types, the kill switch, the text box finder |
| [`ears`](keymouse/ears.py) | four spoken phrases, offline |
| [`halo`](keymouse/halo) | the light |
| [`contracts.py`](keymouse/contracts.py) | every type that crosses a boundary |

Parked: [`scribe`](keymouse/scribe) (draw a word in one line), [`oracle`](keymouse/oracle) (a language model
that suggests) and the spells still have their code and tests, but the app does not start them. They come
back when writing freely in the air does. Until then nothing you type is sent anywhere.

## Measure it yourself

| Gate | Command |
|---|---|
| 28 fps or better, hand points within 30 ms (p95) | `uv run python -m keymouse.tools.latency` |

What we know so far comes from simulation, on an i5-11400H. It proves the method, not your accuracy:

| Simulated | Result |
|---|---|
| camera frame to hand points, real model on a drawn hand | p95 10 ms |
| cursor wander of a resting hand | 1 px, 21 px with twice the usual tracking noise |
| taps of 0.1 to 0.35 s that typed the right key once, at 30 fps | 50 of 50 at each length tried |
| all taps, with 33 ms ones faster than any hand | 910 of 960 |
| clicks that clicked / scrolls that scrolled | 253 of 254 / 223 of 226, never mixed up |
| clicks, right clicks and scrolls in random order, read as what they were | 800 of 800 |
| clicks, keys and scrolls in 4 minutes of idle hand movement | 0 |

```powershell
uv run pytest
```

The tests use a puppet hand and a pretend Windows: they never move your mouse or open your camera.

## Credits

The pointer uses the 1€ filter (Casiez, Roussel and Vogel, 2012). The parked sweep decoder follows SHARK²
(Kristensson and Zhai, 2004).
Typeface: Chakra Petch by Cadson Demak, [SIL Open Font License](keymouse/halo/fonts/OFL.txt).
Hand model: Google's MediaPipe Hand Landmarker, Apache 2.0.
