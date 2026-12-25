# KEYMOUSE

**Your hands and your laptop webcam become a mouse and a keyboard made of light.**
Point to move. Join two fingers to click. Tap the air to type, with one hand or both. Slips are corrected on
your own computer.

![A simulated hand wakes the halo and clicks into a chat, two hands tap "hwllo", the space bar makes it "hello"](docs/demo.gif)

<sub>Rendered by the app's own drawing code from simulated hands: `python -m keymouse.tools.demo`.</sub>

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
A card with all gestures appears until you have calibrated, and whenever you pick *Show gestures* in the tray menu.

**`Ctrl+Alt+Q` lets go of every button and sleeps, whatever is going on.** Quit from the tray icon.

## Your hand

| Do this | and it |
|---|---|
| Open palm, held 0.6 s | wakes |
| Fist, held 0.8 s | sleeps |
| Index finger out | moves the cursor: it is your fingertip |
| Curl the index finger | parks the cursor, so you can move your hand back (your clutch) |
| Dip the index finger and lift it | clicks where the cursor was; twice quickly is a double click |
| Index, middle and ring finger together, then apart, without moving | right-clicks |
| Index and middle finger together, then hold them lower or higher | scrolls down or up for as long as you hold, further is faster; back at the start it stops |
| On the keyboard: dip an index finger and lift it | types the lit key, once. An open, relaxed hand is fine |

The first hand is in charge. A second one types and does nothing else. Double letters are two taps. The arrow
at the bottom left is shift, for one character. There is no dragging yet.
Joining two fingers and parting them clicks as well.

A golden light at an edge of the screen says that your hand is about to leave the camera's picture there. The
keyboard fits itself to the size of your hand, so that you reach the space bar with your wrist still in view.

**The keyboard** comes in any of these ways:

| Do this | and it |
|---|---|
| Open palm, quick swipe up or down | comes, or goes |
| Say "virtual keyboard" or "open keyboard"; "hide keyboard" or "close keyboard" | comes, or goes, even from sleep |
| Thumb and little finger out, held 0.4 s | comes, or goes |
| Thumbs up, held 0.5 s | finds the text box nearest to the cursor, puts the caret in it, and the keyboard comes |

If the text box is at the bottom of the screen, the keyboard hangs at the top.

**Words.** Letters appear the moment you tap them. Above the digits hang up to three words you may mean: tap
one, and it comes with its space.

- When one of them is golden, space, comma, `.`, `?` or `!` puts it in place of what you typed. That happens only
  when the other word is far likelier, given how common it is, the words before it, and where exactly each tap
  landed. Several slips in a word are fine, also a digit or a space hit instead of a letter: "se en" is seven.
- It learns if your hand always lands a little too high or too low.
- After a space it offers words that often come next.
- Delete, tapped next, brings back what you had typed. Go on writing, and it is never corrected again.
- Tapping your own spelling in the strip teaches it as well.
- Enter never corrects. Neither does anything glued to digits or dots, such as `main.py`.

It knows English, Hinglish (nahi, kuch, yaar) and chat slang. Words from other languages are sometimes "corrected";
take that back once, or add them to `scribe.my_words`.

## What it will not do

- Camera frames are never saved or sent. With `--trace`, and only then, it saves the 21 points of each hand,
  to find out why a gesture misfired. Someone could work out from them what you typed, so treat the file
  like the text itself.
- It listens for the four phrases above with the speech recogniser built into Windows, on this computer.
  Sound is never saved or sent. `enabled = false` under `[voice]` leaves the microphone alone.
- The text box finder reads the kind, place and state of controls, never their text.
- Correction is a word list and arithmetic, on this computer. It keeps the last few words in memory
  to judge the next one, and forgets them on a click. Words you teach it are kept in
  `~/.keymouse/words.txt`, which you can edit.
- In a password box it types and remembers nothing: no suggestions, no correction, no learning. When Windows
  cannot say whether a box is one, it is treated as one.
- One thing outside our control: Google's MediaPipe library, which finds your hand, sends Google usage and
  performance metrics, never images ([privacy notice](https://developers.google.com/edge/mediapipe/solutions/privacy)).
  We found no documented way to turn that off. KEYMOUSE works the same with the network unplugged.
- While it runs, it switches off your webcam's low-light mode, which halves the frame rate, and switches it back
  on when it stops. `camera.steady_fps = false` leaves it alone.
- What you type goes to the window in front and is not logged. No language model is involved.
- Other programs can run `keymouse wake`, `keymouse sleep` or `keymouse quit`, and nothing more.
- Windows blocks input into administrator windows. Leave KEYMOUSE unelevated.
- It is for pointing, short replies and show. It doesn't replace your keyboard for long text.

## Settings

Every threshold lives in [`keymouse/config.toml`](keymouse/config.toml). Put only what you want to change in
`~/.keymouse/config.toml`; a typo there is an error, not a silent default.

| When | Change |
|---|---|
| the cursor trembles at rest | lower `pointer.min_cutoff` |
| the cursor lags on fast moves | raise `pointer.beta`, or `pointer.glide_ms = 0` for no gliding |
| clicks land off target | raise `pointer.rewind_ms` |
| clicks fire by themselves | `tap.clicks = false`, and click by joining two fingers |
| scrolling starts by itself | raise `scroll.dead` |
| taps are missed | lower `tap.press` |
| keys type by themselves | raise `tap.press` |
| the keys are too small, or too far apart for your arms | `typing.widen`, from 1 to 3 |
| your other hand gets in the way | `typing.two_hands = false` |
| it corrects too much, or too little | raise or lower `words.margin`; `words.correct = false` turns it off |
| scrolling is too fast or too slow | `scroll.speed`; `scroll.style = "drag"` makes the page follow your fingers |
| scrolling runs the wrong way | `scroll.natural = false` |
| your arm aches | elbow on the desk, and calibrate a smaller reach |
| tracking is grainy at night | put more light on your hand |

## How it works

```
webcam -> eyes -> reflex -> touch -> Windows      one thread, no queue between hand and cursor
                    |  ^  |            ^
                    |  |  +-> writer --+          taps to text, corrections, on a thread of its own
                    |  +--- ears, finder          "virtual keyboard", and where the text box is
                    |
                    +-> halo                      draws at 60 Hz, never delays input
```

| Part | Job |
|---|---|
| [`eyes`](keymouse/eyes) | newest camera frame to 21 points for each hand (MediaPipe Hand Landmarker) |
| [`reflex`](keymouse/reflex) | smoothing, poses and the state machine; pure, no clock and no OS |
| [`touch`](keymouse/touch) | the only code that moves the mouse or types, the kill switch, the text box finder |
| [`writer`](keymouse/writer.py), [`speller`](keymouse/scribe/speller.py) | letters at once, then the word: suggest, correct, take back, learn |
| [`ears`](keymouse/ears.py) | four spoken phrases, offline |
| [`halo`](keymouse/halo) | the light |
| [`contracts.py`](keymouse/contracts.py) | every type that crosses a boundary |

Parked: the rest of [`scribe`](keymouse/scribe) (draw a word in one line), [`oracle`](keymouse/oracle) (a language model
that suggests) and the spells still have their code and tests, but the app does not start them. They come
back when writing freely in the air does. Until then nothing you type is sent anywhere.

## Measure it yourself

| Gate | Command |
|---|---|
| 28 fps or better, hand points within 30 ms (p95) | `uv run python -m keymouse.tools.latency` |

On an i5-11400H laptop with its built-in webcam, in a dim room: 31 pictures a second instead of 10 with low-light
mode off, and about 1 ms from a finished tap to the letter in a real text box. The rest comes from simulation,
with hands that hurry, tremble, drift and drag their neighbours along. It proves the method, not your accuracy:

| Simulated | Result |
|---|---|
| camera frame to hand points, real model on drawn hands | p95 9 ms with one hand, 15 ms with two |
| cursor wander of a resting hand | 1 px, 21 px with twice the usual tracking noise |
| taps that typed the right key once, at 2 / 3.5 / 5 taps a second per hand, 30 fps | 98 % / 97 % / 88 % |
| the same at 15 fps | 97 % / 84 % / 60 % |
| English words right, sloppy aim, two hands at 56 words a minute | 66 % as tapped, 95 % after correction |
| Hinglish words right, the same | 64 % as tapped, 89 % after correction |
| single dips that clicked / double / right clicks | 66 of 66 / 68 of 69 / 56 of 56 |
| scrolls that ran the right way | 121 of 124 |
| clicks or scrolls from curling, fists, open palms, fast pointing, a hand that comes and goes | 0 of 587 |
| clicks nobody meant from a slightly restless finger | about one in 3 to 5 minutes |

```powershell
uv run pytest
```

The tests use a puppet hand and a pretend Windows: they never move your mouse or open your camera.

## Credits

The pointer uses the 1€ filter (Casiez, Roussel and Vogel, 2012). The parked sweep decoder follows SHARK²
(Kristensson and Zhai, 2004).
Typeface: Chakra Petch by Cadson Demak, [SIL Open Font License](keymouse/halo/fonts/OFL.txt).
Hand model: Google's MediaPipe Hand Landmarker, Apache 2.0.
