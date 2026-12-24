# KEYMOUSE

**One hand and your laptop webcam become a mouse and a keyboard made of light.**
Point to move. Pinch to click. Sweep through letters in the air, and the word appears.
Every word has a shape, and you draw it.

![A simulated hand wakes the halo, sweeps "hello" and sends it](docs/demo.gif)

<sub>Rendered by the app's own drawing code from a simulated hand: `python -m keymouse.tools.demo`.</sub>

White is you, gold is understanding: your trail starts white and turns gold when it becomes a word.

## Start

Windows 10 or 11, a webcam, and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/ScarsAndSource/keymouse
cd keymouse
uv sync
uv run keymouse
```

Hold up an open palm until the hand of light assembles. That's it. For a better fit, spend
30 seconds on `uv run python -m keymouse.tools.calibrate`.

**`Ctrl+Alt+Q` lets go of every button and sleeps, whatever is going on.** Quit from the tray icon.

## Your hand

| Do this | and it |
|---|---|
| Open palm, held 0.6 s | wakes |
| Fist, held 0.6 s | sleeps |
| Thumb and little finger out, held 0.4 s | brings the keyboard, or folds it away |
| Index finger out | moves the cursor, or the light pen over the keys |
| Curl the index finger | parks the cursor, so you can move your hand back (your clutch) |
| Thumb + index pinch | clicks or drags; on keys, taps a letter or sweeps a word |
| Thumb + middle pinch | right-clicks; on keys, deletes the last word |
| Index + middle up, moving | scrolls |
| Thumbs up, held 0.3 s | accepts the suggestion |
| Pinch a word orb | swaps that word in |
| Sweep that starts on the star | casts a spell |

To type: pinch on the first letter, travel through the others, let go on the last. Double letters
need no extra effort, so *hello* is h‑e‑l‑o. Names and odd strings: tap letter by letter.

**Spells** are sweeps that start on the star: a circle takes a screenshot, a Z undoes, a tick saves.
They work out of the box; draw your own with
`uv run python -m keymouse.tools.record --mouse --spell circle`, and change what they do under
`[spells]` in the settings.

## Sentence suggestions (optional)

Everything works offline except the faint italic guess at the rest of your sentence. For that, store a
[Groq](https://console.groq.com/keys) key, a [Gemini](https://aistudio.google.com/apikey) key, or both.
Keys go into Windows Credential Manager.

```powershell
uv run python -m keymouse.tools.keys set groq
uv run python -m keymouse.tools.keys set gemini
```

It is asked only when the top two words are nearly tied or you pause, 300 times a day at most, and it
never changes your text by itself: it lights up an orb, and you decide.

## What it will not do

- Camera frames are never saved or sent. Only KEYMOUSE's own recent text and candidate words reach the
  language model, and never from a password field.
- One thing outside our control: Google's MediaPipe library, which finds your hand, sends Google usage and
  performance metrics, never images ([privacy notice](https://developers.google.com/edge/mediapipe/solutions/privacy)).
  We found no documented way to turn that off. KEYMOUSE works the same with the network unplugged.
- In a password field, sweeping and suggestions switch off. If the field can't be checked, it is treated as one.
- No model ever clicks or types. Only your hand does.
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
| clicks fire by themselves | `pinch.close = 0.20`, `pinch.frames = 3` |
| a common word beats the right one | lower `scribe.freq_weight` |
| your arm aches | elbow on the desk, and calibrate a smaller reach |
| the frame rate halves at night | put more light on your hand |

## How it works

```
webcam -> eyes -> reflex -> touch -> Windows      one thread, no queue between hand and cursor
                    |
                    +-> halo                      draws at 60 Hz, never delays input
                    |
                    +-> typist -> scribe          sweep to five words, locally
                           |
                           +-> oracle             only when unsure, never waited for
```

| Part | Job |
|---|---|
| [`eyes`](keymouse/eyes) | newest camera frame to 21 hand points (MediaPipe Hand Landmarker) |
| [`reflex`](keymouse/reflex) | smoothing, poses and the state machine; pure, no clock and no OS |
| [`touch`](keymouse/touch) | the only code that moves the mouse or types, the kill switch, the password guard |
| [`scribe`](keymouse/scribe) | compares your sweep with 50,000 word shapes, after SHARK² |
| [`oracle`](keymouse/oracle) | context and suggestions: Groq first, Gemini as fallback |
| [`halo`](keymouse/halo) | the light |
| [`contracts.py`](keymouse/contracts.py) | every type that crosses a boundary |

## Measure it yourself

| Gate | Command |
|---|---|
| 28 fps or better, hand points within 30 ms (p95) | `uv run python -m keymouse.tools.latency` |
| right word in the top three, 90 % by mouse | `uv run python -m keymouse.tools.record --mouse --count 100`, then `uv run python -m keymouse.tools.score` |
| right word in the top three, 80 % in the air | `uv run python -m keymouse.tools.record --air --count 200`, then `uv run python -m keymouse.tools.score --tune` |

What we know so far comes from simulation, on an i5-11400H. It proves the method, not your accuracy:

| Simulated | Result |
|---|---|
| camera frame to hand points, real model on a drawn hand | p95 10 ms |
| 40 px targets hit, pinches of 0.15 to 0.4 s | 18 to 20 of 20 on average |
| clicks in 25 minutes of idle hand movement | 0 |
| right word in the top three, keys missed by a quarter / half a key | 98 % / about 90 % |
| decoding a sweep | p95 under 10 ms |

```powershell
uv run pytest
```

The tests use a puppet hand and a pretend Windows: they never move your mouse or open your camera.

## Credits

The sweep decoder follows SHARK² (Kristensson and Zhai, 2004); the interaction owes a lot to Vulture
(Markussen, Jakobsen and Hornbæk, 2014). The pointer uses the 1€ filter (Casiez, Roussel and Vogel, 2012).
Typeface: Chakra Petch by Cadson Demak, [SIL Open Font License](keymouse/halo/fonts/OFL.txt).
Hand model: Google's MediaPipe Hand Landmarker, Apache 2.0.
