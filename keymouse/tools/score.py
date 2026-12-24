"""Gate 2: how often is the word you drew among the first three offered?

    python -m keymouse.tools.score [files] [--tune]
    python -m keymouse.tools.score --simulate [--tune]

Without files it reads everything record.py saved. --tune fits the [scribe] numbers to your first
150 sweeps and judges them on words it has not seen. --simulate needs no recordings: it draws the
sweeps itself, once straight onto the keys and once through a puppet hand and the real reflex.
Simulated numbers compare decoders. They do not pass the gate: only your hand does.
"""

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from keymouse import config
from keymouse.config import Config, ScribeCfg
from keymouse.contracts import Mode, StrokeDone
from keymouse.layout import KEYS, REACH
from keymouse.reflex.machine import Reflex
from keymouse.scribe.decoder import Near, Scribe, letters_of
from keymouse.tools import puppet

GATES = {"mouse": 0.90, "air": 0.80}  # share of words in the top three
TUNE_ON = 150
TUNED = ("sigma_loc", "sigma_shape", "sigma_ends", "freq_weight")
PULL = 0.02  # towards the numbers in use: 150 sweeps cannot justify a wild change


@dataclass(frozen=True, slots=True)
class Sweep:
    word: str
    points: np.ndarray  # (n, 2) key widths
    source: str


def load(files: Iterable[Path]) -> list[Sweep]:
    """Recorded sweeps, oldest first. A damaged line is reported and skipped."""
    rows = []
    for file in files:
        for number, line in enumerate(file.read_text("utf-8").splitlines(), 1):
            try:
                raw = json.loads(line)
                points = np.array(raw["points"], float).reshape(-1, 2)
                rows.append((raw["timestamp"], Sweep(raw["word"], points, raw["source"])))
            except (ValueError, KeyError, TypeError) as e:
                print(f"{file.name}:{number} skipped: {e}", file=sys.stderr)
    return [sweep for _, sweep in sorted(rows, key=lambda row: row[0])]


# -- judging ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Score:
    n: int
    top1: float
    top3: float
    top5: float
    p95_ms: float

    def __str__(self) -> str:
        return (
            f"{self.n:4d} sweeps   top-1 {self.top1:6.1%}   top-3 {self.top3:6.1%}   "
            f"top-5 {self.top5:6.1%}   decode p95 {self.p95_ms:.1f} ms"
        )


def judge(scribe: Scribe, sweeps: Sequence[Sweep]) -> Score:
    ranks, ms = [], []
    for sweep in sweeps:
        t0 = time.perf_counter()
        words = [c.word for c in scribe.decode(sweep.points)]
        ms.append((time.perf_counter() - t0) * 1e3)
        ranks.append(words.index(sweep.word) if sweep.word in words else len(words) + 5)
    top = [float(np.mean(np.array(ranks) < k)) for k in (1, 3, 5)]
    return Score(len(sweeps), *top, float(np.percentile(ms, 95)))


def split(sets: dict[str, list[Sweep]]) -> tuple[list[Sweep], dict[str, list[Sweep]]]:
    """What to tune on, and what to judge on: later sweeps of words the tuning never saw."""
    first = [s for sweeps in sets.values() if len(sweeps) > TUNE_ON for s in sweeps[:TUNE_ON]]
    seen = {letters_of(s.word) for s in first}
    rest = {
        name: [s for s in sweeps[TUNE_ON:] if letters_of(s.word) not in seen]
        for name, sweeps in sets.items()
    }
    return first, {name: sweeps for name, sweeps in rest.items() if sweeps}


def tune(scribe: Scribe, sweeps: Sequence[Sweep]) -> ScribeCfg:
    """The [scribe] numbers under which these words were the likeliest.

    Likelihood instead of top-3 hits: it moves smoothly, and it keeps the scores on the scale that
    [oracle] margin is written in. One number at a time, in ever smaller steps.
    """
    index = {w: i for i, w in enumerate(scribe.words)}
    measured = []
    for sweep in sweeps:
        near = scribe.measure(sweep.points)
        if near is not None and index.get(sweep.word) in near.index:
            measured.append((near, int(np.flatnonzero(near.index == index[sweep.word])[0])))
    if not measured:
        return scribe.cfg

    def loss_of(cfg: ScribeCfg) -> float:
        drift = [np.log(getattr(cfg, name) / getattr(scribe.cfg, name)) for name in TUNED]
        return _surprise(measured, cfg) + PULL * float(np.dot(drift, drift))

    best, best_loss = scribe.cfg, loss_of(scribe.cfg)
    for step in (1.5, 1.2, 1.07):
        improved = True
        while improved:
            improved = False
            for name in TUNED:
                for factor in (step, 1 / step):
                    value = min(max(getattr(best, name) * factor, 0.02), 5.0)
                    trial = dataclasses.replace(best, **{name: value})
                    loss = loss_of(trial)
                    if loss < best_loss - 1e-4:
                        best, best_loss, improved = trial, loss, True
    return dataclasses.replace(best, **{name: round(getattr(best, name), 3) for name in TUNED})


def _surprise(measured: list[tuple[Near, int]], cfg: ScribeCfg) -> float:
    """Mean negative log-probability of the right word."""
    total = 0.0
    for near, right in measured:
        scores = near.score(cfg)
        top = scores.max()
        total += top + np.log(np.exp(scores - top).sum()) - scores[right]
    return total / len(measured)


# -- simulated sweeps ------------------------------------------------------

COMMON = (  # the words of the first experiment, kept so that its numbers can be compared
    "hello world the and you that have this with what about people think know time good would "
    "there from your please thanks meeting tomorrow because"
)


def aimed(word: str, miss: float, rng: np.random.Generator) -> np.ndarray:
    """The keys of a word, each missed by a gaussian offset of `miss` key widths (RMS distance)."""
    keys = np.array([KEYS[c] for c in letters_of(word)])
    return keys + rng.normal(0, miss / 2**0.5, keys.shape)


def _glide(n: int) -> np.ndarray:
    """0..1 in n steps, speeding up and slowing down like a hand does."""
    t = np.arange(1, n + 1) / n
    return t**3 * (10 - 15 * t + 6 * t * t)


def drawn(word: str, miss: float, rng: np.random.Generator) -> np.ndarray:
    """A sweep as a smooth pen would leave it: 30 points a second, rounded corners, some jitter."""
    aims = aimed(word, miss, rng)
    fine = [aims[:1]]  # 120 points a second
    for a, b in zip(aims[:-1], aims[1:], strict=True):
        steps = int((0.1 + 0.05 * np.linalg.norm(b - a)) * 120)
        fine.append(a + (b - a) * _glide(steps)[:, None])
    path = np.concatenate(fine)
    reach = 12
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / 4.2) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(path, ((reach, reach), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(padded[:, i], kernel, "valid") for i in (0, 1)], axis=1)
    seen = np.concatenate([smooth[:-1:4], smooth[-1:]])
    return seen + rng.normal(0, 0.05, seen.shape)


def swept(cfg: Config, word: str, miss: float, rng: np.random.Generator) -> np.ndarray:
    """The same sweep through a puppet hand and the real reflex: pinch, filters and all."""
    aims = aimed(word, miss, rng)
    frames = int(rng.integers(5, 11))  # per letter
    steady = rng.uniform()  # from human easing (0) to a constant speed (1)
    pace = steady * np.arange(1, frames + 1) / frames + (1 - steady) * _glide(frames)
    path = [aims[0]] * int(rng.integers(4, 8))
    for a, b in zip(aims[:-1], aims[1:], strict=True):
        path += list(a + (b - a) * pace[:, None])
    path += [aims[-1]] * int(rng.integers(3, 8))
    shown = [(aims[0], 0.0)] * 8 + [(p, 1.0) for p in path] + [(aims[-1], 0.0)] * 5

    (x0, x1), (y0, y1) = cfg.reach.x, cfg.reach.y
    left, top, right, bottom = REACH
    reflex = Reflex(cfg, (1600, 900))
    reflex.mode = Mode.TYPE
    for i, ((x, y), pinch) in enumerate(shown):
        at = (
            x0 + (x - left) / (right - left) * (x1 - x0),
            y0 + (y - top) / (bottom - top) * (y1 - y0),
        )
        seed = int(rng.integers(1 << 31))
        t_ms = i * 33
        hand = puppet.hand(at=at, pinch=pinch, t_ms=t_ms, jitter=0.02, seed=seed)
        for event in reflex.update(t_ms, hand)[0]:
            if isinstance(event, StrokeDone):
                return event.stroke.points
    return np.zeros((0, 2))


def simulate(cfg: Config, scribe: Scribe, seed: int = 1) -> dict[str, list[Sweep]]:
    rng = np.random.default_rng(seed)
    owner = COMMON.split() * 8
    often = np.exp(scribe.logf)
    sample = [scribe.words[i] for i in rng.choice(len(often), 500, p=often / often.sum())]
    sets = {}
    for miss in (0.5, 0.67):
        for name, words in (("25 common words", owner), ("the vocabulary", sample)):
            sets[f"drawn, {name}, keys missed by {miss}"] = [
                Sweep(w, drawn(w, miss, rng), "simulated") for w in words
            ]
    for miss in (0.25, 0.5):
        sets[f"through the reflex, the vocabulary, keys missed by {miss}"] = [
            Sweep(w, swept(cfg, w, miss, rng), "simulated") for w in sample[:300]
        ]
    return sets


# -- the report ------------------------------------------------------------


def report(scribe: Scribe, sets: dict[str, list[Sweep]]) -> dict[str, Score]:
    """Judge every set, print a line for each, and say how the gates went."""
    scores = {name: judge(scribe, sweeps) for name, sweeps in sets.items()}
    for name, score in scores.items():
        print(f"{name}\n  {score}")
        if name in GATES:
            verdict = "PASS" if passed(name, score) else "FAIL"
            print(f"  gate 2 (top-3 at least {GATES[name]:.0%}): {verdict}")
    return scores


def passed(name: str, score: Score) -> bool:
    return score.top3 >= GATES.get(name, 0.0)


def report_tuning(scribe: Scribe, sets: dict[str, list[Sweep]], cache: Path) -> int:
    first, held_out = split(sets)
    if not held_out:
        print(f"Tuning needs more than {TUNE_ON} sweeps, or nothing is left to judge it by.")
        return 1
    tuned = tune(scribe, first)
    print("Held-out words, with the numbers you have:")
    before = report(scribe, held_out)
    print("\nHeld-out words, tuned:")
    after = report(Scribe(tuned, cache), held_out)
    # Top-1 and top-3 together: the first is what gets typed, the second is what the gate asks.
    gain = sum(after[k].top1 + after[k].top3 - before[k].top1 - before[k].top3 for k in held_out)
    if gain <= 0:
        print("\nNo better on words it had not seen: keep the numbers you have.")
        return 0
    print("\nBetter. Put this into ~/.keymouse/config.toml:\n\n[scribe]")
    for name in TUNED:
        print(f"{name} = {getattr(tuned, name)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 2: how well are sweeps understood?")
    parser.add_argument("files", nargs="*", type=Path, help="recordings, default: all of them")
    parser.add_argument("--tune", action="store_true", help="fit the [scribe] numbers")
    parser.add_argument("--simulate", action="store_true", help="use simulated sweeps")
    args = parser.parse_args(argv)

    cfg = config.load()
    cache = config.HOME / "cache"
    scribe = Scribe(cfg.scribe, cache)
    if args.simulate:
        sets = simulate(cfg, scribe)
    else:
        sweeps = load(args.files or sorted((config.HOME / "recordings").glob("*.jsonl")))
        if not sweeps:
            print("No recordings yet. Make some: python -m keymouse.tools.record --mouse")
            return 1
        sets = {source: [s for s in sweeps if s.source == source] for source in GATES}
        sets = {source: of_source for source, of_source in sets.items() if of_source}
    if args.tune:
        return report_tuning(scribe, sets, cache)
    scores = report(scribe, sets)
    return 0 if all(passed(name, score) for name, score in scores.items()) else 1


if __name__ == "__main__":
    sys.exit(main())
