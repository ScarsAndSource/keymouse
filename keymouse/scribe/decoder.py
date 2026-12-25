"""A line drawn through the keys becomes a ranked list of words.

Every word is a way from key to key. A rough look compares the line, point by point, with all of
them (as SHARK2 does), each moved and stretched a little towards it: a hand in the air is off by
much the same all along a word. The best then get a careful look, which finds where on the line each
letter was passed, whatever the speed, the corners cut or a pause on the way. How far the keys were
missed, how straight the line went between them and how common the word is decide. The first and
the last letter count less: that is where the fingers join and part.

Scores are log-likelihoods up to a constant: a lead of 1 means about e times as likely.
"""

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import BinaryIO

import numpy as np

from keymouse.config import ScribeCfg
from keymouse.contracts import Candidate
from keymouse.layout import KEYS

log = logging.getLogger(__name__)

CODE_VERSION = 6  # bump when the templates below would come out differently: it voids the cache
OWN_WORD_ZIPF = 4.5  # your own words count as at least this common
CONTRACTION_LEAD = 1.0  # "don't" is ten times as common as "dont": offer only the former
RUDE = {
    "shit", "shits", "fuck", "fucks", "fucked", "fucking",
    "bitch", "cunt", "cock", "dick", "slut", "whore",
}  # fmt: skip
ODD_PAIR = 1.0  # zipf: nearly every pair of letters is on some list, few are words
RUDE_HANDICAP = 2.0  # zipf: "sit" must never come out as its neighbour; the orbs still offer it
LN10 = math.log(10)
BATCH = 4096

# Reading a line, next to what [scribe] says. Lengths in key widths.
OFFSET = 0.4  # how far the whole line lies beside the word, each way
OFFSET_SHARE = 0.6  # of the mean distance: the rest is chance
SCALE = 0.1  # by how much it is drawn too large or too small
FIRM = 5.0  # key widths squared: a word that spreads less than this is hardly ever stretched
STRETCH = 0.7, 1.4
STRAY = 6.0  # for each key width before the first letter and after the last one
BACK = 6.0  # for each key width against the way to the next letter
ROUGH = 0.4  # the first look: how far each point may be off
CAREFUL = 150  # words that get the second look
SPACING, MOST_POINTS = 0.4, 60
ASKED = 40  # words that the prior is asked about
LONGEST = 24  # letters, doubles counted once

CENTRES = np.array(list(KEYS.values()), np.float32)
LETTER = {c: i for i, c in enumerate(KEYS)}
Prior = Callable[[list[str]], np.ndarray]


# -- geometry, shared with the spells --------------------------------------


def clean(points) -> np.ndarray:
    """An (n, 2) float array without NaN or infinite points."""
    p = np.asarray(points, dtype=float)
    p = p[:, :2] if p.ndim == 2 and p.shape[1] >= 2 else np.zeros((0, 2))
    return p[np.isfinite(p).all(axis=1)]


def path_length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def resample(p: np.ndarray, n: int) -> np.ndarray:
    """n points equally spaced along the path. Works on one path or a batch (..., m, 2)."""
    batch = p.reshape(-1, *p.shape[-2:])
    steps = np.linalg.norm(np.diff(batch, axis=1), axis=2)
    along = np.concatenate([np.zeros((len(batch), 1)), np.cumsum(steps, axis=1)], axis=1)
    want = along[:, -1:] * np.linspace(0, 1, n)
    # The segment each wanted point falls in: the last vertex at or before it.
    seg = (along[:, None, 1:-1] <= want[:, :, None]).sum(axis=2)
    rows = np.arange(len(batch))[:, None]
    length = steps[rows, seg] if steps.shape[1] else np.zeros_like(want)
    t = np.divide(want - along[rows, seg], length, out=np.zeros_like(want), where=length > 0)
    a, b = batch[rows, seg], batch[rows, np.minimum(seg + 1, batch.shape[1] - 1)]
    return (a + (b - a) * t[..., None]).reshape(*p.shape[:-2], n, 2)


def shape(p: np.ndarray) -> np.ndarray:
    """The path without its place and size: centred on its mean, larger side 1."""
    centred = p - p.mean(axis=-2, keepdims=True)
    extent = np.ptp(p, axis=-2).max(axis=-1)[..., None, None]
    return centred / np.maximum(extent, 1e-6)


def gaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances between corresponding points."""
    d = a - b
    return np.sqrt(np.einsum("...i,...i->...", d, d))


def mean_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return gaps(a, b).mean(axis=-1)


# -- the vocabulary --------------------------------------------------------


def letters_of(word: str) -> str:
    """The keys a sweep of this word visits: "hello" is h, e, l, o."""
    return re.sub(r"(.)\1+", r"\1", re.sub("[^a-z]", "", word.lower()))


def vocabulary(cfg: ScribeCfg) -> list[tuple[str, float]]:
    """(word, zipf frequency) for every word worth offering, spelled as it will be typed."""
    from wordfreq import top_n_list, zipf_frequency  # slow to import, and needless with a cache

    common = {
        w: zipf_frequency(w, "en")
        for w in top_n_list("en", cfg.vocabulary)
        if re.fullmatch(r"[a-z]+('[a-z]+)*", w)
    }
    for w in [w for w in common if "'" in w]:
        bare = w.replace("'", "")
        if common.get(bare, math.inf) <= common[w] - CONTRACTION_LEAD:
            del common[bare]
    for w in cfg.my_words:
        common.pop(w.lower(), None)  # your spelling replaces ours
    for w in RUDE & common.keys():
        common[w] -= RUDE_HANDICAP
    own = {w: max(OWN_WORD_ZIPF, zipf_frequency(w, "en")) for w in cfg.my_words}
    return [(w, z) for w, z in {**common, **own}.items() if len(letters_of(w)) >= 2]


def _hindi() -> dict[str, float]:
    """word: zipf, the list in hinglish.txt."""
    from keymouse.scribe.speller import _hinglish  # not above: it needs this module itself

    return _hinglish()[0]


def drawable(cfg: ScribeCfg) -> list[tuple[str, float]]:
    """The vocabulary, with Hindi in Latin letters and chat words, in every usual spelling."""
    from keymouse.scribe.speller import SHORT_WORDS

    own = {w.lower(): w for w in cfg.my_words}  # your spelling replaces ours here as well
    found = {
        w: z - ODD_PAIR * (len(w) == 2 and w not in SHORT_WORDS and w.lower() not in own)
        for w, z in vocabulary(cfg)
        if len(letters_of(w)) <= LONGEST
    }
    for word, z in _hindi().items():
        if 2 <= len(letters_of(word)) <= LONGEST:
            w = own.get(word, word)
            found[w] = max(z, found.get(w, 0.0))
    return list(found.items())


def build(words: list[str], n: int) -> np.ndarray:
    """(len(words), n, 2): every word as n points equally spaced along its keys."""
    paths = [[KEYS[c] for c in letters_of(w)] for w in words]
    longest = max(map(len, paths))
    # Staying on the last key adds no length, so padding does not change a path.
    padded = np.array([p + [p[-1]] * (longest - len(p)) for p in paths])
    parts = [resample(padded[i : i + BATCH], n) for i in range(0, len(padded), BATCH)]
    return np.concatenate(parts).astype(np.float32)


# -- the decoder -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Near:
    """The words that may be meant, and the line that was drawn."""

    index: np.ndarray  # into Scribe.words
    logf: np.ndarray
    keys: np.ndarray  # (words, letters, 2): the places of their letters, the last one repeated,
    # after the whole word was moved and stretched a little towards the line
    size: np.ndarray  # letters
    moved: np.ndarray  # what that costs
    line: np.ndarray  # (n, 2), equally spaced
    step: float  # key widths between its points

    def score(self, cfg: ScribeCfg) -> np.ndarray:
        return cfg.freq_weight * self.logf - self.moved - self._cost(cfg)

    def best(self, k: int, cfg: ScribeCfg) -> "Near":
        """Only the k likeliest."""
        keep = np.argsort(-self.score(cfg), kind="stable")[:k]
        words = (a[keep] for a in (self.index, self.logf, self.keys, self.size, self.moved))
        return Near(*words, self.line, self.step)

    def _cost(self, cfg: ScribeCfg) -> np.ndarray:
        """What it costs to lead the line past all letters of each word in turn, at best.

        cost[w, i]: the letters so far are done, the last of them at point i. The next letter may
        lie at any later point j, and everything from i to j has to be near the straight way
        between the two and to go forward on it. Sums along the line make this one minimum.
        """
        order = np.argsort(-self.size, kind="stable")  # longest first: the finished ones drop out
        size, keys = self.size[order], self.keys[order]
        x, y = self.line.T[:, None]
        dx, dy = np.diff(self.line, axis=0).T
        along = self.step * np.arange(len(self.line), dtype=np.float32)
        aside = self.step / (2 * cfg.sigma_shape**2)

        def misses(letter: int, m: int, sigma: float) -> np.ndarray:
            kx, ky = keys[:m, letter].T[:, :, None]
            return ((x - kx) ** 2 + (y - ky) ** 2) / (2 * sigma**2)

        cost = misses(0, len(size), cfg.sigma_ends) + STRAY * along
        rest = STRAY * (along[-1] - along)
        total = np.empty(len(size), np.float32)
        for letter in range(1, keys.shape[1]):
            m, on = (int(np.count_nonzero(size > n)) for n in (letter, letter + 1))
            a = keys[:m, letter - 1]
            way = keys[:m, letter] - a
            length = np.sqrt((way**2).sum(axis=1))
            ux, uy = (way / length[:, None]).T[:, :, None]
            px, py = x - a[:, 0, None], y - a[:, 1, None]
            t = np.minimum(np.maximum(px * ux + py * uy, 0), length[:, None])
            passed = np.cumsum(((px - t * ux) ** 2 + (py - t * uy) ** 2) * aside, axis=1)
            passed[:, 1:] += np.cumsum(np.maximum(-(dx * ux + dy * uy), 0) * BACK, axis=1)
            reached = np.minimum.accumulate(cost[:m] - passed, axis=1) + passed
            ended = reached[on:] + misses(letter, m, cfg.sigma_ends)[on:] + rest
            total[order[on:m]] = ended.min(axis=1)
            cost = reached[:on] + misses(letter, on, cfg.sigma_loc)
        return total


class Scribe:
    """Not thread safe: one thread reads and learns."""

    def __init__(self, cfg: ScribeCfg, cache_dir: Path | None = None, extra_words=()):
        """extra_words: what the user has taught the app, on top of the vocabulary."""
        self.cfg = cfg
        self.words, zipf, self.templates, self._places = _load(cfg, cache_dir)
        self.logf = (zipf * LN10).astype(np.float32)
        self._sum_up()
        self.learn(*extra_words)

    def _sum_up(self) -> None:
        """What the first look needs, so that it is hardly more than one product with the line."""
        self._sizes = 1 + (np.diff(self._places.astype(int), axis=1) != 0).sum(axis=1)
        self._flat = self.templates.reshape(len(self.words), -1)
        self._middles = self.templates.mean(axis=1)
        squares = np.einsum("ij,ij->i", self._flat, self._flat) / self.templates.shape[1]
        self._spreads = squares - (self._middles**2).sum(axis=1)
        self._lasts = self._places[np.arange(len(self.words)), self._sizes - 1]

    def learn(self, *words: str) -> None:
        """From now on these are words like any other."""
        own = np.float32(OWN_WORD_ZIPF * LN10)
        known = {w.lower(): i for i, w in enumerate(self.words)}
        for i in {known[w.lower()] for w in words if w.lower() in known}:
            self.logf[i] = max(self.logf[i], own)
        new = [w for w in dict.fromkeys(words) if w.lower() not in known]
        new = [w for w in new if 2 <= len(letters_of(w)) <= LONGEST]
        if not new:
            return
        self.words = self.words + new
        self.logf = np.append(self.logf, np.full(len(new), own))
        self.templates = np.concatenate([self.templates, build(new, self.cfg.points)])
        self._places = np.concatenate([self._places, _places(new)])
        self._sum_up()

    def is_tap(self, points) -> bool:
        """Judged by how far it got, not how long it is: an unsteady tap wanders on the spot."""
        p = clean(points)
        return not len(p) or float(np.linalg.norm(p - p[0], axis=1).max()) < self.cfg.tap

    def measure(self, points) -> Near | None:
        """None when the line goes nowhere, or nowhere near any word."""
        p = clean(points)
        length = path_length(p)
        if length == 0:
            return None
        rough = resample(p, self.cfg.points).astype(np.float32)
        first, last = (np.linalg.norm(CENTRES - rough[i], axis=1) for i in (0, -1))
        far = np.maximum(first[self._places[:, 0]], last[self._lasts])
        near = np.flatnonzero(far <= self.cfg.prune)
        if not len(near):
            near = np.flatnonzero(far <= 2 * self.cfg.prune)
        if not len(near):
            return None
        # A rough look, point by point, leaves few enough for a careful one. Moving and stretching
        # each word towards the line leaves the rest of the gap.
        flat, n = rough.ravel(), len(rough)
        middle, sum_up = rough.mean(axis=0), (self._flat @ flat)[near] / n
        centre = self._middles[near]
        spread = self._spreads[near]
        goes_along = sum_up - centre @ middle
        stretch = (goes_along + FIRM) / (spread + FIRM)
        np.clip(stretch, *STRETCH, out=stretch)
        off = middle - centre
        gap = (
            np.dot(flat, flat) / n - middle @ middle + stretch * (stretch * spread - 2 * goes_along)
        )
        beside = (off**2).sum(axis=1)
        gap += (1 - OFFSET_SHARE) * beside
        moved = OFFSET_SHARE**2 * beside / (2 * OFFSET**2) + (stretch - 1) ** 2 / (2 * SCALE**2)
        likely = self.cfg.freq_weight * self.logf[near] - gap / (2 * ROUGH**2)
        keep = slice(None)
        if len(near) > CAREFUL:
            keep = np.sort(np.argpartition(-likely, CAREFUL)[:CAREFUL])
        near, centre, stretch, moved = near[keep], centre[keep], stretch[keep], moved[keep]
        centre, to = centre[:, None], (centre + OFFSET_SHARE * off[keep])[:, None]
        size = self._sizes[near]
        n = min(MOST_POINTS, max(8, round(length / SPACING)))
        return Near(
            index=near,
            logf=self.logf[near],
            keys=to + stretch[:, None, None] * (CENTRES[self._places[near, : size.max()]] - centre),
            size=size,
            moved=moved,
            line=resample(p, n).astype(np.float32),
            step=length / (n - 1),
        )

    def decode(self, points, k: int = 5, prior: Prior | None = None) -> list[Candidate]:
        """The k likeliest words, best first. Empty when the line looks like no word at all.

        prior: what speaks for each of these words besides the line, such as the word before, as
        natural logarithms. It is asked about the best few dozen only.
        """
        near = self.measure(points)
        if near is None:
            return []
        scores = near.score(self.cfg)
        best = np.argsort(-scores, kind="stable")[: max(k, ASKED) if prior else k]
        words, scores = [self.words[i] for i in near.index[best]], scores[best]
        if prior:
            scores = scores + np.asarray(prior(words), dtype=float)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Candidate(words[i], float(scores[i])) for i in order]


def _places(words: list[str]) -> np.ndarray:
    """The numbers of the keys of each word, the last one repeated."""
    paths = [[LETTER[c] for c in letters_of(w)] for w in words]
    return np.array([p + [p[-1]] * (LONGEST - len(p)) for p in paths], np.uint8)


# -- the cache -------------------------------------------------------------

Made = tuple[list[str], np.ndarray, np.ndarray, np.ndarray]  # words, zipf, templates, places


def _load(cfg: ScribeCfg, cache_dir: Path | None) -> Made:
    if cache_dir is None:
        return _make(cfg)
    inputs = [
        CODE_VERSION,
        version("wordfreq"),
        cfg.vocabulary,
        cfg.my_words,
        cfg.points,
        KEYS,
        OWN_WORD_ZIPF,
        CONTRACTION_LEAD,
        ODD_PAIR,
        sorted(_hindi().items()),
    ]
    key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"scribe-{key}.npz"
    try:
        # Our own handle: np.load leaves its one open on a damaged file, and Windows would then
        # refuse to replace it.
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            words, zipf = z["words"].tolist(), z["zipf"]
            templates, places = z["templates"], z["places"]
        n = len(words)
        if (
            templates.shape == (n, cfg.points, 2)
            and zipf.shape == (n,)
            and places.shape == (n, LONGEST)
        ):
            return words, zipf, templates, places
        log.warning("scribe cache has the wrong shape, rebuilding")
    except FileNotFoundError:
        pass
    except Exception as e:  # zipfile, zlib and numpy each fail in their own way on a damaged file
        log.warning("scribe cache is unreadable, rebuilding: %s", e)
    made = _make(cfg)
    try:
        _save(path, *made)
    except OSError as e:
        log.warning("scribe cache not written: %s", e)
    return made


def _make(cfg: ScribeCfg) -> Made:
    words, zipf = zip(*drawable(cfg), strict=True)
    return list(words), np.array(zipf), build(list(words), cfg.points), _places(list(words))


def _save(path: Path, words: list[str], *parts: np.ndarray):
    names = ("words", "zipf", "templates", "places")
    arrays = dict(zip(names, (np.array(words), *parts), strict=True))
    write_whole(path, lambda f: np.savez(f, **arrays))
    for old in path.parent.glob("scribe-*.npz"):
        if old != path:
            old.unlink(missing_ok=True)


def write_whole(path: Path, write: Callable[[BinaryIO], None]):
    """Write beside the file and move into place, so a crash never leaves half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
