"""A sweep across the keys becomes a ranked list of words (SHARK2 style).

Every word is a path through its key centres. A sweep is compared with all of them three times:
where it is on the keyboard, what shape it has whatever its place and size, and where it starts and
ends. The ends count again because people settle there, while filters and haste cut the corners in
between: they are what tells "hello" from "help". How common the word is decides the rest.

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

CODE_VERSION = 2  # bump when the templates below would come out differently: it voids the cache
OWN_WORD_ZIPF = 4.5  # your own words count as at least this common
CONTRACTION_LEAD = 1.0  # "don't" is ten times as common as "dont": offer only the former
RUDE = {
    "shit", "shits", "fuck", "fucks", "fucked", "fucking",
    "bitch", "cunt", "cock", "dick", "slut", "whore",
}  # fmt: skip
RUDE_HANDICAP = 2.0  # zipf: "sit" must never come out as its neighbour; the orbs still offer it
BATCH = 4096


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
    """The words that start and end where the sweep does, and how far each is from it."""

    index: np.ndarray  # into Scribe.words
    loc: np.ndarray  # root mean square over the path: one letter far off costs more than many near
    shape: np.ndarray
    ends: np.ndarray  # first and last point together
    logf: np.ndarray

    def score(self, cfg: ScribeCfg) -> np.ndarray:
        return cfg.freq_weight * self.logf - 0.5 * (
            (self.loc / cfg.sigma_loc) ** 2
            + (self.shape / cfg.sigma_shape) ** 2
            + (self.ends / cfg.sigma_ends) ** 2
        )


class Scribe:
    def __init__(self, cfg: ScribeCfg, cache_dir: Path | None = None):
        self.cfg = cfg
        self.words, zipf, self.templates = _load(cfg, cache_dir)
        self.logf = zipf * math.log(10)
        self._shapes = shape(self.templates)
        self._ends = self.templates[:, [0, -1]]

    def is_tap(self, points) -> bool:
        """Judged by how far it got, not how long it is: an unsteady tap wanders on the spot."""
        p = clean(points)
        return not len(p) or float(np.linalg.norm(p - p[0], axis=1).max()) < self.cfg.tap

    def measure(self, points) -> Near | None:
        """None when the sweep goes nowhere."""
        p = clean(points)
        if path_length(p) == 0:
            return None
        stroke = resample(p, self.cfg.points).astype(np.float32)
        ends = gaps(self._ends, stroke[[0, -1]])
        off = ends.max(axis=1)
        near = np.flatnonzero(off <= self.cfg.prune)
        if not len(near):
            near = np.flatnonzero(off <= 2 * self.cfg.prune)
        return Near(
            index=near,
            loc=np.sqrt((gaps(self.templates[near], stroke) ** 2).mean(axis=1)),
            shape=mean_gap(self._shapes[near], shape(stroke)),
            ends=np.hypot(*ends[near].T),
            logf=self.logf[near],
        )

    def decode(self, points, k: int = 5) -> list[Candidate]:
        """The k likeliest words, best first. Empty when the sweep looks like no word at all."""
        near = self.measure(points)
        if near is None:
            return []
        scores = near.score(self.cfg)
        best = np.argsort(-scores, kind="stable")[:k]
        return [Candidate(self.words[near.index[i]], float(scores[i])) for i in best]


# -- the cache -------------------------------------------------------------


def _load(cfg: ScribeCfg, cache_dir: Path | None) -> tuple[list[str], np.ndarray, np.ndarray]:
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
    ]
    key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"scribe-{key}.npz"
    try:
        # Our own handle: np.load leaves its one open on a damaged file, and Windows would then
        # refuse to replace it.
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            words, zipf, templates = z["words"].tolist(), z["zipf"], z["templates"]
        if templates.shape == (len(words), cfg.points, 2) and zipf.shape == (len(words),):
            return words, zipf, templates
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


def _make(cfg: ScribeCfg) -> tuple[list[str], np.ndarray, np.ndarray]:
    words, zipf = zip(*vocabulary(cfg), strict=True)
    return list(words), np.array(zipf), build(list(words), cfg.points)


def _save(path: Path, words: list[str], zipf: np.ndarray, templates: np.ndarray):
    arrays = {"words": np.array(words), "zipf": zipf, "templates": templates}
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
