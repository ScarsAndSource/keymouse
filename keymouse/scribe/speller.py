"""From taps to words: what was meant, how sure that is, and what may come next.

A noisy channel. A word is as likely as it is common, times how well the taps fit it. A tap lands
around the key it meant, and now and then one is missed, one is too many, one bounces or two trade
places. At most one of those per word: with more, almost anything could have been meant.

Scores are natural logarithms: a lead of 1 means e times as likely.
"""

import hashlib
import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from keymouse.config import ScribeCfg
from keymouse.layout import KEYS
from keymouse.scribe.decoder import OWN_WORD_ZIPF, RUDE, vocabulary, write_whole

log = logging.getLogger(__name__)

CODE_VERSION = 1  # bump when the arrays below would come out differently: it voids the cache
LONGEST = 24  # letters; more is no word
# Key widths: how far a tap strays from its key, each way. In simulation 0.38 lost little against
# the true value for strays of 0.25 to 0.45, while larger guesses rewrote far more unknown words.
SIGMA = 0.38
LN10 = math.log(10)

# What each accident costs. The chance that it happens, and for a tap that belongs to no letter
# also the chance that it lands just there, on a board of some 40 square key widths.
SLIP = 8.0  # a tap nowhere near its letter: the wrong letter was meant
MISSED = 4.0
MISSED_DOUBLE = 2.5  # the second tap of a double letter is the easiest one to miss
EXTRA = 8.0
DOUBLED = 4.5  # an extra tap right where the last one was
SWAPPED = 5.5
BOUNCE = 0.6  # key widths: nearer than this to the last tap is "right where it was"

TOSS_UP = 0.6  # two words this close: do not choose between them
FAR_BEHIND = 5.0  # a word this much less likely than the first is not worth showing

# How common a word must be (zipf) to be left alone whatever the taps say. Lists made from the web
# hold slips as well ("recieve", "thr"), and among short ones those reach further up.
NORMAL, NORMAL_SHORT, SHORT = 3.1, 3.6, 3
UNKNOWN = 2.5  # zipf of a word on no list: a name, a word of another language
UNKNOWN_PER_LETTER = 0.4  # less for each letter past SHORT: long ones are rarely made up
NAME = 0.7  # zipf: shift costs a tap, so a capital letter was meant

# What people type on purpose, whatever the lists say.
_CHAT = """
    aww bday brb btw fr gm gn gud hbu hmm hmmm idc idk ikr imo jk kk lmk msg ngl nm np nvm okk omw
    pls plz ppl rn smh tbh thx tmr tmrw ttyl ty tysm wbu wdym wyd xd yea yep yup
"""
CHAT = frozenset(_CHAT.split())
# Wrong in more than one place, or common enough as a slip to look like a word.
_PAIRS = """
    accomodate:accommodate acheive:achieve accross:across adress:address agian:again
    apparantly:apparently arguement:argument basicly:basically becasue:because becuase:because
    begining:beginning beleive:believe buisness:business calender:calendar collegue:colleague
    comming:coming completly:completely definately:definitely definatly:definitely
    definetly:definitely diffrent:different dissapear:disappear dissapoint:disappoint
    embarass:embarrass enviroment:environment existance:existence finaly:finally
    foward:forward freind:friend goverment:government gratefull:grateful happend:happened
    immediatly:immediately independant:independent intresting:interesting knowlege:knowledge
    libary:library neccessary:necessary necesary:necessary noticable:noticeable
    occured:occurred occuring:occurring prefered:preferred probaly:probably
    publically:publicly realy:really recieve:receive recieved:received recomend:recommend
    refered:referred seperate:separate seperately:separately succesful:successful
    successfull:successful suprise:surprise tommorow:tomorrow tommorrow:tomorrow
    tomorow:tomorrow truely:truly untill:until usefull:useful wether:whether wich:which
    wierd:weird writting:writing
"""
MISSPELLED = dict(pair.split(":") for pair in _PAIRS.split())
# Never offered unless you typed it; decoder.RUDE knows whole words only.
RUDE_ROOTS = ("fuck", "shit", "bitch", "cunt", "whore", "nigg", "faggot")
CLEAR_CONTRACTION = 3.5  # zipf

WORD = re.compile("[A-Za-z]+")
NOBODY = len(KEYS)  # the key index past the end of a word
LETTERS = {c: i for i, c in enumerate(KEYS)}
CENTRES = np.array(list(KEYS.values()))


@dataclass(frozen=True, slots=True)
class Guess:
    options: tuple[str, ...] = ()  # up to three, for the strip
    best: str | None = None  # the likeliest other word, None when what was typed is a word
    lead: float = -math.inf  # how much likelier `best` is than what was typed
    known: bool = False  # what was typed is a word


def bare(word: str) -> str:
    """The letters you tap for it: "don't" is dont."""
    return re.sub("[^a-z]", "", word.lower())


class Speller:
    """Not thread safe: one thread reads and learns."""

    def __init__(self, cfg: ScribeCfg, cache_dir: Path | None = None):
        words, zipf, self._keys, self._rare, self._rare_zipf = _load(cfg, cache_dir)
        self._words = words
        self._logf = (zipf * LN10).astype(np.float32)
        self._len = np.array([len(bare(w)) for w in words])
        self._zipf = dict(zip(words, zipf.tolist(), strict=True))
        self._offer = np.array([_polite(w) for w in words])
        self._own = {w.lower() for w in cfg.my_words}
        # Words with one right spelling, whatever the taps say.
        self._spelled = {"i": "I", **MISSPELLED}
        for w in sorted((w for w in words if "'" in w), key=self._zipf.get):
            # The vocabulary drops "dont" where it nearly always means "don't", and keeps "were".
            if self._zipf[w] >= CLEAR_CONTRACTION and bare(w) not in self._zipf:
                self._spelled[bare(w)] = _i(w)
        for w in cfg.my_words:
            self._spelled.pop(w.lower(), None)
            if w != w.lower():
                self._spelled[w.lower()] = w
        self._past: list[tuple] = []  # (tap, state) for each tap of the word read last

    def learn(self, *words: str):
        """From now on these are words like any other. Lower case."""
        self._own.update(words)
        new = []
        for word in dict.fromkeys(words):
            self._spelled.pop(word, None)
            if word not in self._zipf and 2 <= len(bare(word)) <= LONGEST:
                self._zipf[word] = OWN_WORD_ZIPF
                new.append(word)
        if not new:
            return
        self._words += new
        self._logf = np.append(self._logf, np.full(len(new), OWN_WORD_ZIPF * LN10, np.float32))
        self._len = np.append(self._len, [len(bare(w)) for w in new])
        self._offer = np.append(self._offer, np.ones(len(new), bool))
        self._keys = np.concatenate([self._keys, _keys(new)], axis=1)
        self._past.clear()

    def known(self, word: str) -> bool:
        """A normal word, never to be corrected."""
        w = word.lower()
        if w in self._own or w in CHAT or w in RUDE:
            return True
        enough = NORMAL_SHORT if len(w) <= SHORT else NORMAL
        return w not in self._spelled and self._zipf.get(w, 0.0) >= enough

    def guess(self, typed: str, at: Sequence[tuple[float, float]]) -> Guess:
        """typed: the letters as they stand in the text. at: where each was tapped, key widths."""
        if not WORD.fullmatch(typed) or len(typed) > LONGEST or len(at) != len(typed):
            return Guess()
        w = typed.lower()
        dress = _dress(typed)
        if dress is None:  # "iPhone": every shift was a tap of its own, so it was meant
            return Guess(known=True)
        costs = _costs(at)
        whole, unfinished = self._scores(costs, at)
        known = self.known(w)
        mine = self._as_typed(typed, costs)
        likely = [
            (score, i, scores is whole)
            for scores in (whole, unfinished)
            for i in _top(scores, 6)
            if (score := float(scores[i])) > -math.inf and self._words[i] != w
        ]
        likely.sort(key=lambda found: -found[0])
        best, lead = None, -math.inf
        if w in self._spelled:
            best, lead = dress(self._spelled[w]), math.inf
        elif not known and len(w) > 1 and not re.search(r"(.)\1\1$", w):  # "sooo" is meant
            finished = [(score, i) for score, i, done in likely if done]
            if finished:
                best = dress(self._words[finished[0][1]])
                lead = finished[0][0] - mine
                if len(finished) > 1 and finished[0][0] - finished[1][0] < TOSS_UP:
                    lead = min(lead, 0.0)
        shown = max([mine] + [score for score, _, _ in likely[:1]]) - FAR_BEHIND
        ranked = [dress(self._words[i]) for score, i, _ in likely if score > shown]
        # What you typed comes first when it is in doubt, then what it would become.
        doubt = ([] if known else [typed]) + ([best] if lead > 0 else [])
        options = tuple(o for o in dict.fromkeys(doubt + ranked) if not known or o != typed)[:3]
        return Guess(options, best, lead, known)

    def _as_typed(self, typed: str, costs: np.ndarray) -> float:
        w = typed.lower()
        zipf = self._zipf.get(w) or self._rarity(w)
        zipf = max(zipf, UNKNOWN - UNKNOWN_PER_LETTER * max(0, len(w) - SHORT))
        zipf += NAME * (typed != w)
        return zipf * LN10 - float(sum(row[LETTERS[c]] for row, c in zip(costs, w, strict=True)))

    def _rarity(self, w: str) -> float:
        i = int(np.searchsorted(self._rare, w.encode()))
        return float(self._rare_zipf[i]) if self._rare[i : i + 1] == w.encode() else 0.0

    def _scores(self, costs: np.ndarray, at) -> tuple[np.ndarray, np.ndarray]:
        """For every word: how likely it is meant, and how likely it is where this is going."""
        n = len(costs)
        exact, missed, extra = self._read(costs, at)
        left = self._len - n  # letters more than taps
        whole = np.where(left == 0, exact, np.inf)
        whole = np.where(left == 1, np.minimum(missed, exact + self._missing(n)), whole)
        whole = np.where(left == -1, extra, whole)
        going = np.where(left > 0, exact, np.inf)
        going = np.where(left > 1, np.minimum(going, missed), going)
        worst = n + 10.0  # a good tap costs 1 on average
        return tuple(
            np.where((cost < worst) & self._offer, self._logf - cost, -np.inf)
            for cost in (whole, going)
        )

    def _missing(self, n: int):
        """What it costs to have missed letter n, for every word."""
        if not n:
            return MISSED
        double = self._keys[n] == self._keys[n - 1]
        return np.where(double, np.float32(MISSED_DOUBLE), np.float32(MISSED))

    def _read(self, costs: np.ndarray, at) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The cost of the taps so far for every word, by how many letters they used up.

        Only new taps are worked out: a word grows by one tap at a time.
        """
        same = 0
        for tap, (old, _) in zip(at, self._past, strict=False):
            if tuple(tap) != old:
                break
            same += 1
        del self._past[same:]
        none = np.full(len(self._words), np.inf, np.float32)
        before = (np.zeros_like(none), none, none, none)
        for n in range(len(self._past), len(costs)):
            clean, swapped, missed, extra = self._past[-1][1] if self._past else before
            here = costs[n][self._keys[n]]
            after = costs[n][self._keys[n + 1]]
            bounced = n and math.dist(at[n], at[n - 1]) < BOUNCE
            state = (
                clean + here,
                swapped + here,
                np.minimum(missed, clean + self._missing(n)) + after,
                clean + (DOUBLED if bounced else EXTRA),
            )
            if n:
                last = self._keys[n - 1]
                two_ago = self._past[-2][1][0] if n > 1 else before[0]
                trade = two_ago + costs[n - 1][self._keys[n]] + costs[n][last] + SWAPPED
                state = (
                    state[0],
                    np.minimum(state[1], trade),
                    state[2],
                    np.minimum(state[3], extra + costs[n][last]),
                )
            self._past.append((tuple(at[n]), state))
        clean, swapped, missed, extra = self._past[-1][1]
        return np.minimum(clean, swapped), missed, extra


def _costs(at) -> np.ndarray:
    """(taps, letters + 1): what it costs to have meant that letter with that tap."""
    d2 = ((np.asarray(at, dtype=float)[:, None] - CENTRES) ** 2).sum(axis=2)
    costs = -np.logaddexp(-0.5 * d2 / SIGMA**2, -SLIP)
    past_the_end = np.full((len(costs), 1), np.inf)
    return np.concatenate([costs, past_the_end], axis=1).astype(np.float32)


def _top(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    best = np.argpartition(-scores, k - 1)[:k]
    return best[np.argsort(-scores[best], kind="stable")].tolist()


def _dress(typed: str):
    """How to write another word in the same case, None when the case follows no rule."""
    if typed.islower():
        return _i
    if typed[0].isupper() and (typed[1:].islower() or len(typed) == 1):
        return lambda w: w[0].upper() + _i(w)[1:]
    return str.upper if typed.isupper() else None


def _polite(w: str) -> bool:
    return w not in RUDE and not w.startswith(RUDE_ROOTS)


def _i(w: str) -> str:
    return "I" + w[1:] if w == "i" or w.startswith("i'") else w


# -- the cache -------------------------------------------------------------


def _keys(words: list[str]) -> np.ndarray:
    """(LONGEST + 1, words): the key of each letter. By letter first, as they are read."""
    keys = np.full((len(words), LONGEST + 1), NOBODY, np.uint8)
    for row, w in zip(keys, words, strict=True):
        letters = [LETTERS[c] for c in bare(w)]
        row[: len(letters)] = letters
    return np.ascontiguousarray(keys.T)


def _load(cfg: ScribeCfg, cache_dir: Path | None):
    if cache_dir is None:
        return _make(cfg)
    inputs = [CODE_VERSION, version("wordfreq"), cfg.vocabulary, cfg.my_words, KEYS, OWN_WORD_ZIPF]
    key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"speller-{key}.npz"
    try:
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            words, zipf, keys = z["words"].tolist(), z["zipf"], z["keys"]
            rare, rare_zipf = z["rare"], z["rare_zipf"]
        if (
            keys.shape == (LONGEST + 1, len(words))
            and zipf.shape == (len(words),)
            and rare.shape == rare_zipf.shape
        ):
            return words, zipf, keys, rare, rare_zipf
        log.warning("speller cache has the wrong shape, rebuilding")
    except FileNotFoundError:
        pass
    except Exception as e:  # zipfile, zlib and numpy each fail in their own way
        log.warning("speller cache is unreadable, rebuilding: %s", type(e).__name__)
    made = _make(cfg)
    arrays = dict(zip(("words", "zipf", "keys", "rare", "rare_zipf"), made, strict=True))
    try:
        write_whole(path, lambda f: np.savez(f, **arrays))
        for old in path.parent.glob("speller-*.npz"):
            if old != path:
                old.unlink(missing_ok=True)
    except OSError as e:
        log.warning("speller cache not written: %s", type(e).__name__)
    return made


def _make(cfg: ScribeCfg):
    from wordfreq import top_n_list, zipf_frequency  # slow to import, needless with a cache

    pairs = [(w, z) for w, z in vocabulary(cfg) if len(bare(w)) <= LONGEST]
    words = [w for w, _ in pairs]
    # Far more words than are worth offering, to know a rare word from a slip.
    rare = sorted(
        (w.encode(), zipf_frequency(w, "en"))
        for w in top_n_list("en", 1_000_000)
        if re.fullmatch(f"[a-z]{{2,{LONGEST}}}", w)
    )
    return (
        words,
        np.array([z for _, z in pairs]),
        _keys(words),
        np.array([w for w, _ in rare]),
        np.array([z for _, z in rare], np.float32),
    )
