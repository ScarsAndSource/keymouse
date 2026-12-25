"""From taps to words: what was meant, how sure that is, and what may come next.

A noisy channel. A word is as likely as it is common, times how well the taps fit it. A tap lands
around the key it meant, and now and then one is missed, one is too many, one bounces or two trade
places. Every such accident has its price, and what they cost together decides.

The words form a tree, letter by letter. Reading a tap moves every place in the tree that is still
in the running one letter on; the few hundred best survive. That is a fraction of a millisecond,
however many words there are.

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

from keymouse import layout
from keymouse.config import ScribeCfg
from keymouse.layout import KEYS
from keymouse.scribe.decoder import OWN_WORD_ZIPF, RUDE, vocabulary, write_whole

log = logging.getLogger(__name__)

CODE_VERSION = 2  # bump when the arrays below would come out differently: it voids the cache
LONGEST = 24  # letters; more is no word
HINGLISH = Path(__file__).with_name("hinglish.txt")
PAIRS = Path(__file__).with_name("pairs.txt")
ENDINGS = (  # of Hindi verbs: after a consonant, after a vowel
    " na ne ni ta te ti o a i e unga ungi enge ega egi oge ogi u un ke kar iye lo do",
    " na ne ni ta te ti o ya ye yi unga ungi yenge yega yegi oge ogi u un ke kar iye lo do",
)
VARIANT = 0.6  # zipf: how much rarer the other spellings of a word are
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

ANOTHER_WORD = 9 * LN10  # zipf counts in a thousand million words
ASTRAY = 0.2  # key widths off the centre of its key, towards another row: that one may be meant

HOPELESS = 12.0  # so far behind the best place in the tree, nothing can win any more
PLACES = 150
READERS = 6

MEMORY = 4  # words
SAME_LANGUAGE = 3.0  # what it is worth to be in the language of the last MEMORY words
PAIR = 2.0  # and to be one of the words that often follow the last one
STUBBORN = 3.5  # by how much more the other word must win when what was typed is a normal word
TOSS_UP = 0.6  # two words this close: do not choose between them
FAR_BEHIND = 5.0  # a word this much less likely than the first is not worth showing

# How common a word must be (zipf) to be left alone whatever the taps say. Lists made from the web
# hold slips as well ("recieve", "thr"), and among short ones those reach further up.
NORMAL, NORMAL_SHORT, SHORT = 3.1, 3.6, 3
# The same for a word on no list: a name, a word of another language. By how well its letters
# follow each other, log10, from UNLIKELY to UNKNOWN.
UNKNOWN, UNLIKELY = 2.5, -1.0
UNKNOWN_START, UNKNOWN_SLOPE = 5.8, 0.6
SINGLE = 5.0  # zipf of a letter that stands alone and is no word
NAME = 0.7  # zipf: shift costs a tap, so a capital letter was meant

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
    alot:a_lot infact:in_fact incase:in_case aswell:as_well atleast:at_least noone:no_one
    eachother:each_other iam:I_am inthe:in_the ofthe:of_the tothe:to_the onthe:on_the
    forthe:for_the andthe:and_the isthe:is_the
"""
MISSPELLED = dict(pair.replace("_", " ").split(":") for pair in _PAIRS.split())
# These are on the list of words, but in a chat they mean the other thing.
CONTRACTIONS = {"lets": "let's", "cant": "can't", "wont": "won't", "im": "I'm", "ive": "I've"}
# Never offered unless you typed it; decoder.RUDE knows whole words only.
RUDE_ROOTS = ("fuck", "shit", "bitch", "cunt", "whore", "nigg", "faggot")
CLEAR_CONTRACTION = 3.5  # zipf

WORD = re.compile("[A-Za-z]+")
# Digits among letters that are meant: 2nd, 5pm, 4k, i5, mp3.
MEANT = re.compile(
    r"\d+(st|nd|rd|th|am|pm|k|m|x|s|d|p|b|cr|kg|km|cm|mm|gb|mb|tb|hz|fps|hrs?|mins?|ml)"
    r"|b4|4u|l8r|gr8|m8|w8|h8|2day|2moro|(i|v|q|a|ps|mp|vs|gta|win|ch|no|sem|day|utf|py|web|rtx|gtx)\d+"
)
# Nearly every pair of letters is on some list, so these few are all that count as words.
_SHORT = """
    a i ad ah am an as at be by co do dr eh em ex go he hi id if in is it la ma me mr ms mt my no oh
    of on or os ow ox pa pi pm re so st tv uh uk um un up us vs we
"""
SHORT_WORDS = frozenset(_SHORT.split())
LETTERS = {c: i for i, c in enumerate(KEYS, 1)}  # 0 is past the end of a word
ABOVE_SPACE = "cvbnm"
SPACE_FROM = layout.KEYS["v"][1] + ASTRAY  # a tap on them below this may have meant the space
MOST_SPACES = 3
CONFIDENT = 6.0  # one word that wins by so much is not looked at as several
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
        self._zipf = dict(zip(words, zipf.tolist(), strict=True))
        self._own = {w.lower() for w in cfg.my_words}  # never corrected, whatever the taps say
        self._listed, self._hindi, _ = _hinglish()
        # Words with one right spelling, whatever the taps say.
        self._spelled = {"i": "I", **MISSPELLED}
        for w in sorted((w for w in words if "'" in w), key=self._zipf.get):
            # The vocabulary drops "dont" where it nearly always means "don't", and keeps "were".
            if self._zipf[w] >= CLEAR_CONTRACTION and bare(w) not in self._zipf:
                self._spelled[bare(w)] = _i(w)
        self._spelled |= CONTRACTIONS
        for w in cfg.my_words:
            self._spelled.pop(w.lower(), None)
            if w != w.lower():
                self._spelled[w.lower()] = w
        # The last few words before this one, lower case, for whoever writes to keep up to date.
        self.before: tuple[str, ...] = ()
        self._next = _pairs()
        self._scene: tuple = ((), (0.0, set()))
        self._plant()

    def _plant(self):
        self._tree = Tree(self._keys, self._logf)
        self._letters = _letter_model(self._keys)
        self._readers: dict[tuple, Reader] = {}  # by the tap that they begin with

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
        self._words, self._logf, self._keys = _sorted(
            self._words + new,
            np.append(self._logf, np.full(len(new), OWN_WORD_ZIPF * LN10, np.float32)),
            np.concatenate([self._keys, _keys(new)]),
        )
        self._plant()

    def known(self, word: str) -> bool:
        """A normal word, never to be corrected."""
        w = word.lower()
        if len(w) < 3 and w not in self._own and w not in self._listed:
            return w in SHORT_WORDS
        if w in self._own or w in self._listed or not _polite(w):
            return True
        enough = NORMAL_SHORT if len(w) <= SHORT else NORMAL
        return w not in self._spelled and self._zipf.get(w, 0.0) >= enough

    def guess(self, typed: str, at: Sequence[tuple[float, float]]) -> Guess:
        """typed: what stands in the text. at: where each character was tapped, key widths.

        A digit, a stop or a space among the letters may be a letter that was missed by a row. It
        is read as one if it was tapped on that side of its key, and nothing is said otherwise.
        """
        if not typed or len(typed) > LONGEST or len(at) != len(typed):
            return Guess()
        plain = WORD.fullmatch(typed) is not None
        if not plain and not _may_be_letters(typed, at):
            return Guess()
        w = typed.lower()
        dress = _dress(re.sub("[^A-Za-z]", "", typed))
        if dress is None:  # "iPhone": every shift was a tap of its own, so it was meant
            return Guess(known=True)
        whole, unfinished = self._ranked(at)
        known = plain and self.known(w)
        mine = self._as_typed(typed, at)
        whole = [(score, word) for score, word in whole if word != w]
        best, lead = None, -math.inf
        if w in self._spelled:
            best, lead = dress(self._spelled[w]), math.inf
        elif w not in self._own and _polite(w) and not re.search(r"(.)\1\1$", w):  # "sooo" is meant
            if not known and " " not in w and not (whole and whole[0][0] - mine > CONFIDENT):
                more = self._run_together(w, at)
                whole = sorted([*whole, *([more] if more else [])], reverse=True)
            if whole:
                best, lead = dress(whole[0][1]), whole[0][0] - mine
                if len(whole) > 1 and whole[0][0] - whole[1][0] < TOSS_UP:
                    lead = min(lead, 0.0)
                lead -= STUBBORN * known
        likely = sorted(whole + [x for x in unfinished if x[1] != w], reverse=True)
        shown = max([mine] + [score for score, _ in likely[:1]]) - FAR_BEHIND
        ranked = [dress(word) for score, word in likely if score > shown]
        # What you typed comes first when it is in doubt, then what it would become.
        doubt = ([] if known and lead <= 0 else [typed]) + ([best] if lead > 0 else [])
        options = tuple(dict.fromkeys(doubt + ranked))[:3]
        return Guess(options, best, float(lead), known)

    def follow(self) -> tuple[str, ...]:
        """What often comes after the last word, up to three."""
        after = [self._next.get(" ".join(self.before[-n:]), ()) for n in (2, 1)]
        return tuple(_i(w) for w in dict.fromkeys(after[0][:3] + after[1]))[:3]

    # -- how likely ----------------------------------------------------------

    def _as_typed(self, typed: str, at) -> float:
        """That every key was meant, whatever they spell."""
        w = typed.lower()
        if " " in w:  # that the space was meant, and the words may be slips by themselves
            i = w.index(" ")
            total = -ANOTHER_WORD - _miss(" ", at[i])
            for part, taps in ((typed[:i], at[:i]), (typed[i + 1 :], at[i + 1 :])):
                whole, _ = self._ranked(taps)
                total += max([self._as_typed(part, taps)] + [score for score, _ in whole[:1]])
            return total
        nowhere = -math.inf
        zipf = max(self._zipf.get(w) or self._rarity(w) or nowhere, self._listed.get(w, nowhere))
        if len(w) == 1 and w not in "ai":
            zipf = SINGLE
        zipf = max(zipf, self._sounds_like_a_word(w))
        zipf += NAME * (typed != w)
        missed = sum(_miss(char, p) for char, p in zip(w, at, strict=True))
        return zipf * LN10 + self._fits(w) - missed

    def _sounds_like_a_word(self, w: str) -> float:
        """zipf for a word on no list. "priya" may be a name, "kehboarf" is a slip."""
        likely = float(self._letters[_threes(w)].sum())
        return max(UNLIKELY, min(UNKNOWN, UNKNOWN_START + UNKNOWN_SLOPE * likely))

    def _language(self, word: str) -> int:
        """1: Hindi, -1: English, 0: both or neither."""
        w = word.lower()
        if w in self._hindi:
            return int(self._listed[w] >= self._zipf.get(w, 0.0))
        return -(w in self._zipf and w not in self._listed and w not in self._own)

    def _sets_the_scene(self) -> tuple[float, set[str]]:
        """Which language this is, from -1 to 1, and the words that often come next."""
        if self._scene[0] != self.before:
            language = sum(self._language(w) for w in self.before[-MEMORY:]) / MEMORY
            likely = {w for n in (1, 2) for w in self._next.get(" ".join(self.before[-n:]), ())}
            self._scene = self.before, (language, likely)
        return self._scene[1]

    def _fits(self, word: str) -> float:
        """How well it goes with the words before it."""
        language, likely = self._sets_the_scene()
        return SAME_LANGUAGE * language * self._language(word) + PAIR * (word.lower() in likely)

    def _rarity(self, w: str) -> float:
        i = int(np.searchsorted(self._rare, w.encode()))
        return float(self._rare_zipf[i]) if self._rare[i : i + 1] == w.encode() else 0.0

    def _run_together(self, w: str, at) -> tuple[float, str] | None:
        """More words than one: a space was missed, or taken for one of the keys above it."""
        found = []
        for i in range(1, len(w)):
            a, b = w[:i], w[i:]
            if self._stands_alone(a) and self._stands_alone(b):
                score = (self._zipf[a] + self._zipf[b]) * LN10 - ANOTHER_WORD - MISSED
                score += PAIR * (b in self._next.get(a, ()))
                score -= sum(_miss(char, p) for char, p in zip(w, at, strict=True))
                found.append((score, f"{a} {b}"))
        if parted := self._parted(w, at):
            found.append(parted)
        return max(found, default=None)

    def _parted(self, w: str, at) -> tuple[float, str] | None:
        """Spaces taken for the keys above them: the best way to part it there, or none."""
        spots = [i for i in range(1, len(w) - 1) if w[i] in ABOVE_SPACE and at[i][1] > SPACE_FROM]
        spots = sorted(sorted(spots, key=lambda i: -at[i][1])[:MOST_SPACES])
        if not spots:
            return None
        best: list = [(0.0, "")]  # up to each spot
        for end in [*spots, len(w)]:
            ways = []
            for start, (score, words) in zip([-1, *spots], best, strict=False):
                if end - start > 1 and (word := self._ranked(at[start + 1 : end])[0]):
                    fit, new = word[0]
                    fit += PAIR * (new in self._next.get(words.rpartition(" ")[2], ()))
                    ways.append((score + fit, f"{words} {new}".lstrip()))
            score, words = max(ways, default=(-math.inf, ""))
            if end < len(w):
                score -= ANOTHER_WORD + _miss(" ", at[end])
            best.append((score, words))
        score, words = best[-1]
        return (score, words) if " " in words and score > -math.inf else None

    def _stands_alone(self, w: str) -> bool:
        return self._zipf.get(w, 0.0) >= (NORMAL_SHORT + 1.4 if len(w) <= SHORT else NORMAL + 1)

    # -- reading -------------------------------------------------------------

    def _ranked(self, at):
        """(score, word), best first: the words that are finished, and where it may be going."""
        # A word grows by one tap at a time, so one of these has read most of it already.
        key = tuple(at[0])
        if key not in self._readers:
            if len(self._readers) >= READERS:
                del self._readers[next(iter(self._readers))]
            self._readers[key] = Reader(self._tree)
        nodes, cost, worst = self._readers[key].read(at)
        tree, out = self._tree, []
        for likely, words in ((tree.ends, tree.finished), (tree.best, tree.beyond)):
            scores = np.where(cost < worst, likely[nodes] - cost, -np.inf)
            found: dict[str, float] = {}
            for i in _top(scores, 8):
                if scores[i] > -math.inf:
                    for j in words(int(nodes[i])):
                        word = self._words[j]
                        score = float(self._logf[j] - cost[i]) + self._fits(word)
                        found[word] = max(score, found.get(word, -math.inf))
            out.append(sorted(((s, w) for w, s in found.items()), reverse=True)[:6])
        return out


class Tree:
    """All words, letter by letter. The children of a node are next to each other."""

    def __init__(self, keys: np.ndarray, logf: np.ndarray):
        """keys: (words, LONGEST), one row a word, sorted, 0 past its end."""
        n = np.arange(len(keys))
        size = (keys > 0).sum(axis=1)
        differs = keys[1:] != keys[:-1]
        # The first letter in which a word differs from the one before it.
        fork = np.where(differs.any(axis=1), differs.argmax(axis=1), LONGEST)
        fork = np.concatenate([[-1], fork])
        levels, before = [], None
        for depth in range(int(size.max()) + 1):
            alive = size >= depth
            lo = np.flatnonzero((fork < depth) & alive)
            hi = np.maximum.reduceat(np.where(alive, n, -1), lo) + 1
            best = np.maximum.reduceat(np.where(alive, logf, -np.inf), lo)
            ends = np.maximum.reduceat(np.where(size == depth, logf, -np.inf), lo)
            letter = keys[lo, depth - 1] if depth else np.zeros(1, np.uint8)
            if before is not None:
                parent = np.searchsorted(before, lo, side="right") - 1
                levels[-1].append(np.bincount(parent, minlength=len(before)))
            levels.append([lo, hi, best, ends, letter])
            before = lo
        levels[-1].append(np.zeros(len(before), int))
        parts = [np.concatenate(part) for part in zip(*levels, strict=True)]
        self.lo, self.hi, best, ends, letter, self.count = parts
        self.best, self.ends = best.astype(np.float32), ends.astype(np.float32)
        self.letter = letter.astype(np.intp)
        self.first = 1 + np.cumsum(self.count) - self.count
        self._size, self._logf = size, logf
        self._beyond: dict[int, list[int]] = {}

    def children(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every child, and which of `nodes` it belongs to."""
        count = self.count[nodes]
        shift = self.first[nodes] - np.cumsum(count) + count
        parent = np.repeat(np.arange(len(nodes)), count)
        return np.arange(len(parent)) + shift[parent], parent

    def finished(self, node: int) -> list[int]:
        """The words that end here: "were" and "we're" are tapped alike."""
        lo, hi = int(self.lo[node]), int(self.hi[node])
        end = lo
        while end < hi and self._size[end] == self._size[lo]:
            end += 1
        return list(range(lo, end)) if self.ends[node] > -math.inf else []

    def beyond(self, node: int) -> list[int]:
        """The commonest words that go on from here."""
        if (known := self._beyond.get(node)) is None:
            lo = int(self.lo[node]) + len(self.finished(node))
            hi = int(self.hi[node])
            known = [lo + i for i in _top(self._logf[lo:hi], 3)] if hi > lo else []
            self._beyond[node] = known
        return known


class Reader:
    """Where in the tree the taps so far may have led, and what each place costs."""

    def __init__(self, tree: Tree):
        self._tree = tree
        self._taps: list[tuple[float, float]] = []
        self._rows: list[np.ndarray] = []
        self._states = [self._skip(np.zeros(1, np.intp), np.zeros(1, np.float32))]

    def read(self, at) -> tuple[np.ndarray, np.ndarray, float]:
        """Nodes, their costs, and the cost from which on it is no word."""
        same = 0
        for tap, old in zip(at, self._taps, strict=False):
            if tuple(tap) != old:
                break
            same += 1
        if same < len(at):
            del self._taps[same:], self._rows[same:], self._states[same + 1 :]
            for tap in at[same:]:
                self._step(tuple(tap))
        return *self._states[len(at)], len(at) + 10.0  # a good tap costs 1 on average

    def _step(self, tap) -> None:
        tree, row = self._tree, _row(tap)
        nodes, cost = self._states[-1]
        kids, parent = tree.children(nodes)
        bounced = self._taps and math.dist(tap, self._taps[-1]) < BOUNCE
        found = [
            (kids, cost[parent] + row[tree.letter[kids]]),
            (nodes, cost + np.float32(DOUBLED if bounced else EXTRA)),
        ]
        if self._taps:  # this tap and the one before have traded places
            nodes, cost = self._states[-2]
            kids, parent = tree.children(nodes)
            cost = cost[parent] + row[tree.letter[kids]] + np.float32(SWAPPED)
            kids, cost = self._best(kids, cost)
            then, parent = tree.children(kids)
            found.append((then, cost[parent] + self._rows[-1][tree.letter[then]]))
        self._taps.append(tap)
        self._rows.append(row)
        nodes, cost = (np.concatenate(part) for part in zip(*found, strict=True))
        self._states.append(self._skip(*self._best(nodes, cost)))

    def _skip(self, nodes: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The next letter may have been missed. Then every place once, at its cheapest."""
        tree = self._tree
        kids, parent = tree.children(nodes)
        double = tree.letter[kids] == tree.letter[nodes][parent]
        skipped = cost[parent] + np.where(double, np.float32(MISSED_DOUBLE), np.float32(MISSED))
        nodes, cost = np.concatenate([nodes, kids]), np.concatenate([cost, skipped])
        order = np.lexsort((cost, nodes))
        nodes, cost = nodes[order], cost[order]
        first = np.ones(len(nodes), bool)
        first[1:] = nodes[1:] != nodes[:-1]
        return self._best(nodes[first], cost[first])

    def _best(self, nodes: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Those that can still win."""
        score = self._tree.best[nodes] - cost
        keep = np.flatnonzero(score > score.max() - HOPELESS)
        if len(keep) > PLACES:
            keep = keep[np.argpartition(-score[keep], PLACES)[:PLACES]]
        return nodes[keep], cost[keep]


def _row(tap) -> np.ndarray:
    """(1 + letters): what it costs to have meant that letter with this tap."""
    d2 = (CENTRES[:, 0] - tap[0]) ** 2 + (CENTRES[:, 1] - tap[1]) ** 2
    row = np.empty(len(KEYS) + 1, np.float32)
    row[0] = np.inf
    row[1:] = -np.logaddexp(d2 * (-0.5 / SIGMA**2), -SLIP)
    return row


def _miss(char: str, tap) -> float:
    """What it costs to have meant the very key that was hit."""
    x, y = layout.SPECIALS[layout.SPACE] if char == " " else layout.PAD[char]
    dx = max(0.0, abs(tap[0] - x) - layout.SPACE_HALF_WIDTH) if char == " " else tap[0] - x
    return min(SLIP, (dx * dx + (tap[1] - y) ** 2) * 0.5 / SIGMA**2)


def _may_be_letters(typed: str, at) -> bool:
    """Whether everything in here that is no letter may have been one."""
    odd = [(char, p) for char, p in zip(typed, at, strict=True) if not char.isalpha()]
    if 2 * len(odd) > len(typed) or MEANT.fullmatch(typed.lower()):
        return False
    if " " in typed and not re.fullmatch(r"\S+ \S+", typed):
        return False
    if len(odd) == 1 and re.fullmatch(r"[A-Za-z]+\d[A-Za-z]+", typed) and len(typed) > 4:
        return True  # nobody writes that, wherever the tap was
    return all(off_centre(char, p) for char, p in odd)


def off_centre(char: str, at) -> bool:
    """A key that is no letter, tapped so near the letters that one of them may be meant."""
    if char.isdigit():
        return at[1] > layout.DIGITS[char][1] + ASTRAY
    return char in ",. " and at[1] < layout.SPECIALS[layout.SPACE][1] - ASTRAY


def _letter_model(keys: np.ndarray) -> np.ndarray:
    """log10 of how likely a letter is after the two before it, in the words of the list."""
    ends = np.pad(keys.astype(np.intp), ((0, 0), (2, 1)))
    counted = ends[:, 1:-1] > 0  # up to and including the first 0 behind the word
    counted[:, 0] = True
    threes = (ends[:, :-2] * 27 + ends[:, 1:-1]) * 27 + ends[:, 2:]
    many = np.bincount(threes[counted], minlength=27**3).reshape(-1, 27) + 0.1
    return np.log10(many / many.sum(axis=1, keepdims=True)).ravel()


def _threes(w: str) -> list[int]:
    letters = [0, 0, *(LETTERS.get(char, 0) for char in w), 0]
    return [
        (a * 27 + b) * 27 + c for a, b, c in zip(letters, letters[1:], letters[2:], strict=False)
    ]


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
    return re.sub(r"\bi(?=$|[ '])", "I", w)


# -- the cache -------------------------------------------------------------


def _keys(words: list[str]) -> np.ndarray:
    """(words, LONGEST): the number of each letter, 0 past the end."""
    table = np.zeros(128, np.uint8)
    for letter, i in LETTERS.items():
        table[ord(letter)] = i
    text = np.array([bare(w) for w in words], f"S{LONGEST}")
    return table[text.view(np.uint8).reshape(len(words), LONGEST)]


def _sorted(words: list[str], logf: np.ndarray, keys: np.ndarray):
    order = np.argsort(np.ascontiguousarray(keys).view(f"S{LONGEST}").ravel(), kind="stable")
    return [words[i] for i in order], logf[order], keys[order]


def _hinglish() -> tuple[dict[str, float], set[str], set[str]]:
    """word: zipf. Hindi in Latin letters and chat slang, the list next to this file. Which of
    them are Hindi, and which may be offered: the others are only fine to type."""
    text = re.sub("#.*", "", HINGLISH.read_text("utf-8"))
    _, *parts = re.split(r"\[([\d.]+)(?: (\w+))?\]", text)
    found: dict[str, float] = {}
    hindi, offered = set(), set()
    for zipf, kind, words in zip(parts[::3], parts[1::3], parts[2::3], strict=True):
        for spellings in words.split(","):
            for i, stem in enumerate(spellings.split()):
                ends = ENDINGS[stem[-1] in "aeiou"].split(" ") if kind == "verbs" else [""]
                for w in [stem + end for end in ends]:
                    found[w] = max(found.get(w, 0.0), float(zipf) - VARIANT * (i > 0))
                    if not i:
                        offered.add(w)
                    if kind != "chat":
                        hindi.add(w)
    return found, hindi, offered


def _pairs() -> dict[str, tuple[str, ...]]:
    lines = [line.split(":") for line in PAIRS.read_text("utf-8").splitlines() if ":" in line]
    return {word: tuple(after.split()) for word, after in lines if not word.startswith("#")}


def _load(cfg: ScribeCfg, cache_dir: Path | None):
    if cache_dir is None:
        return _make(cfg)
    inputs = [CODE_VERSION, version("wordfreq"), cfg.vocabulary, cfg.my_words, KEYS, OWN_WORD_ZIPF]
    listed, _, offered = _hinglish()
    inputs += [sorted(listed.items()), sorted(offered)]
    key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"speller-{key}.npz"
    try:
        with path.open("rb") as f, np.load(f, allow_pickle=False) as z:
            words, zipf, keys = z["words"].tolist(), z["zipf"], z["keys"]
            rare, rare_zipf = z["rare"], z["rare_zipf"]
        if (
            keys.shape == (len(words), LONGEST)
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
    from wordfreq import get_frequency_list, zipf_frequency  # slow, and needless with a cache

    pairs = {**dict(vocabulary(cfg)), **{w: zipf_frequency(w, "en") for w in "ai"}}
    listed, _, usual = _hinglish()
    for w in sorted(usual):
        pairs[w] = max(listed[w], pairs.get(w, 0.0))
    offered = [w for w in pairs if len(bare(w)) <= LONGEST and _polite(w)]
    words, zipf, keys = _sorted(offered, np.array([pairs[w] for w in offered]), _keys(offered))
    # Far more words than are worth offering, to know a rare word from a slip.
    # The list comes in steps of a hundredth, the commonest words first.
    word = re.compile(f"[a-z]{{2,{LONGEST}}}")
    rare = sorted(
        (w.encode(), 9 - step / 100)
        for step, words_there in enumerate(get_frequency_list("en"))
        for w in words_there
        if word.fullmatch(w)
    )
    return (
        words,
        zipf,
        keys,
        np.array([w for w, _ in rare]),
        np.array([z for _, z in rare], np.float32),
    )
