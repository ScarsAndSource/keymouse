import dataclasses
import json

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from keymouse import config
from keymouse.contracts import Mode, Pose, StrokeDone
from keymouse.eyes.landmarker import Look
from keymouse.layout import KEYS, SPECIALS, STAR
from keymouse.scribe.decoder import Scribe, letters_of
from keymouse.scribe.spells import Spellbook
from keymouse.tools import puppet, record, score

CFG = config.load(config.Path("none"))


@pytest.fixture(scope="module")
def scribe():
    return Scribe(dataclasses.replace(CFG.scribe, vocabulary=5000))


def path(word):
    return np.array([KEYS[c] for c in letters_of(word)])


# -- score -----------------------------------------------------------------


def sweeps(words, source="mouse", miss=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return [score.Sweep(w, score.drawn(w, miss, rng), source) for w in words]


def test_perfect_sweeps_score_full_marks_and_unknown_words_none(scribe):
    good = [score.Sweep(w, path(w), "mouse") for w in ("hello", "world", "there")]
    assert score.judge(scribe, good).top1 == 1.0
    bad = [score.Sweep("xylqq", path("hello"), "mouse"), score.Sweep("a", np.zeros((0, 2)), "air")]
    assert score.judge(scribe, bad).top5 == 0.0


def test_load_sorts_by_time_and_skips_damage(tmp_path, capsys):
    row = {"word": "hi", "points": [[1, 2], [3, 4]], "source": "air", "timestamp": 2.0}
    file = tmp_path / "a.jsonl"
    file.write_text(
        "\n".join([json.dumps(row), "{oops", "3", json.dumps(row | {"word": "yo", "timestamp": 1})])
    )
    loaded = score.load([file])
    assert [s.word for s in loaded] == ["yo", "hi"] and loaded[0].points.shape == (2, 2)
    assert capsys.readouterr().err.count("skipped") == 2


def test_the_split_never_judges_a_word_it_tuned_on():
    words = [f"w{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(200)]
    a = [score.Sweep(w, path("hi"), "mouse") for w in words]
    b = [score.Sweep(w, path("hi"), "air") for w in words[::-1]]
    first, rest = score.split({"mouse": a, "air": b})
    assert len(first) == 300 and set(rest) <= {"mouse", "air"}
    seen = {letters_of(s.word) for s in first}
    assert all(letters_of(s.word) not in seen for part in rest.values() for s in part)
    assert score.split({"mouse": a[:150]}) == ([], {})


def test_tuning_makes_the_right_words_likelier(scribe):
    words = record.prompts(scribe)[:40]
    spoiled = Scribe(dataclasses.replace(scribe.cfg, sigma_loc=1.5, freq_weight=3.0))
    train = sweeps(words)
    tuned = score.tune(spoiled, train)
    after = score.judge(Scribe(tuned), sweeps(words, seed=9))
    assert after.top1 > score.judge(spoiled, sweeps(words, seed=9)).top1


def test_a_sweep_through_the_reflex_still_reads(scribe):
    rng = np.random.default_rng(4)
    for word in ("hello", "there", "world", "people"):
        points = score.swept(CFG, word, 0.0, rng)
        assert scribe.decode(points)[0].word == word


def test_the_command_line_judges_the_gate_and_tunes(home, capsys):
    folder = home / "recordings"
    folder.mkdir(parents=True)

    def write(name, drawn_as, words):
        rows = (
            {"word": w, "points": path(d).tolist(), "source": "mouse", "timestamp": i}
            for i, (w, d) in enumerate(zip(words, drawn_as, strict=True))
        )
        (folder / name).write_text("\n".join(map(json.dumps, rows)))

    assert score.main([]) == 1  # nothing recorded yet
    words = record.prompts(Scribe(CFG.scribe))[:160]
    write("good.jsonl", words, words)
    assert score.main([]) == 0 and "PASS" in capsys.readouterr().out
    assert score.main(["--tune"]) == 0
    assert "Held-out words, tuned" in capsys.readouterr().out
    write("bad.jsonl", words[::-1], words)
    assert score.main([str(folder / "bad.jsonl")]) == 1 and "FAIL" in capsys.readouterr().out


# -- record ----------------------------------------------------------------


def test_prompts_are_fixed_mixed_and_winnable(scribe):
    words = record.prompts(scribe)
    assert words == record.prompts(scribe) and len(words) > 150
    assert len({letters_of(w) for w in words}) == len(words)
    lengths = {len(letters_of(w)) for w in words[:30]}
    assert min(lengths) <= 4 and max(lengths) >= 7


@pytest.fixture
def session(tmp_path, scribe):
    return record.Session(["hello", "world"], "mouse", scribe, tmp_path / "r" / "x.jsonl")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def drag(recorder, points):
    spots = [QPoint(*map(round, recorder.board.to_screen(p))) for p in points]
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(recorder, left, pos=spots[0])
    for spot in spots:
        QTest.mouseMove(recorder, spot)
    QTest.mouseRelease(recorder, left, pos=spots[-1])


def test_mouse_sweeps_are_saved_as_score_reads_them(app, session):
    recorder = record.Recorder(session, None, air=False)
    drag(recorder, path("hello")[:1])  # a click is no sweep
    assert session.prompt == "hello" and "too short" in recorder.note
    drag(recorder, path("hello"))
    assert "hello" in recorder.note and session.prompt == "world"
    drag(recorder, path("quiz"))
    QTest.keyClick(recorder, Qt.Key.Key_Backspace)
    assert session.prompt == "world"
    drag(recorder, path("world"))
    drag(recorder, path("world"))  # nothing left to record
    assert session.done and not recorder.grab().isNull()
    loaded = score.load([session.path])
    assert [(s.word, s.source) for s in loaded] == [("hello", "mouse"), ("world", "mouse")]
    assert score.judge(session.scribe, loaded).top1 == 1.0
    assert record.recorded(session.path.parent) == 2


def test_a_spell_must_begin_on_the_star(app, tmp_path):
    book = Spellbook(CFG, tmp_path / "spells.json")
    recorder = record.Recorder(None, (book, "z"), air=False)
    shape = np.array([(0, 0), (2, -2), (0, -2), (2, 0)], float)
    drag(recorder, shape + KEYS["f"])
    assert "star" in recorder.note and not (tmp_path / "spells.json").exists()
    drag(recorder, shape + SPECIALS[STAR])
    assert "learned" in recorder.note and book.match(shape + SPECIALS[STAR]) == "z"
    assert not recorder.grab().isNull()


def test_the_air_recorder_never_leaves_the_keyboard():
    def looks():
        t = 0
        steps = [(Pose.FIST, 0.0)] * 40 + [(Pose.POINT, 0.0)] * 6
        steps += [(Pose.POINT, 1.0)] * 6 + [(Pose.POINT, 0.0)] * 6
        for pose, pinch in steps:
            t += 33
            yield Look(t, puppet.hand(pose=pose, pinch=pinch, t_ms=t), 10.0)

    seen = list(record.air_frames(looks(), CFG, (1600, 900)))
    assert seen[-1][1].mode is Mode.TYPE
    assert sum(isinstance(e, StrokeDone) for events, _ in seen for e in events) == 1
