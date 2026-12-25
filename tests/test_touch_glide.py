import threading
import time

import pytest

from keymouse.touch.glide import Glide, Path


def test_it_moves_evenly_and_arrives_exactly():
    p = Path(32)
    p.aim((0, 0), 1000)
    p.aim((64, 32), 1032)
    assert p.at(1032) == (0, 0)
    assert p.at(1048) == pytest.approx((32, 16))
    assert p.at(1064) == (64, 32) == p.at(9999)


def test_a_new_point_midway_makes_no_jump():
    p = Path(32)
    p.aim((0, 0), 1000)
    p.aim((64, 0), 1032)
    p.aim((0, 100), 1048)
    assert p.at(1048) == pytest.approx((32, 0))
    assert p.at(1048 + 32) == (0, 100)


def test_the_first_point_ever_is_reached_at_once_and_a_first_move_starts_quickly():
    p = Path(64)
    p.aim((5, 5), 1000)
    assert p.at(1000) == (5, 5)
    p.aim((10, 5), 3000)
    assert p.at(3016) == (10, 5)


def test_a_slow_camera_never_adds_more_than_the_limit():
    p = Path(32)
    p.aim((0, 0), 1000)
    p.aim((10, 0), 1064)
    assert p.at(1064 + 32) == (10, 0)


def test_it_really_moves_and_ends_on_the_last_point():
    seen, done = [], threading.Event()

    def move(x, y):
        seen.append((x, y))
        if (x, y) == (300, 0):
            done.set()

    glide = Glide(move, 32)
    for x in (0, 100, 200, 300):
        glide.to(x, 0)
        time.sleep(0.03)
    assert done.wait(2)
    glide.close()
    xs = [x for x, _ in seen]
    assert xs == sorted(xs) and len(xs) > 4 and not glide._thread.is_alive()


def test_nothing_moves_after_stop():
    seen = []
    glide = Glide(lambda *p: seen.append(p), 1000)
    glide.to(0, 0)
    glide.to(500, 500)
    time.sleep(0.05)
    glide.stop()
    count = len(seen)
    time.sleep(0.05)
    assert len(seen) == count
    glide.to(7, 7)  # and it starts afresh, not from the old place
    time.sleep(0.05)
    glide.close()
    assert set(seen[count:]) == {(7, 7)}


def test_a_failing_move_does_not_end_gliding():
    calls, again = [], threading.Event()

    def move(x, y):
        calls.append(x)
        if x == 1:
            raise OSError("refused")
        again.set()

    glide = Glide(move, 32)
    glide.to(1, 0)
    time.sleep(0.03)
    glide.stop()
    glide.to(2, 0)
    assert again.wait(2)
    glide.close()
