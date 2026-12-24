import threading

import pytest

from keymouse.touch.finder import DOCUMENT, EDIT, Box, Finder, choose


def box(left, top, width=200, height=30, kind=EDIT, name=None):
    return Box((left, top, width, height), kind, name)


def test_the_nearest_box_wins():
    a, b = box(0, 0), box(0, 500)
    assert choose([a, b], (100, 450)) is b and choose([a, b], (100, 60)) is a
    assert choose([], (1, 1)) is None


def test_inside_a_page_the_field_wins_and_the_page_when_there_is_nothing_else():
    page = box(0, 0, 1600, 900, DOCUMENT)
    field = box(700, 400)
    assert choose([page, field], (750, 410)) is field
    assert choose([page], (750, 410)) is page
    assert choose([page, field], None) is field


def test_boxes_too_small_to_see_do_not_count():
    assert choose([box(0, 0, 1, 1)], (0, 0)) is None


class Probe:
    def __init__(self, windows, focuses=True, late=0):
        self.by_window, self.focuses, self.late = windows, focuses, late
        self.focused = []

    def windows(self, near):
        return list(self.by_window)

    def boxes(self, window):
        if self.late:
            self.late -= 1
            return []
        if isinstance(self.by_window[window], Exception):
            raise self.by_window[window]
        return self.by_window[window]

    def focus(self, found):
        self.focused.append(found.element)
        return self.focuses


def look(probe, meanwhile=lambda finder: None):
    said, done = [], threading.Event()

    def say(what):
        said.append(what)
        if what[0] != "click":
            done.set()

    finder = Finder(
        lambda rect: say(("found", rect)),
        lambda: say(("nothing",)),
        lambda x, y: say(("click", x, y)),
        probe=lambda: probe,
        pause_s=0.02,
    )
    finder.find((10, 10))
    meanwhile(finder)
    done.wait(0.6)
    finder.close()
    return said


def test_it_focuses_the_box_and_reports_it():
    probe = Probe({1: [box(0, 0, name="a"), box(0, 300, name="b")]})
    assert look(probe) == [("found", (0, 0, 200, 30))] and probe.focused == ["a"]


def test_a_box_that_refuses_the_focus_gets_a_click():
    assert look(Probe({1: [box(0, 0)]}, focuses=False)) == [
        ("click", 100, 15),
        ("found", (0, 0, 200, 30)),
    ]


def test_a_window_behind_gets_a_click_to_come_forward():
    probe = Probe({1: [], 2: [box(0, 0)]})
    assert look(probe)[0][0] == "click" and probe.focused == []


def test_it_asks_again_when_a_browser_needs_a_moment():
    assert look(Probe({1: [box(0, 0)]}, late=2))[0][0] == "found"


@pytest.mark.parametrize("windows", [{}, {1: []}, {1: OSError("dead app")}])
def test_nothing_is_said_so(windows):
    assert look(Probe(windows)) == [("nothing",)]


def test_after_sleep_or_kill_nothing_gets_focus_or_clicks():
    probe = Probe({1: [box(0, 0)]}, late=1)
    assert look(probe, meanwhile=lambda f: f.cancel()) == [] and probe.focused == []
