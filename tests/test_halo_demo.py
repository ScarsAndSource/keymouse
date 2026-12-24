from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from keymouse import config
from keymouse.tools import demo


@pytest.fixture(scope="module")
def show():
    app = QApplication.instance() or QApplication([])
    cfg = config.load(config.DEFAULTS)
    cfg = replace(cfg, halo=replace(cfg.halo, sound=False))
    chats = []
    original = demo.Chat

    class Chat(original):
        def __init__(self):
            super().__init__()
            chats.append(self)

    demo.Chat = Chat
    try:
        frames = [(t, bytes(image.constBits())) for t, image in demo.frames(cfg, 200)]
    finally:
        demo.Chat = original
    yield frames, chats[0]
    del app


def test_the_show_types_and_sends_the_message(show):
    _, chat = show
    assert chat.sent == ["hello from thin air"]


def test_the_show_begins_and_ends_with_a_plain_desktop(show):
    frames, chat = show
    first, last = (np.frombuffer(frames[i][1], np.uint8) for i in (0, -1))
    lower = slice(len(first) // 2, None)  # below the chat window, where the keyboard was
    assert (first[lower] == last[lower]).all()
    assert 11_000 < frames[-1][0] < 17_000
