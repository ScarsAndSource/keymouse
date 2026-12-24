import getpass
import subprocess
import sys

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import KeyringLocked, PasswordDeleteError

from keymouse.tools import keys


class Vault(KeyringBackend):
    priority = 1

    def __init__(self):
        super().__init__()
        self.saved = {}

    def get_password(self, service, username):
        return self.saved.get((service, username))

    def set_password(self, service, username, password):
        self.saved[service, username] = password

    def delete_password(self, service, username):
        if (service, username) not in self.saved:
            raise PasswordDeleteError
        del self.saved[service, username]


@pytest.fixture
def vault(monkeypatch):
    vault = Vault()
    monkeypatch.setattr(keyring.core, "_keyring_backend", vault)
    return vault


@pytest.fixture
def paste(monkeypatch):
    def typed(answer):
        def ask(prompt):
            if isinstance(answer, BaseException):
                raise answer
            return answer

        monkeypatch.setattr(getpass, "getpass", ask)

    typed(AssertionError("asked for a key"))
    return typed


def test_set_status_delete(vault, paste, capsys):
    paste("  gsk_secret\n")
    assert keys.main(["set", "groq"]) == 0
    assert vault.saved == {("keymouse", "groq"): "gsk_secret"}
    assert keys.main(["status"]) == 0
    assert keys.main(["delete", "groq"]) == 0 and not vault.saved
    assert keys.main(["delete", "groq"]) == 0
    out = capsys.readouterr().out
    assert "groq: set\ngemini: not set" in out and "no key was set" in out
    assert "gsk_secret" not in out


@pytest.mark.parametrize(
    "answer", ["", "  ", "two words", "\x16", "naïve", EOFError(), getpass.GetPassWarning()]
)
def test_set_refuses_what_is_not_a_key(vault, paste, answer):
    paste(answer)
    assert keys.main(["set", "gemini"]) == 1 and not vault.saved


@pytest.mark.parametrize(
    "argv", [[], ["set"], ["set", "gsk_secret"], ["set", "groq", "gsk_secret"], ["gsk_secret"]]
)
def test_a_key_on_the_command_line_is_refused_and_not_repeated(vault, paste, capsys, argv):
    assert keys.main(argv) == 2 and not vault.saved
    said = capsys.readouterr()
    assert "gsk_secret" not in said.out + said.err


def test_locked_vault(vault, monkeypatch, capsys):
    def locked(*_):
        raise KeyringLocked

    monkeypatch.setattr(vault, "get_password", locked)
    assert keys.main(["status"]) == 1
    assert "Nothing was changed" in capsys.readouterr().out


def test_importing_the_oracle_does_not_load_the_sdks():
    code = (
        "import sys, keymouse.oracle.client\n"
        "sys.exit(any(m in sys.modules for m in ('groq', 'google.genai', 'httpx', 'keyring')))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
