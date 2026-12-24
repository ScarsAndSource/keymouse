"""Keep the oracle's API keys in Windows Credential Manager.

python -m keymouse.tools.keys set groq|gemini
python -m keymouse.tools.keys status
python -m keymouse.tools.keys delete groq|gemini
"""

import getpass
import sys
import warnings

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

from keymouse.oracle.client import KEYRING_SERVICE

NAMES = ("groq", "gemini")


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(sys.argv[1:] if argv is None else argv)
    except KeyringError:
        print("Windows Credential Manager did not answer. Nothing was changed.")
        return 1


def _run(argv: list[str]) -> int:
    # Not argparse: its errors repeat what was typed, and that may be a key.
    match argv:
        case ["set", name] if name in NAMES:
            return _set(name)
        case ["status"]:
            return _status()
        case ["delete", name] if name in NAMES:
            return _delete(name)
    print(f"{__doc__.strip()}\n\nYou are asked for the key; it is never an argument.")
    return 2


def _set(name: str) -> int:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass(f"Paste your {name} key (it stays hidden): ").strip()
    except getpass.GetPassWarning:
        print("This terminal cannot hide what you type. Use PowerShell. Nothing was saved.")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nNothing was saved.")
        return 1
    if not (key.isascii() and key.isprintable() and key and " " not in key):
        print("That does not look like a key. Nothing was saved.")
        return 1
    keyring.set_password(KEYRING_SERVICE, name, key)
    print(f"{name} key saved. Restart KEYMOUSE to use it.")
    return 0


def _status() -> int:
    for name in NAMES:
        print(f"{name}: {'set' if keyring.get_password(KEYRING_SERVICE, name) else 'not set'}")
    return 0


def _delete(name: str) -> int:
    try:
        keyring.delete_password(KEYRING_SERVICE, name)
    except PasswordDeleteError:
        print(f"{name}: no key was set")
    else:
        print(f"{name} key deleted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
