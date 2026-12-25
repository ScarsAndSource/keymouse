"""Typed settings. A typo in a config file is an error, never a silent default."""

import dataclasses
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULTS = Path(__file__).with_name("config.toml")
HOME = Path.home() / ".keymouse"  # personal config, recordings, spells, counters


@dataclass(frozen=True, slots=True)
class Camera:
    index: int
    width: int
    height: int
    fps: int
    idle_stride: int
    steady_fps: bool


@dataclass(frozen=True, slots=True)
class Reach:
    x: tuple[float, float]
    y: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Pointer:
    min_cutoff: float
    beta: float
    steady_px: float
    rewind_ms: int
    glide_ms: int
    clutch_px: float


@dataclass(frozen=True, slots=True)
class TapCfg:
    press: float
    clicks: bool
    rebound: float
    max_ms: int
    gap_ms: int


@dataclass(frozen=True, slots=True)
class Typing:
    two_hands: bool
    all_fingers: bool
    draw: bool
    widen: float


@dataclass(frozen=True, slots=True)
class WordsCfg:
    suggest: bool
    correct: bool
    margin: float
    learn: bool


@dataclass(frozen=True, slots=True)
class Join:
    close: float
    release: float
    frames: int
    move: float
    click_ms: int


@dataclass(frozen=True, slots=True)
class ScrollCfg:
    style: str
    dead: float
    speed: float
    notches_per_palm: float
    natural: bool


@dataclass(frozen=True, slots=True)
class HoldMs:
    wake: int
    sleep: int
    keyboard: int
    find: int
    lost: int


@dataclass(frozen=True, slots=True)
class SwipeCfg:
    travel: float
    max_ms: int


@dataclass(frozen=True, slots=True)
class VoiceCfg:
    enabled: bool
    show: tuple[str, ...]
    hide: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScribeCfg:
    points: int
    sigma_loc: float
    sigma_shape: float
    sigma_ends: float
    freq_weight: float
    prune: float
    vocabulary: int
    tap: float
    my_words: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OracleCfg:
    enabled: bool
    model: str
    fallback_model: str
    margin: float
    timeout_s: float
    idle_ms: int
    daily_cap: int
    context_chars: int


@dataclass(frozen=True, slots=True)
class HaloCfg:
    fps: int
    keyboard_scale: float
    hand_px: float
    sound: bool
    volume: float


@dataclass(frozen=True, slots=True)
class SpellMatch:
    max_gap: float


@dataclass(frozen=True, slots=True)
class Safety:
    kill_switch: str
    password_poll_ms: int


@dataclass(frozen=True, slots=True)
class Config:
    camera: Camera
    reach: Reach
    pointer: Pointer
    tap: TapCfg
    typing: Typing
    words: WordsCfg
    join: Join
    scroll: ScrollCfg
    hold_ms: HoldMs
    swipe: SwipeCfg
    voice: VoiceCfg
    scribe: ScribeCfg
    oracle: OracleCfg
    halo: HaloCfg
    spells: dict[str, str]
    spell_match: SpellMatch
    safety: Safety


def _coerce(where: str, kind, value):
    if kind is float and type(value) in (int, float):
        return float(value)
    if kind in (int, bool, str) and type(value) is kind:
        return value
    if getattr(kind, "__origin__", None) is tuple and isinstance(value, list):
        args = kind.__args__
        if args[-1] is Ellipsis:
            return tuple(_coerce(where, args[0], v) for v in value)
        if len(args) == len(value):
            return tuple(_coerce(where, a, v) for a, v in zip(args, value, strict=True))
    raise ValueError(f"config: {where} = {value!r} should be {kind}")


def _merge(base: dict, extra: dict) -> dict:
    out = {k: dict(v) for k, v in base.items()}
    for section, values in extra.items():
        if section not in out:
            raise ValueError(f"config: unknown section [{section}]")
        if not isinstance(values, dict):
            raise ValueError(f"config: {section} must be a [section]")
        out[section].update(values)
    return out


def from_dict(raw: dict) -> Config:
    parts = {}
    for f in dataclasses.fields(Config):
        if f.name not in raw:
            raise ValueError(f"config: missing section [{f.name}]")
        values = raw[f.name]
        if f.name == "spells":
            parts[f.name] = {k: _coerce(f"spells.{k}", str, v) for k, v in values.items()}
            continue
        known = {g.name: g.type for g in dataclasses.fields(f.type)}
        if unknown := set(values) - set(known):
            raise ValueError(f"config: unknown key {f.name}.{sorted(unknown)[0]}")
        if missing := set(known) - set(values):
            raise ValueError(f"config: missing key {f.name}.{sorted(missing)[0]}")
        parts[f.name] = f.type(
            **{k: _coerce(f"{f.name}.{k}", known[k], v) for k, v in values.items()}
        )
    cfg = Config(**parts)
    if not 0 < cfg.join.close < cfg.join.release:
        raise ValueError("config: join.close must be below join.release")
    if not (cfg.tap.press > 0 and 0 < cfg.tap.rebound < 1):
        raise ValueError("config: tap.press must be positive and tap.rebound between 0 and 1")
    if cfg.scroll.style not in ("push", "drag"):
        raise ValueError('config: scroll.style must be "push" or "drag"')
    if not (cfg.scroll.dead > 0 and cfg.scroll.speed > 0):
        raise ValueError("config: scroll.dead and scroll.speed must be positive")
    if not 1 <= cfg.typing.widen <= 3:
        raise ValueError("config: typing.widen must be between 1 and 3")
    for axis in (cfg.reach.x, cfg.reach.y):
        if not 0 <= axis[0] < axis[1] <= 1:
            raise ValueError("config: reach must be two rising numbers between 0 and 1")
    return cfg


def load(user_file: Path | None = None) -> Config:
    """Shipped defaults, overlaid with ~/.keymouse/config.toml when it exists."""
    user_file = HOME / "config.toml" if user_file is None else user_file
    raw = tomllib.loads(DEFAULTS.read_text("utf-8"))
    if user_file.exists():
        raw = _merge(raw, tomllib.loads(user_file.read_text("utf-8")))
    return from_dict(raw)
