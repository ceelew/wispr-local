"""User configuration: ~/.config/wispr-local/config.toml.

Created with commented defaults on first run. The personal dictionary is the
important part — names and jargon listed there are fed to the cleanup model so
near-miss transcriptions get snapped to the right spelling.
"""

import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "wispr-local"
CONFIG_PATH = CONFIG_DIR / "config.toml"

DEFAULT_CONFIG = """\
# wispr-local configuration

# Names and jargon you use often. The cleanup model prefers these exact
# spellings when the transcript contains something close.
dictionary = [
    "Redis",
]

# Push-to-talk key(s). Options: fn, right_cmd, right_option, right_shift,
# right_ctrl, f13, f14, f15, f16, f17, f18, f19.
# Most third-party EXTERNAL keyboards handle Fn internally and never send it
# to macOS — add a second key that yours does send, e.g.:
#   hotkey = ["fn", "right_cmd"]
hotkey = "fn"

# Set false to inject raw ASR output without the LLM cleanup pass.
cleanup = true

# Audio cues on recording start/stop.
sounds = true

# Floating "Recording" pill at the bottom of the screen while the mic is hot.
indicator = true

# Tell the cleanup model which app you're dictating into so tone matches
# (casual in Slack, conventional in email, no trailing period in terminals).
app_context = true

# Model overrides (Hugging Face ids). Leave commented for the defaults.
# asr_model = "mlx-community/parakeet-tdt-0.6b-v3"
# cleanup_model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
"""


@dataclass
class Config:
    dictionary: list[str] = field(default_factory=list)
    hotkey: str | list[str] = "fn"
    cleanup: bool = True
    sounds: bool = True
    indicator: bool = True
    app_context: bool = True
    asr_model: str | None = None
    cleanup_model: str | None = None


def load() -> Config:
    if not CONFIG_PATH.exists():
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(DEFAULT_CONFIG)
        print(f"Created default config at {CONFIG_PATH}", file=sys.stderr)

    try:
        data = tomllib.loads(CONFIG_PATH.read_text())
    except tomllib.TOMLDecodeError as exc:
        print(f"[config] {CONFIG_PATH} is invalid ({exc}); using defaults", file=sys.stderr)
        return Config()

    known = {f for f in Config.__dataclass_fields__}
    for key in data.keys() - known:
        print(f"[config] ignoring unknown key {key!r}", file=sys.stderr)
    return Config(**{k: v for k, v in data.items() if k in known})
