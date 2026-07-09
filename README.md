# wispr-local

Local, private, push-to-talk dictation for macOS: **hold the Fn key, speak,
release** — cleaned-up text appears at your cursor in whatever app is focused.
Everything runs on-device (Apple Silicon / MLX): stutters, filler words, and
self-corrections ("Tuesday — no wait, Wednesday") are fixed by a local LLM
before the text is pasted. Nothing ever leaves your machine.

## Requirements

- Apple Silicon Mac (M1 or later; 16 GB RAM recommended — models use ~4 GB)
- macOS 14+
- Python 3.11+ (`brew install python@3.12` if needed)

## Install

```sh
git clone https://github.com/ceelew/wispr-local && cd wispr-local
python3.12 -m venv .venv
.venv/bin/pip install -e .
```

Or without cloning, using [uv](https://docs.astral.sh/uv/):

```sh
uv tool install git+https://github.com/ceelew/wispr-local
```

First run downloads the models (~3 GB total, cached in `~/.cache/huggingface`).

## One-time macOS setup

1. System Settings > Keyboard > "Press globe key to" → **Do Nothing**
   (stops macOS opening the emoji picker / built-in dictation on Fn)
2. System Settings > Privacy & Security — add your terminal app to:
   - **Input Monitoring** (to see the Fn key)
   - **Accessibility** (to post the paste keystroke)
   - **Microphone** (prompted automatically on first recording)

   Quit and reopen your terminal after granting these.

## Use

```sh
.venv/bin/wispr-local                  # menu bar app; hold your hotkey to dictate
.venv/bin/wispr-local --no-ui          # bare daemon, no menu bar
.venv/bin/wispr-local --raw            # skip the LLM cleanup pass
.venv/bin/wispr-local --test-inject    # verify paste injection alone
.venv/bin/wispr-local --install-login  # start automatically at login (launchd)
.venv/bin/wispr-local-transcribe       # mic -> transcript in the terminal (no injection)
```

The menu bar icon shows state (🎙 idle, 🔴 recording, ✏️ writing, ⏸ paused)
with pause/resume and config shortcuts; a floating pill appears at the bottom
of the screen while the mic is hot. `--install-login` prints the extra
one-time permission grants the launchd-run daemon needs (they attach to the
Python binary rather than your terminal).

Latency: fluent utterances skip the LLM entirely (the personal dictionary is
still applied literally), and the LLM's static prompt prefix is KV-cached at
startup, cutting the cleanup pass from ~1.8s to ~0.7s when it does run. The
cleanup model is also told which app you're dictating into, so tone follows
context (casual in Slack, conventional in email, no trailing period in
terminals) — set `app_context = false` to disable.

> **No menu bar icon?** On notched MacBooks, macOS silently hides menu bar
> icons that don't fit, and newly launched apps sit closest to the notch.
> Hold ⌘ and drag other icons leftward to make room — positions persist.
> Dictation works either way; the icon is only for pause/config/quit.

## Configure

`~/.config/wispr-local/config.toml` (created on first run):

- `dictionary` — names and jargon you use often; the cleanup model snaps
  near-miss transcriptions to these exact spellings
- `hotkey` — push-to-talk key(s): `fn`, `right_cmd`, `right_option`,
  `right_shift`, `right_ctrl`, or `f13`–`f19`. Accepts a list to enable
  several at once (e.g. `["fn", "right_cmd"]`). Note: most third-party
  external keyboards handle Fn in firmware and never send it to macOS —
  use `right_cmd` or an F-key for those
- `cleanup` / `sounds` — feature toggles
- `asr_model` / `cleanup_model` — Hugging Face model overrides

## How it works

| Stage | Implementation |
|---|---|
| Hotkey | Quartz event tap on `flagsChanged`, keycode 63 (Fn), listen-only |
| Audio | sounddevice (CoreAudio), 16 kHz mono, buffered while Fn is held |
| ASR | Parakeet TDT 0.6b v3 via parakeet-mlx, fed in-memory arrays (no ffmpeg) |
| Cleanup | Qwen3-4B-Instruct 4-bit via mlx-lm: fillers, stutters, self-corrections, punctuation; short utterances bypass it; suspicious output falls back to raw |
| Injection | Clipboard + synthetic Cmd+V, clipboard restored after; refuses secure input fields (passwords) |

## Roadmap

- [x] M1 — pipeline proof (record → Parakeet → text)
- [x] M2 — Fn-key daemon + paste injection into any app
- [x] M3 — LLM cleanup pass (disfluencies, self-corrections)
- [x] M4a — installable package, config file, personal dictionary
- [x] M4b — menu bar UI, recording indicator, launch at login, per-app tone,
      fluency fast-path, LLM prompt caching
- [ ] M5 — streaming ASR during key-hold; native Swift .app, signed & notarized

## Development notes

- MLX needs Metal GPU access — it will not run in headless/sandboxed sessions.
- `transformers` is pinned `>=5,<5.13`: mlx-lm 0.31.3 crashes on import with
  5.13 (AutoTokenizer.register incompatibility).
