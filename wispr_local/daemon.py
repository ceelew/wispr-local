#!/usr/bin/env python
"""Push-to-talk dictation daemon.

Hold the Fn key anywhere, speak, release — the transcript is cleaned up and
pasted at your cursor in whatever app is frontmost.

Setup (one-time):
  1. System Settings > Keyboard > "Press globe key to" -> "Do Nothing"
     (stops macOS opening the emoji picker / built-in dictation on Fn)
  2. Grant your terminal app:
     - Privacy & Security > Input Monitoring  (to see the Fn key)
     - Privacy & Security > Accessibility     (to post the paste keystroke)
     - Privacy & Security > Microphone        (prompted automatically)

Usage:
  wispr-local                # run the daemon
  wispr-local --raw          # skip the LLM cleanup pass
  wispr-local --no-sound     # without audio cues
  wispr-local --test-inject  # 3s countdown, then paste sample text
                             # (focus a text field to verify injection)

Configuration (personal dictionary, model choices):
  ~/.config/wispr-local/config.toml
"""

import argparse
import queue
import sys
import threading
import time
import traceback

import numpy as np
import Quartz
import sounddevice as sd
from AppKit import NSSound, NSWorkspace

from . import asr, cleanup, config, injector

MIN_AUDIO_SECONDS = 0.3  # ignore accidental hotkey taps

# Push-to-talk key options. Modifier keys ("flags") arrive as flagsChanged
# events; regular keys arrive as keyDown/keyUp. Note: on most third-party
# external keyboards the Fn key is handled inside the keyboard firmware and
# never reaches macOS — use right_cmd or an F-key there instead.
KEYMAP = {
    "fn": (63, "flags", Quartz.kCGEventFlagMaskSecondaryFn),
    "right_cmd": (54, "flags", Quartz.kCGEventFlagMaskCommand),
    "right_option": (61, "flags", Quartz.kCGEventFlagMaskAlternate),
    "right_shift": (60, "flags", Quartz.kCGEventFlagMaskShift),
    "right_ctrl": (62, "flags", Quartz.kCGEventFlagMaskControl),
    "f13": (105, "key", None),
    "f14": (107, "key", None),
    "f15": (113, "key", None),
    "f16": (106, "key", None),
    "f17": (64, "key", None),
    "f18": (79, "key", None),
    "f19": (80, "key", None),
}


class Recorder:
    """Opens the mic while Fn is held; returns the samples on release."""

    def __init__(self):
        self._stream = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._stream is not None:
                return
            self._chunks = []
            self._stream = sd.InputStream(
                samplerate=asr.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=self._on_audio,
            )
            self._stream.start()

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[audio warning] {status}", file=sys.stderr)
        self._chunks.append(indata.copy())

    def stop(self) -> np.ndarray:
        with self._lock:
            if self._stream is None:
                return np.zeros(0, dtype=np.float32)
            stream, self._stream = self._stream, None
            try:
                stream.stop()
            finally:
                # close() must run even if stop() throws — an open stream
                # is a stuck microphone.
                stream.close()
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._chunks)[:, 0]

    def abort(self) -> None:
        """Last-resort mic shutdown; never raises."""
        try:
            self.stop()
        except Exception:
            traceback.print_exc()

    @property
    def active(self) -> bool:
        return self._stream is not None


class Daemon:
    def __init__(self, model, cleaner=None, sounds: bool = True,
                 hotkeys: list[str] | None = None, app_context: bool = True,
                 on_state=None):
        self.model = model
        self.cleaner = cleaner
        self.recorder = Recorder()
        self.sounds = sounds
        self.app_context = app_context
        self.on_state = on_state  # callback(state) — may be called from any thread
        self.paused = False
        self.current_app: str | None = None
        self.jobs: queue.Queue[str] = queue.Queue()
        self.audio_jobs: queue.Queue[np.ndarray] = queue.Queue()
        # keycode -> (name, kind, flag mask) for each configured hotkey
        self.watch = {
            KEYMAP[name][0]: (name, KEYMAP[name][1], KEYMAP[name][2])
            for name in (hotkeys or ["fn"])
        }
        self.held_keycode: int | None = None
        threading.Thread(target=self._control_worker, daemon=True).start()
        threading.Thread(target=self._process_worker, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _play(self, name: str) -> None:
        if self.sounds:
            sound = NSSound.soundNamed_(name)
            if sound:
                sound.play()

    def _set_state(self, state: str) -> None:
        if self.on_state:
            self.on_state(state)

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        if self.paused:
            self.held_keycode = None
            self.jobs.put("stop")
            self._set_state("paused")
        else:
            self._set_state("idle")
        return self.paused

    def _control_worker(self) -> None:
        """Opens/closes the mic. Kept separate from transcription so the mic
        always stops instantly, even mid-transcription of a previous take.
        Survives exceptions — a dead control thread would strand the mic open."""
        while True:
            job = self.jobs.get()
            try:
                self._handle_control(job)
            except Exception:
                traceback.print_exc()
                self.recorder.abort()
                self._set_state("paused" if self.paused else "idle")

    def _handle_control(self, job: str) -> None:
        if job == "start":
            if self.app_context:
                front = NSWorkspace.sharedWorkspace().frontmostApplication()
                self.current_app = front.localizedName() if front else None
            self.recorder.start()
            self._play("Pop")
            self._set_state("recording")
            print("● recording...", file=sys.stderr)
        elif job == "stop":
            if not self.recorder.active:
                return
            audio = self.recorder.stop()
            self._play("Bottle")
            duration = len(audio) / asr.SAMPLE_RATE
            if duration < MIN_AUDIO_SECONDS:
                print("○ too short, ignored", file=sys.stderr)
                self._set_state("paused" if self.paused else "idle")
                return
            self._set_state("writing")
            self.audio_jobs.put(audio)

    def _process_worker(self) -> None:
        while True:
            audio = self.audio_jobs.get()
            try:
                text = asr.transcribe_array(self.model, audio, verbose=True)
                if not text:
                    print("○ heard nothing", file=sys.stderr)
                    continue
                print(f"raw  → {text}", file=sys.stderr)
                if self.cleaner is not None:
                    text = self.cleaner.clean(
                        text, app=self.current_app, verbose=True
                    )
                    print(f"clean→ {text}", file=sys.stderr)
                injector.inject_text(text)
            except Exception:
                # Keep the pipeline alive; one bad utterance must not kill it.
                traceback.print_exc()
            finally:
                if self.audio_jobs.empty() and not self.recorder.active:
                    self._set_state("paused" if self.paused else "idle")

    def _watchdog(self) -> None:
        """Backstop for lost key-release events. Under heavy model load the
        event tap can be disabled by macOS just as the hotkey is released; the
        release is then never delivered and the mic would stay open. Poll the
        physical key state and force-stop if the key is actually up."""
        orphan_ticks = 0
        while True:
            time.sleep(0.3)
            keycode = self.held_keycode
            if keycode is None:
                # No key held. If the mic is still open, the control thread
                # missed or failed a stop — give it two ticks, then close the
                # mic directly (bypassing the queue in case that thread died).
                if self.recorder.active:
                    orphan_ticks += 1
                    if orphan_ticks >= 2:
                        orphan_ticks = 0
                        print("⚠ mic open with no key held; force-closing",
                              file=sys.stderr)
                        audio = self.recorder.stop()
                        self._play("Bottle")
                        if len(audio) / asr.SAMPLE_RATE >= MIN_AUDIO_SECONDS:
                            self._set_state("writing")
                            self.audio_jobs.put(audio)
                        else:
                            self._set_state("paused" if self.paused else "idle")
                else:
                    orphan_ticks = 0
                continue
            orphan_ticks = 0
            name, kind, mask = self.watch[keycode]
            hid = Quartz.kCGEventSourceStateHIDSystemState
            if kind == "flags":
                released = not (Quartz.CGEventSourceFlagsState(hid) & mask)
            else:
                released = not Quartz.CGEventSourceKeyState(hid, keycode)
            if released:
                self.held_keycode = None
                print(f"⚠ missed {name} release; watchdog stopping mic", file=sys.stderr)
                self.jobs.put("stop")

    # -- event tap ------------------------------------------------------

    def _on_event(self, proxy, event_type, event, refcon):
        if event_type in (
            Quartz.kCGEventTapDisabledByTimeout,
            Quartz.kCGEventTapDisabledByUserInput,
        ):
            print("[tap] disabled by macOS (slow callback); re-enabling", file=sys.stderr)
            Quartz.CGEventTapEnable(self._tap, True)
            return event
        if self.paused:
            return event
        keycode = Quartz.CGEventGetIntegerValueField(
            event, Quartz.kCGKeyboardEventKeycode
        )
        entry = self.watch.get(keycode)
        if entry is None:
            return event
        name, kind, mask = entry
        if kind == "flags" and event_type == Quartz.kCGEventFlagsChanged:
            down = bool(Quartz.CGEventGetFlags(event) & mask)
        elif kind == "key" and event_type == Quartz.kCGEventKeyDown:
            if Quartz.CGEventGetIntegerValueField(
                event, Quartz.kCGKeyboardEventAutorepeat
            ):
                return event
            down = True
        elif kind == "key" and event_type == Quartz.kCGEventKeyUp:
            down = False
        else:
            return event
        if down and self.held_keycode is None:
            self.held_keycode = keycode
            self.jobs.put("start")
        elif not down and self.held_keycode == keycode:
            self.held_keycode = None
            self.jobs.put("stop")
        return event

    def install_tap(self) -> None:
        """Create the event tap on the current (main) thread's run loop."""
        mask = Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged)
        if any(kind == "key" for _, kind, _ in self.watch.values()):
            mask |= Quartz.CGEventMaskBit(Quartz.kCGEventKeyDown)
            mask |= Quartz.CGEventMaskBit(Quartz.kCGEventKeyUp)
        self._tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            mask,
            self._on_event,
            None,
        )
        if self._tap is None:
            sys.exit(
                "Could not create the keyboard event tap.\n"
                "Grant Input Monitoring to the process running wispr-local in "
                "System Settings > Privacy & Security, then run again."
            )
        source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        Quartz.CFRunLoopAddSource(
            Quartz.CFRunLoopGetCurrent(), source, Quartz.kCFRunLoopCommonModes
        )
        Quartz.CGEventTapEnable(self._tap, True)
        keys = " or ".join(name for name, _, _ in self.watch.values())
        print(f"Ready. Hold {keys} to dictate.", file=sys.stderr)

    def run_headless(self) -> None:
        self.install_tap()
        try:
            Quartz.CFRunLoopRun()
        except KeyboardInterrupt:
            print("\nbye", file=sys.stderr)


def test_inject() -> None:
    print("Focus a text field now — injecting in 3 seconds...", file=sys.stderr)
    time.sleep(3)
    ok = injector.inject_text("Hello from wispr-local! Clipboard should be preserved.")
    print(f"inject_text returned {ok}", file=sys.stderr)
    time.sleep(0.5)  # let the clipboard-restore thread finish


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sound", action="store_true", help="disable audio cues")
    parser.add_argument("--test-inject", action="store_true", help="test paste injection only")
    parser.add_argument("--raw", action="store_true", help="skip the LLM cleanup pass")
    parser.add_argument("--model", help="ASR model id (default from config)")
    parser.add_argument("--cleanup-model", help="cleanup LLM id (default from config)")
    parser.add_argument(
        "--hotkey",
        help=f"comma-separated push-to-talk key(s); options: {', '.join(KEYMAP)}",
    )
    parser.add_argument("--no-ui", action="store_true", help="run without the menu bar app")
    parser.add_argument("--install-login", action="store_true",
                        help="install a LaunchAgent so wispr-local starts at login")
    parser.add_argument("--uninstall-login", action="store_true",
                        help="remove the launch-at-login agent")
    args = parser.parse_args()

    if args.install_login or args.uninstall_login:
        from . import login

        login.uninstall() if args.uninstall_login else login.install()
        return

    if args.test_inject:
        test_inject()
        return

    cfg = config.load()

    hotkeys = args.hotkey.split(",") if args.hotkey else cfg.hotkey
    if isinstance(hotkeys, str):
        hotkeys = [hotkeys]
    hotkeys = [h.strip() for h in hotkeys]
    unknown = [h for h in hotkeys if h not in KEYMAP]
    if unknown:
        sys.exit(f"Unknown hotkey(s) {unknown}; options: {', '.join(KEYMAP)}")

    print("Loading ASR model...", file=sys.stderr)
    model = asr.load_model(args.model or cfg.asr_model or asr.DEFAULT_MODEL)
    asr.warm_up(model)

    cleaner = None
    if cfg.cleanup and not args.raw:
        print("Loading cleanup model...", file=sys.stderr)
        cleaner = cleanup.Cleaner(
            args.cleanup_model or cfg.cleanup_model or cleanup.DEFAULT_LLM,
            dictionary=cfg.dictionary,
        )
        cleaner.warm_up()

    sounds = cfg.sounds and not args.no_sound
    daemon = Daemon(
        model,
        cleaner=cleaner,
        sounds=sounds,
        hotkeys=hotkeys,
        app_context=cfg.app_context,
    )
    if args.no_ui:
        daemon.run_headless()
    else:
        from . import ui

        ui.run_app(daemon, indicator=cfg.indicator)


if __name__ == "__main__":
    main()
