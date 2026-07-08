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

import numpy as np
import Quartz
import sounddevice as sd
from AppKit import NSSound

from . import asr, cleanup, config, injector

FN_KEYCODE = 63
MIN_AUDIO_SECONDS = 0.3  # ignore accidental Fn taps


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
            self._stream.stop()
            self._stream.close()
            self._stream = None
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._chunks)[:, 0]

    @property
    def active(self) -> bool:
        return self._stream is not None


class Daemon:
    def __init__(self, model, llm=None, dictionary=None, sounds: bool = True):
        self.model = model
        self.llm = llm
        self.dictionary = dictionary or []
        self.recorder = Recorder()
        self.sounds = sounds
        self.jobs: queue.Queue[str] = queue.Queue()
        self.audio_jobs: queue.Queue[np.ndarray] = queue.Queue()
        self.fn_is_down = False
        threading.Thread(target=self._control_worker, daemon=True).start()
        threading.Thread(target=self._process_worker, daemon=True).start()
        threading.Thread(target=self._watchdog, daemon=True).start()

    def _play(self, name: str) -> None:
        if self.sounds:
            sound = NSSound.soundNamed_(name)
            if sound:
                sound.play()

    def _control_worker(self) -> None:
        """Opens/closes the mic. Kept separate from transcription so the mic
        always stops instantly, even mid-transcription of a previous take."""
        while True:
            job = self.jobs.get()
            if job == "start":
                self.recorder.start()
                self._play("Pop")
                print("● recording...", file=sys.stderr)
            elif job == "stop":
                if not self.recorder.active:
                    continue
                audio = self.recorder.stop()
                self._play("Bottle")
                duration = len(audio) / asr.SAMPLE_RATE
                if duration < MIN_AUDIO_SECONDS:
                    print("○ too short, ignored", file=sys.stderr)
                    continue
                self.audio_jobs.put(audio)

    def _process_worker(self) -> None:
        while True:
            audio = self.audio_jobs.get()
            text = asr.transcribe_array(self.model, audio, verbose=True)
            if not text:
                print("○ heard nothing", file=sys.stderr)
                continue
            print(f"raw  → {text}", file=sys.stderr)
            if self.llm is not None:
                text = cleanup.clean(
                    self.llm, text, dictionary=self.dictionary, verbose=True
                )
                print(f"clean→ {text}", file=sys.stderr)
            injector.inject_text(text)

    def _watchdog(self) -> None:
        """Backstop for lost Fn-release events. Under heavy model load the
        event tap can be disabled by macOS just as Fn is released; the release
        is then never delivered and the mic would stay open. Poll the physical
        key state and force-stop if the key is actually up."""
        while True:
            time.sleep(0.3)
            if self.fn_is_down or self.recorder.active:
                flags = Quartz.CGEventSourceFlagsState(
                    Quartz.kCGEventSourceStateHIDSystemState
                )
                if not flags & Quartz.kCGEventFlagMaskSecondaryFn:
                    self.fn_is_down = False
                    print("⚠ missed Fn release; watchdog stopping mic", file=sys.stderr)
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
        keycode = Quartz.CGEventGetIntegerValueField(
            event, Quartz.kCGKeyboardEventKeycode
        )
        if keycode == FN_KEYCODE:
            flags = Quartz.CGEventGetFlags(event)
            down = bool(flags & Quartz.kCGEventFlagMaskSecondaryFn)
            if down and not self.fn_is_down:
                self.fn_is_down = True
                self.jobs.put("start")
            elif not down and self.fn_is_down:
                self.fn_is_down = False
                self.jobs.put("stop")
        return event

    def run(self) -> None:
        self._tap = Quartz.CGEventTapCreate(
            Quartz.kCGSessionEventTap,
            Quartz.kCGHeadInsertEventTap,
            Quartz.kCGEventTapOptionListenOnly,
            Quartz.CGEventMaskBit(Quartz.kCGEventFlagsChanged),
            self._on_event,
            None,
        )
        if self._tap is None:
            sys.exit(
                "Could not create the keyboard event tap.\n"
                "Grant your terminal Input Monitoring in System Settings > "
                "Privacy & Security, then run again."
            )
        source = Quartz.CFMachPortCreateRunLoopSource(None, self._tap, 0)
        Quartz.CFRunLoopAddSource(
            Quartz.CFRunLoopGetCurrent(), source, Quartz.kCFRunLoopCommonModes
        )
        Quartz.CGEventTapEnable(self._tap, True)
        print("Ready. Hold Fn to dictate, Ctrl+C to quit.", file=sys.stderr)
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
    args = parser.parse_args()

    if args.test_inject:
        test_inject()
        return

    cfg = config.load()

    print("Loading ASR model...", file=sys.stderr)
    model = asr.load_model(args.model or cfg.asr_model or asr.DEFAULT_MODEL)
    asr.warm_up(model)

    llm = None
    if cfg.cleanup and not args.raw:
        print("Loading cleanup model...", file=sys.stderr)
        llm = cleanup.load_llm(args.cleanup_model or cfg.cleanup_model or cleanup.DEFAULT_LLM)
        cleanup.warm_up(llm)

    sounds = cfg.sounds and not args.no_sound
    Daemon(model, llm=llm, dictionary=cfg.dictionary, sounds=sounds).run()


if __name__ == "__main__":
    main()
