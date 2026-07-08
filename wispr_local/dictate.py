#!/usr/bin/env python
"""CLI transcription test: record speech, transcribe locally with Parakeet.

Usage:
  wispr-local-transcribe                 # record from mic until you press Enter
  wispr-local-transcribe --file x.wav    # transcribe an audio file instead
  wispr-local-transcribe --seconds 5     # record a fixed duration

First run downloads the model (~600 MB) from Hugging Face.
"""

import argparse
import queue
import sys
import time

import numpy as np

from .asr import DEFAULT_MODEL, SAMPLE_RATE, load_model, transcribe_array


def record_from_mic(seconds: float | None) -> np.ndarray:
    import sounddevice as sd

    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"  [audio warning] {status}", file=sys.stderr)
        q.put(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback
    )
    with stream:
        if seconds is not None:
            print(f"Recording for {seconds:.0f}s... speak now.")
            time.sleep(seconds)
        else:
            print("Recording... press Enter to stop.")
            input()

    chunks = []
    while not q.empty():
        chunks.append(q.get())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks)[:, 0]


def load_file(path: str) -> np.ndarray:
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)  # downmix to mono
    if rate != SAMPLE_RATE:
        # simple linear resample; good enough for speech
        n_out = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, n_out),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="transcribe this audio file instead of the mic")
    parser.add_argument("--seconds", type=float, help="record a fixed duration")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    audio = load_file(args.file) if args.file else record_from_mic(args.seconds)
    if len(audio) < SAMPLE_RATE // 4:
        sys.exit("No audio captured (less than 0.25s).")

    t0 = time.perf_counter()
    model = load_model(args.model)
    print(f"\n[model load: {time.perf_counter() - t0:.1f}s]", file=sys.stderr)
    text = transcribe_array(model, audio, verbose=True)
    print(f"\n{text}")


if __name__ == "__main__":
    main()
