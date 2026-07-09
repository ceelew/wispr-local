"""Shared ASR wrapper: load Parakeet once, transcribe in-memory audio arrays."""

import sys
import time

import numpy as np

DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
SAMPLE_RATE = 16_000  # Parakeet's expected input rate

# Attention cost grows quadratically with audio length; a minutes-long
# dictation processed in one shot can exhaust memory on a 16 GB machine.
# Long recordings are split at the quietest point near each chunk boundary.
MAX_CHUNK_SECONDS = 60
SPLIT_SEARCH_SECONDS = 5  # how far around a boundary to look for a pause


def load_model(model_id: str = DEFAULT_MODEL):
    """Load from the local HF cache first (no network, no auth warning);
    fall back to downloading if not cached yet."""
    import huggingface_hub.constants as hf_constants
    from parakeet_mlx import from_pretrained

    hf_constants.HF_HUB_OFFLINE = True
    try:
        return from_pretrained(model_id)
    except Exception:
        hf_constants.HF_HUB_OFFLINE = False
        print(f"Model not cached, downloading {model_id}...", file=sys.stderr)
        return from_pretrained(model_id)


def warm_up(model) -> None:
    """Run a dummy inference so Metal kernels are compiled before first use."""
    transcribe_array(model, np.zeros(SAMPLE_RATE // 2, dtype=np.float32))


def _quietest_split(audio: np.ndarray, target: int) -> int:
    """Index of the quietest 0.3s window near `target`, so chunks break at a
    natural pause instead of mid-word."""
    window = SPLIT_SEARCH_SECONDS * SAMPLE_RATE
    lo = max(0, target - window)
    hi = min(len(audio), target + window)
    frame = int(0.3 * SAMPLE_RATE)
    hop = int(0.05 * SAMPLE_RATE)
    if hi - lo <= frame:
        return target
    energy = np.cumsum(audio[lo:hi] ** 2)
    starts = np.arange(0, hi - lo - frame, hop)
    frame_energy = energy[starts + frame] - energy[starts]
    return lo + int(starts[np.argmin(frame_energy)]) + frame // 2


def _chunks(audio: np.ndarray) -> list[np.ndarray]:
    max_samples = MAX_CHUNK_SECONDS * SAMPLE_RATE
    pieces = []
    start = 0
    while len(audio) - start > max_samples:
        split = _quietest_split(audio, start + max_samples)
        pieces.append(audio[start:split])
        start = split
    pieces.append(audio[start:])
    return pieces


def transcribe_array(model, audio: np.ndarray, verbose: bool = False) -> str:
    """Transcribe float32 mono audio at SAMPLE_RATE. No temp files, no ffmpeg.
    Recordings longer than MAX_CHUNK_SECONDS are transcribed in pause-aligned
    chunks and joined."""
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    t0 = time.perf_counter()
    texts = []
    pieces = _chunks(audio)
    for piece in pieces:
        mel = get_logmel(mx.array(piece), model.preprocessor_config)
        texts.append(model.generate(mel)[0].text.strip())
    if verbose:
        dur = len(audio) / SAMPLE_RATE
        elapsed = time.perf_counter() - t0
        note = f" in {len(pieces)} chunks" if len(pieces) > 1 else ""
        print(
            f"[transcribed {dur:.1f}s audio in {elapsed:.2f}s{note}]",
            file=sys.stderr,
        )
    return " ".join(t for t in texts if t).strip()
