"""Shared ASR wrapper: load Parakeet once, transcribe in-memory audio arrays."""

import sys
import time

import numpy as np

DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
SAMPLE_RATE = 16_000  # Parakeet's expected input rate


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


def transcribe_array(model, audio: np.ndarray, verbose: bool = False) -> str:
    """Transcribe float32 mono audio at SAMPLE_RATE. No temp files, no ffmpeg."""
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel

    t0 = time.perf_counter()
    mel = get_logmel(mx.array(audio), model.preprocessor_config)
    result = model.generate(mel)[0]
    if verbose:
        dur = len(audio) / SAMPLE_RATE
        elapsed = time.perf_counter() - t0
        print(
            f"[transcribed {dur:.1f}s audio in {elapsed:.2f}s]",
            file=sys.stderr,
        )
    return result.text.strip()
