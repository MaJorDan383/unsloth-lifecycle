"""Which catalogued models can actually serve chat, shared by both halves.

Studio's own inventory metadata is the natural signal and it is not trustworthy enough on its
own, so this is a deny-list of model families that never answer `/v1/chat/completions`.
Measured on this machine, every one of these reports `task: text-generation` or `task: null`:

    unsloth/embeddinggemma-2-GGUF         text-generation   (an embedding model)
    handy-computer/SenseVoiceSmall-gguf   text-generation   (STT)
    knoopx/LuxTTS-GGUF                    text-generation   (TTS)
    handy-computer/parakeet-...-gguf      null              (STT)
    handy-computer/lang-id-voxlingua...   null              (language ID)
    audio-cpp/audio.cpp-gguf/*            null              (music, TTS, voice)

Stdlib-only and importable by path, because the agent half (gateway process) and the
dashboard half (dashboard process) both need the SAME answer: the provider list Hermes offers
and the chip's Load menu must not disagree.
"""

from __future__ import annotations

from typing import Any

#: Studio `task` values that are never chat completions.
NON_CHAT_TASK_HINTS = (
    "embed", "feature-extraction", "rerank", "classification",
    "text-to-video", "image-to-video", "video",
    "text-to-speech", "text-to-audio", "text-to-music",
    "speech", "audio", "music", "voice",
)

#: Name markers for the models Studio mislabels or omits from `/api/models/local` entirely.
NON_CHAT_NAME_MARKERS = (
    "embed", "tts", "stt", "whisper", "sensevoice", "chatterbox", "ace-step",
    "audio.cpp", "audio-cpp", "omnivoice", "vocoder", "clip-", "vae", "musicgen",
    "diffusion", "rerank",
    "parakeet", "voxlingua", "lang-id", "ecapa", "silero", "diariz", "wav2vec",
    "hubert", "transcrib", "nanocodec", "-asr", "asr-", "speaker",
)


def is_chat_model(entry: Any = None, model_id: str = "") -> bool:
    """Can this catalogue entry serve chat completions?

    ``entry`` is an inventory record (``task``/``audio_type``/``partial``) when available and
    may be ``None``. An entry with neither signal counts as chat: hiding a usable model is
    worse than showing one that fails to load.
    """
    if isinstance(entry, dict):
        if entry.get("partial"):
            return False                      # half-downloaded; loading it fails
        if entry.get("audio_type"):
            return False
        task = str(entry.get("task") or "").strip().lower()
        if task and any(hint in task for hint in NON_CHAT_TASK_HINTS):
            return False
    low = (model_id or "").lower()
    return not any(marker in low for marker in NON_CHAT_NAME_MARKERS)


def chat_models(ids, metadata: dict | None = None) -> list:
    """Filter ``ids`` to chat-capable ones, preserving order."""
    metadata = metadata or {}
    return [m for m in (ids or ()) if is_chat_model(metadata.get(m), m)]
