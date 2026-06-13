"""Stable audio preprocessing for Praat-style analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass
class PreprocessedAudio:
    """Container for original and analysis-ready audio."""

    path: Path
    y_original: np.ndarray
    y: np.ndarray
    sr: int
    original_duration: float
    active_duration: float
    trim_start_sec: float
    trim_end_sec: float


def preprocess_audio(
    audio_path: str | Path,
    target_sr: int = 22050,
    trim_top_db: float = 35.0,
    normalize_peak: float = 0.95,
) -> PreprocessedAudio:
    """Load, mono-convert, resample, trim silence, and peak-normalize audio."""

    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"音声ファイルが見つかりません: {path}")

    y_original, sr = librosa.load(path, sr=target_sr, mono=True)
    if y_original.size == 0:
        raise ValueError(f"音声ファイルが空です: {path}")

    y_original = np.asarray(y_original, dtype=np.float32)
    original_duration = float(len(y_original) / sr)

    y_trimmed, index = librosa.effects.trim(y_original, top_db=trim_top_db)
    if y_trimmed.size == 0:
        y_trimmed = y_original
        index = np.array([0, len(y_original)])

    y_trimmed = y_trimmed - float(np.mean(y_trimmed))
    peak = float(np.max(np.abs(y_trimmed))) if y_trimmed.size else 0.0
    if peak > 1e-9:
        y_trimmed = y_trimmed / peak * normalize_peak

    return PreprocessedAudio(
        path=path,
        y_original=y_original,
        y=y_trimmed.astype(np.float32),
        sr=sr,
        original_duration=original_duration,
        active_duration=float(len(y_trimmed) / sr),
        trim_start_sec=float(index[0] / sr),
        trim_end_sec=float(index[1] / sr),
    )
