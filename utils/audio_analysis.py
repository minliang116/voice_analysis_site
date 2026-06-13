"""Audio feature extraction and comparison utilities.

This module keeps the numerical analysis separate from Streamlit so that the
same functions can later be reused from notebooks or batch scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.spatial.distance import cdist


DEFAULT_SR = 22050
HOP_LENGTH = 256
FRAME_LENGTH = 1024


def load_audio(audio_path: str | Path, sr: int = DEFAULT_SR, trim_silence: bool = True) -> tuple[np.ndarray, int]:
    """Load an audio file as mono waveform.

    Streamlit microphone recordings often contain silence before and after the
    actual word.  Trimming that silence makes Duration comparison closer to the
    spoken word length instead of the full recording length.
    """

    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"音声ファイルが見つかりません: {path}")

    y, loaded_sr = librosa.load(path, sr=sr, mono=True)

    if y.size == 0:
        raise ValueError(f"音声ファイルが空です: {path}")

    if trim_silence:
        trimmed, _ = librosa.effects.trim(y, top_db=35)
        if trimmed.size > 0:
            y = trimmed

    return y.astype(np.float32), loaded_sr


def calculate_duration(y: np.ndarray, sr: int) -> float:
    """Return active audio duration in seconds."""

    return float(len(y) / sr)


def extract_pitch_f0(
    y: np.ndarray,
    sr: int,
    hop_length: int = HOP_LENGTH,
    fmin: float = 60.0,
    fmax: float = 500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Pitch/F0 values with librosa.pyin.

    Unvoiced frames are returned as NaN.  Graphs and distance calculations ignore
    those frames so that silence does not distort the pitch comparison.
    """

    try:
        f0, _, _ = librosa.pyin(
            y,
            sr=sr,
            fmin=fmin,
            fmax=fmax,
            frame_length=2048,
            hop_length=hop_length,
        )
    except Exception:
        f0 = None

    # pyin sometimes returns all-NaN for short learner recordings without
    # raising an exception.  In that case, fall back to yin so the learner still
    # gets a usable Pitch/F0 contour.
    if f0 is None or np.sum(np.isfinite(f0)) < 2:
        f0 = librosa.yin(
            y,
            sr=sr,
            fmin=fmin,
            fmax=fmax,
            frame_length=2048,
            hop_length=hop_length,
        )

    rms = librosa.feature.rms(y=y, frame_length=FRAME_LENGTH, hop_length=hop_length)[0]
    if len(rms) and len(f0):
        rms_threshold = np.nanmax(rms) * 0.08
        aligned_rms = _resize_1d(rms, len(f0))
        f0 = np.where(aligned_rms >= rms_threshold, f0, np.nan)

    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
    return times, f0.astype(np.float32)


def extract_rmse(
    y: np.ndarray,
    sr: int,
    frame_length: int = FRAME_LENGTH,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frame-level RMSE/RMS energy."""

    rmse = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rmse)), sr=sr, hop_length=hop_length)
    return times, rmse.astype(np.float32)


def extract_mfcc(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 13,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Extract MFCC coefficients."""

    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length).astype(np.float32)


def extract_spectral_centroid(
    y: np.ndarray,
    sr: int,
    hop_length: int = HOP_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract spectral centroid.

    The centroid is useful for checking whether the learner's sound is brighter
    or duller than the native model.  It complements MFCC because it is easier to
    explain in a presentation.
    """

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(centroid)), sr=sr, hop_length=hop_length)
    return times, centroid.astype(np.float32)


def calculate_mfcc_distance(native_mfcc: np.ndarray, learner_mfcc: np.ndarray) -> float:
    """Compare average MFCC vectors with Euclidean distance."""

    # Coefficient 0 is strongly affected by power.  For pronunciation timbre,
    # coefficients 1-12 give a more stable comparison.
    native_mean = np.mean(native_mfcc[1:], axis=1)
    learner_mean = np.mean(learner_mfcc[1:], axis=1)
    return float(np.linalg.norm(native_mean - learner_mean))


def calculate_mfcc_dtw_distance(native_mfcc: np.ndarray, learner_mfcc: np.ndarray) -> float:
    """Compare MFCC time sequences with DTW.

    This is stricter than comparing only average MFCC values.  If the same sound
    is produced in a different order or with a different transition shape, the
    DTW cost increases.
    """

    native_feature = _cmvn(native_mfcc[1:])
    learner_feature = _cmvn(learner_mfcc[1:])
    return _dtw_average_cost(native_feature, learner_feature)


def calculate_pitch_difference(native_f0: np.ndarray, learner_f0: np.ndarray) -> float:
    """Return mean absolute F0 difference after resampling both curves."""

    native_curve = _resample_finite(native_f0, 100)
    learner_curve = _resample_finite(learner_f0, 100)
    valid = np.isfinite(native_curve) & np.isfinite(learner_curve)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(np.abs(native_curve[valid] - learner_curve[valid])))


def calculate_pitch_contour_difference(native_f0: np.ndarray, learner_f0: np.ndarray) -> float:
    """Return pitch contour difference in semitones.

    Absolute Hz can be affected by speaker sex and voice range.  This contour
    metric subtracts each speaker's median pitch and compares the shape of the
    rise and fall.
    """

    native_curve = _resample_finite(native_f0, 100)
    learner_curve = _resample_finite(learner_f0, 100)
    valid = np.isfinite(native_curve) & np.isfinite(learner_curve)
    if np.sum(valid) < 3:
        return float("nan")

    native_rel = _relative_semitone(native_curve[valid])
    learner_rel = _relative_semitone(learner_curve[valid])
    return float(np.mean(np.abs(native_rel - learner_rel)))


def calculate_pitch_correlation(native_f0: np.ndarray, learner_f0: np.ndarray) -> float:
    """Return correlation between relative pitch contours."""

    native_curve = _resample_finite(native_f0, 100)
    learner_curve = _resample_finite(learner_f0, 100)
    valid = np.isfinite(native_curve) & np.isfinite(learner_curve)
    if np.sum(valid) < 3:
        return float("nan")

    native_rel = _relative_semitone(native_curve[valid])
    learner_rel = _relative_semitone(learner_curve[valid])
    if np.std(native_rel) < 1e-9 or np.std(learner_rel) < 1e-9:
        return float("nan")
    return float(np.corrcoef(native_rel, learner_rel)[0, 1])


def calculate_duration_difference(native_duration: float, learner_duration: float) -> float:
    """Return absolute duration difference in seconds."""

    return float(abs(learner_duration - native_duration))


def calculate_envelope_distance(native_rmse: np.ndarray, learner_rmse: np.ndarray) -> float:
    """Compare normalized loudness envelopes."""

    native_curve = _normalize_curve(_resize_1d(np.asarray(native_rmse), 100))
    learner_curve = _normalize_curve(_resize_1d(np.asarray(learner_rmse), 100))
    return float(np.mean(np.abs(native_curve - learner_curve)))


def calculate_spectral_centroid_difference(native_centroid: np.ndarray, learner_centroid: np.ndarray) -> float:
    """Return mean absolute spectral-centroid difference in Hz."""

    native_curve = _resize_1d(np.asarray(native_centroid), 100)
    learner_curve = _resize_1d(np.asarray(learner_centroid), 100)
    return float(np.mean(np.abs(native_curve - learner_curve)))


def calculate_audio_similarity(native_y: np.ndarray, learner_y: np.ndarray) -> float:
    """Return a rough waveform similarity after length normalization.

    This is not used as the main pronunciation score because phase differences
    can be misleading, but it helps detect accidentally comparing the exact same
    file.
    """

    native_curve = _normalize_curve(_resize_1d(native_y, 400))
    learner_curve = _normalize_curve(_resize_1d(learner_y, 400))
    if np.std(native_curve) < 1e-9 or np.std(learner_curve) < 1e-9:
        return float("nan")
    return float(np.corrcoef(native_curve, learner_curve)[0, 1])


def analyze_audio_file(audio_path: str | Path, sr: int = DEFAULT_SR) -> dict[str, Any]:
    """Load one audio file and extract all features used by the app."""

    y, loaded_sr = load_audio(audio_path, sr=sr)
    pitch_time, f0 = extract_pitch_f0(y, loaded_sr)
    rmse_time, rmse = extract_rmse(y, loaded_sr)
    mfcc = extract_mfcc(y, loaded_sr)
    centroid_time, spectral_centroid = extract_spectral_centroid(y, loaded_sr)

    return {
        "path": str(audio_path),
        "y": y,
        "sr": loaded_sr,
        "duration": calculate_duration(y, loaded_sr),
        "pitch_time": pitch_time,
        "f0": f0,
        "rmse_time": rmse_time,
        "rmse": rmse,
        "mfcc": mfcc,
        "mfcc_mean": np.mean(mfcc, axis=1),
        "centroid_time": centroid_time,
        "spectral_centroid": spectral_centroid,
        "mean_spectral_centroid": _safe_nanmean(spectral_centroid),
        "mean_pitch": _safe_nanmean(f0),
        "pitch_std": _safe_nanstd(f0),
        "mean_rmse": _safe_nanmean(rmse),
        "initial_rmse": _initial_mean(rmse),
    }


def compare_audio_files(native_audio_path: str | Path, learner_audio_path: str | Path) -> dict[str, Any]:
    """Analyze and compare native and learner audio files."""

    native = analyze_audio_file(native_audio_path)
    learner = analyze_audio_file(learner_audio_path)

    mfcc_distance = calculate_mfcc_distance(native["mfcc"], learner["mfcc"])
    mfcc_dtw_distance = calculate_mfcc_dtw_distance(native["mfcc"], learner["mfcc"])
    pitch_diff = calculate_pitch_difference(native["f0"], learner["f0"])
    pitch_contour_diff = calculate_pitch_contour_difference(native["f0"], learner["f0"])
    pitch_correlation = calculate_pitch_correlation(native["f0"], learner["f0"])
    duration_signed_diff = float(learner["duration"] - native["duration"])
    duration_diff = calculate_duration_difference(native["duration"], learner["duration"])
    duration_ratio = _safe_ratio(learner["duration"], native["duration"])
    rmse_signed_diff = float(learner["mean_rmse"] - native["mean_rmse"])
    rmse_envelope_distance = calculate_envelope_distance(native["rmse"], learner["rmse"])
    spectral_centroid_diff = calculate_spectral_centroid_difference(
        native["spectral_centroid"],
        learner["spectral_centroid"],
    )
    waveform_similarity = calculate_audio_similarity(native["y"], learner["y"])

    pitch_variation_ratio = _safe_ratio(learner["pitch_std"], native["pitch_std"])
    initial_rmse_ratio = _safe_ratio(learner["initial_rmse"], native["initial_rmse"])

    metrics = {
        "native_duration": native["duration"],
        "learner_duration": learner["duration"],
        "duration_diff": duration_diff,
        "duration_signed_diff": duration_signed_diff,
        "duration_ratio": duration_ratio,
        "native_mean_pitch": native["mean_pitch"],
        "learner_mean_pitch": learner["mean_pitch"],
        "pitch_diff": pitch_diff,
        "pitch_contour_diff": pitch_contour_diff,
        "pitch_correlation": pitch_correlation,
        "pitch_variation_ratio": pitch_variation_ratio,
        "native_mean_rmse": native["mean_rmse"],
        "learner_mean_rmse": learner["mean_rmse"],
        "rmse_signed_diff": rmse_signed_diff,
        "rmse_envelope_distance": rmse_envelope_distance,
        "initial_rmse_ratio": initial_rmse_ratio,
        "mfcc_distance": mfcc_distance,
        "mfcc_dtw_distance": mfcc_dtw_distance,
        "native_mean_spectral_centroid": native["mean_spectral_centroid"],
        "learner_mean_spectral_centroid": learner["mean_spectral_centroid"],
        "spectral_centroid_diff": spectral_centroid_diff,
        "waveform_similarity": waveform_similarity,
    }
    scores = calculate_scores(metrics)

    return {
        "native": native,
        "learner": learner,
        "metrics": metrics,
        "scores": scores,
    }


def calculate_scores(metrics: dict[str, float]) -> dict[str, float]:
    """Convert acoustic differences into easy-to-read 0-100 scores.

    The scores are heuristic and intended for research presentation and learner
    feedback, not for clinical or commercial pronunciation grading.
    """

    mfcc_distance = _finite_or_default(metrics.get("mfcc_distance"), 60.0)
    mfcc_dtw_distance = _finite_or_default(metrics.get("mfcc_dtw_distance"), 16.0)
    pitch_diff = _finite_or_default(metrics.get("pitch_diff"), 60.0)
    pitch_contour_diff = _finite_or_default(metrics.get("pitch_contour_diff"), 5.0)
    rmse_envelope_distance = _finite_or_default(metrics.get("rmse_envelope_distance"), 0.5)
    duration_diff = _finite_or_default(metrics.get("duration_diff"), 0.8)
    duration_ratio = _finite_or_default(metrics.get("duration_ratio"), 2.0)
    spectral_centroid_diff = _finite_or_default(metrics.get("spectral_centroid_diff"), 1600.0)

    duration_ratio_diff = abs(np.log(max(duration_ratio, 1e-6)))

    mfcc_mean_score = 100.0 * np.exp(-mfcc_distance / 42.0)
    mfcc_dtw_score = 100.0 * np.exp(-mfcc_dtw_distance / 9.0)
    pitch_level_score = 100.0 * np.exp(-pitch_diff / 55.0)
    pitch_contour_score = 100.0 * np.exp(-pitch_contour_diff / 3.2)
    rmse_score = 100.0 * np.exp(-rmse_envelope_distance / 0.30)
    duration_score = 100.0 * np.exp(-(duration_diff / 0.75) - (duration_ratio_diff / 0.55))
    spectral_score = 100.0 * np.exp(-spectral_centroid_diff / 1200.0)

    # Overall pronunciation score is intentionally stricter than the original
    # version.  The temporal MFCC shape and pitch contour must both be close for
    # the final score to approach 100.
    overall_score = (
        mfcc_mean_score * 0.16
        + mfcc_dtw_score * 0.24
        + pitch_level_score * 0.12
        + pitch_contour_score * 0.18
        + rmse_score * 0.10
        + duration_score * 0.12
        + spectral_score * 0.08
    )

    return {
        "mfcc_score": _clip_score(mfcc_mean_score),
        "mfcc_dtw_score": _clip_score(mfcc_dtw_score),
        "pitch_score": _clip_score(pitch_level_score),
        "pitch_contour_score": _clip_score(pitch_contour_score),
        "rmse_score": _clip_score(rmse_score),
        "duration_score": _clip_score(duration_score),
        "spectral_score": _clip_score(spectral_score),
        "overall_score": _clip_score(overall_score),
    }


def _resize_1d(values: np.ndarray, target_len: int) -> np.ndarray:
    """Resize a 1D array to a target length with linear interpolation."""

    if len(values) == target_len:
        return values
    if len(values) == 0:
        return np.zeros(target_len, dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, len(values))
    new_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(new_x, old_x, values).astype(np.float32)


def _resample_finite(values: np.ndarray, target_len: int) -> np.ndarray:
    """Resample only finite values and keep all-NaN data as NaN."""

    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if np.sum(valid) < 2:
        return np.full(target_len, np.nan, dtype=float)

    x = np.linspace(0.0, 1.0, len(values))
    new_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(new_x, x[valid], values[valid])


def _dtw_average_cost(feature_a: np.ndarray, feature_b: np.ndarray) -> float:
    """Return DTW cost normalized by path length."""

    if feature_a.shape[1] < 2 or feature_b.shape[1] < 2:
        return float("nan")

    cost = cdist(feature_a.T, feature_b.T, metric="euclidean")
    acc_cost, path = librosa.sequence.dtw(C=cost)
    path_len = max(1, len(path))
    return float(acc_cost[-1, -1] / path_len)


def _cmvn(feature: np.ndarray) -> np.ndarray:
    """Cepstral mean and variance normalization per coefficient."""

    mean = np.mean(feature, axis=1, keepdims=True)
    std = np.std(feature, axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (feature - mean) / std


def _normalize_curve(values: np.ndarray) -> np.ndarray:
    """Normalize a curve to zero mean and unit max absolute value."""

    values = np.asarray(values, dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    centered = values - np.mean(values)
    max_abs = np.max(np.abs(centered)) if centered.size else 0.0
    if max_abs < 1e-9:
        return centered
    return centered / max_abs


def _relative_semitone(values: np.ndarray) -> np.ndarray:
    """Convert pitch values to semitone movement around the median."""

    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size == 0:
        return np.full_like(values, np.nan, dtype=float)
    median = np.median(finite)
    return 12.0 * np.log2(np.maximum(values, 1e-6) / median)


def _safe_nanmean(values: np.ndarray) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _safe_nanstd(values: np.ndarray) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.std(finite))


def _initial_mean(values: np.ndarray, ratio: float = 0.2) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    end = max(1, int(len(finite) * ratio))
    return float(np.mean(finite[:end]))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) < 1e-9:
        return float("nan")
    return float(numerator / denominator)


def _finite_or_default(value: float | None, default: float) -> float:
    if value is None or not np.isfinite(value):
        return default
    return float(value)


def _clip_score(value: float) -> float:
    return float(np.clip(value, 0.0, 100.0))
