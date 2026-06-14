"""Praat-style acoustic analysis and visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

try:
    import japanize_matplotlib  # noqa: F401
except ImportError:
    japanize_matplotlib = None

from .audio_preprocess import PreprocessedAudio, preprocess_audio
from .score_utils import (
    beginner_feedback,
    calculate_similarity_scores,
    research_comments,
)


HOP_LENGTH = 256
FRAME_LENGTH = 1024
N_FFT = 1024

plt.rcParams["axes.unicode_minus"] = False


def analyze_pair(
    native_path: str | Path,
    learner_path: str | Path,
    *,
    target_sr: int = 22050,
    fmin: float = 75.0,
    fmax: float = 300.0,
    max_frequency: float = 5000.0,
) -> dict[str, Any]:
    """Run stable preprocessing, Praat-style features, metrics, and feedback."""

    native = analyze_single(native_path, target_sr, fmin, fmax, max_frequency)
    learner = analyze_single(learner_path, target_sr, fmin, fmax, max_frequency)
    metrics = compare_features(native, learner)
    scores = calculate_similarity_scores(metrics)

    return {
        "native": native,
        "learner": learner,
        "metrics": metrics,
        "scores": scores,
        "beginner_feedback": beginner_feedback(metrics, scores),
        "research_comments": research_comments(metrics, scores),
        "settings": {
            "target_sr": target_sr,
            "fmin": fmin,
            "fmax": fmax,
            "max_frequency": max_frequency,
        },
    }


def analyze_single(
    audio_path: str | Path,
    target_sr: int,
    fmin: float,
    fmax: float,
    max_frequency: float,
) -> dict[str, Any]:
    """Analyze one audio file after preprocessing."""

    audio = preprocess_audio(audio_path, target_sr=target_sr)
    pitch_time, f0 = extract_pitch(audio, fmin=fmin, fmax=fmax)
    intensity_time, intensity_db = extract_intensity(audio)
    spec = create_spectrogram(audio, max_frequency=max_frequency)
    mfcc = extract_mfcc(audio)

    return {
        "audio": audio,
        "pitch_time": pitch_time,
        "f0": f0,
        "f0_stats": f0_statistics(f0),
        "intensity_time": intensity_time,
        "intensity_db": intensity_db,
        "spectrogram": spec,
        "mfcc": mfcc,
        "mfcc_mean": np.mean(mfcc, axis=1),
    }


def extract_pitch(audio: PreprocessedAudio, fmin: float, fmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Extract F0 with librosa.pyin and keep unvoiced frames as NaN."""

    try:
        f0, _, _ = librosa.pyin(
            audio.y,
            sr=audio.sr,
            fmin=fmin,
            fmax=fmax,
            frame_length=2048,
            hop_length=HOP_LENGTH,
        )
    except Exception:
        f0 = None

    if f0 is None or np.sum(np.isfinite(f0)) < 2:
        f0 = librosa.yin(
            audio.y,
            sr=audio.sr,
            fmin=fmin,
            fmax=fmax,
            frame_length=2048,
            hop_length=HOP_LENGTH,
        )
        rms = librosa.feature.rms(y=audio.y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
        threshold = np.nanmax(rms) * 0.08 if rms.size else 0.0
        f0 = np.where(_resize_1d(rms, len(f0)) >= threshold, f0, np.nan)

    time = librosa.frames_to_time(np.arange(len(f0)), sr=audio.sr, hop_length=HOP_LENGTH)
    return time, f0.astype(np.float32)


def extract_intensity(audio: PreprocessedAudio) -> tuple[np.ndarray, np.ndarray]:
    """Extract RMSE and convert it to a Praat-like dBFS intensity curve."""

    rms = librosa.feature.rms(y=audio.y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    intensity_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    time = librosa.frames_to_time(np.arange(len(intensity_db)), sr=audio.sr, hop_length=HOP_LENGTH)
    return time, intensity_db.astype(np.float32)


def create_spectrogram(audio: PreprocessedAudio, max_frequency: float) -> dict[str, np.ndarray]:
    """Create dB spectrogram data."""

    stft = librosa.stft(audio.y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
    freqs = librosa.fft_frequencies(sr=audio.sr, n_fft=N_FFT)
    times = librosa.frames_to_time(np.arange(db.shape[1]), sr=audio.sr, hop_length=HOP_LENGTH)
    keep = freqs <= max_frequency
    return {
        "db": db[keep],
        "freqs": freqs[keep],
        "times": times,
    }


def extract_mfcc(audio: PreprocessedAudio, n_mfcc: int = 13) -> np.ndarray:
    """Extract 13 MFCC coefficients."""

    return librosa.feature.mfcc(y=audio.y, sr=audio.sr, n_mfcc=n_mfcc, hop_length=HOP_LENGTH).astype(np.float32)


def compare_features(native: dict[str, Any], learner: dict[str, Any]) -> dict[str, float]:
    """Compare acoustic features after preprocessing."""

    native_audio = native["audio"]
    learner_audio = learner["audio"]
    mean_f0_diff = _mean_abs_finite(native["f0"], learner["f0"], target_len=120)
    pitch_curve_diff = _relative_curve_diff(native["f0"], learner["f0"], target_len=120)
    intensity_curve_diff = _mean_abs_finite(native["intensity_db"], learner["intensity_db"], target_len=120)
    native_mean_intensity = _finite_mean(native["intensity_db"])
    learner_mean_intensity = _finite_mean(learner["intensity_db"])
    mean_intensity_diff = learner_mean_intensity - native_mean_intensity
    mfcc_mean_distance = float(np.linalg.norm(np.mean(native["mfcc"][1:], axis=1) - np.mean(learner["mfcc"][1:], axis=1)))
    mfcc_dtw_distance = mfcc_dtw(native["mfcc"], learner["mfcc"])
    spectrogram_distance = _spectrogram_distance(native["spectrogram"]["db"], learner["spectrogram"]["db"])

    active_signed = learner_audio.active_duration - native_audio.active_duration
    active_diff = abs(active_signed)
    active_ratio = _safe_ratio(learner_audio.active_duration, native_audio.active_duration)

    return {
        "native_original_duration": native_audio.original_duration,
        "learner_original_duration": learner_audio.original_duration,
        "native_active_duration": native_audio.active_duration,
        "learner_active_duration": learner_audio.active_duration,
        "active_duration_signed_diff": active_signed,
        "active_duration_diff": active_diff,
        "active_duration_ratio": active_ratio,
        "mean_f0_diff": mean_f0_diff,
        "pitch_curve_diff": pitch_curve_diff,
        "native_mean_f0": native["f0_stats"]["mean"],
        "learner_mean_f0": learner["f0_stats"]["mean"],
        "native_min_f0": native["f0_stats"]["min"],
        "learner_min_f0": learner["f0_stats"]["min"],
        "native_max_f0": native["f0_stats"]["max"],
        "learner_max_f0": learner["f0_stats"]["max"],
        "native_mean_intensity": native_mean_intensity,
        "learner_mean_intensity": learner_mean_intensity,
        "mean_intensity_diff": mean_intensity_diff,
        "intensity_curve_diff": intensity_curve_diff,
        "mfcc_mean_distance": mfcc_mean_distance,
        "mfcc_dtw_distance": mfcc_dtw_distance,
        "spectrogram_distance": spectrogram_distance,
    }


def mfcc_dtw(native_mfcc: np.ndarray, learner_mfcc: np.ndarray) -> float:
    """Calculate normalized DTW distance between MFCC sequences."""

    native_feature = _cmvn(native_mfcc[1:])
    learner_feature = _cmvn(learner_mfcc[1:])
    if native_feature.shape[1] < 2 or learner_feature.shape[1] < 2:
        return float("nan")

    cost = cdist(native_feature.T, learner_feature.T, metric="euclidean")
    acc_cost, path = librosa.sequence.dtw(C=cost)
    return float(acc_cost[-1, -1] / max(1, len(path)))


def f0_statistics(f0: np.ndarray) -> dict[str, float]:
    """Return mean, min, and max F0 while ignoring unvoiced NaN frames."""

    finite = np.asarray(f0)[np.isfinite(f0)]
    if finite.size == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def plot_waveform_praat(result: dict[str, Any]) -> plt.Figure:
    """Plot native and learner waveforms vertically."""

    native = result["native"]["audio"]
    learner = result["learner"]["audio"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), dpi=120, sharex=False)

    for ax, audio, title in [
        (axes[0], native, "ネイティブ音声"),
        (axes[1], learner, "非ネイティブ音声"),
    ]:
        time = np.arange(len(audio.y_original)) / audio.sr
        active_time = np.arange(len(audio.y)) / audio.sr
        ax.plot(time, audio.y_original, color="#BDBDBD", linewidth=0.8, label="元音声")
        ax.plot(active_time + audio.trim_start_sec, audio.y, color="#111111", linewidth=1.0, label="無音除去後")
        ax.axvspan(0, audio.trim_start_sec, color="#EEEEEE", alpha=0.8)
        ax.axvspan(audio.trim_end_sec, audio.original_duration, color="#EEEEEE", alpha=0.8)
        ax.axvline(audio.trim_start_sec, color="#D55E00", linestyle="--", linewidth=1)
        ax.axvline(audio.trim_end_sec, color="#D55E00", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_ylabel("振幅")
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("時間（秒）")
    fig.tight_layout()
    return fig


def plot_spectrogram_praat(result: dict[str, Any]) -> plt.Figure:
    """Plot black-white spectrograms vertically."""

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), dpi=120, sharex=False)
    last_img = None
    for ax, item, title in [
        (axes[0], result["native"], "ネイティブ音声"),
        (axes[1], result["learner"], "非ネイティブ音声"),
    ]:
        spec = item["spectrogram"]
        extent = [spec["times"][0], spec["times"][-1], spec["freqs"][0], spec["freqs"][-1]]
        last_img = ax.imshow(
            spec["db"],
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="Greys",
            vmin=-80,
            vmax=0,
        )
        ax.set_title(title)
        ax.set_ylabel("周波数（Hz）")
    axes[-1].set_xlabel("時間（秒）")
    if last_img is not None:
        fig.colorbar(last_img, ax=axes, format="%+2.0f dB", shrink=0.9)
    fig.subplots_adjust(hspace=0.45, right=0.88)
    return fig


def plot_pitch_praat(result: dict[str, Any]) -> plt.Figure:
    """Plot F0 curves; NaN frames naturally break the line."""

    settings = result["settings"]
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=120)
    ax.plot(result["native"]["pitch_time"], result["native"]["f0"], color="#111111", linewidth=1.8, label="ネイティブ")
    ax.plot(result["learner"]["pitch_time"], result["learner"]["f0"], color="#D55E00", linewidth=1.5, label="非ネイティブ")
    ax.set_ylim(settings["fmin"], settings["fmax"])
    ax.set_title("Pitch / F0 比較")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("F0（Hz）")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_intensity_praat(result: dict[str, Any]) -> plt.Figure:
    """Plot RMSE-derived intensity in dBFS."""

    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=120)
    ax.plot(result["native"]["intensity_time"], result["native"]["intensity_db"], color="#111111", linewidth=1.8, label="ネイティブ")
    ax.plot(result["learner"]["intensity_time"], result["learner"]["intensity_db"], color="#0072B2", linewidth=1.5, label="非ネイティブ")
    ax.set_title("Intensity / RMSE(dB) 比較")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("Intensity（dBFS）")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_mfcc_heatmap(result: dict[str, Any]) -> plt.Figure:
    """Plot MFCC heatmaps for native and learner audio."""

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), dpi=120, sharex=False)
    last_img = None
    for ax, item, title in [
        (axes[0], result["native"], "ネイティブ音声"),
        (axes[1], result["learner"], "非ネイティブ音声"),
    ]:
        mfcc = item["mfcc"]
        last_img = ax.imshow(mfcc, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(f"MFCCヒートマップ：{title}")
        ax.set_ylabel("係数番号")
    axes[-1].set_xlabel("フレーム")
    if last_img is not None:
        fig.colorbar(last_img, ax=axes, shrink=0.9)
    fig.subplots_adjust(hspace=0.45, right=0.88)
    return fig


def plot_mfcc_mean(result: dict[str, Any]) -> plt.Figure:
    """Plot average MFCC vectors."""

    native_mean = result["native"]["mfcc_mean"]
    learner_mean = result["learner"]["mfcc_mean"]
    x = np.arange(1, len(native_mean) + 1)
    fig, ax = plt.subplots(figsize=(11, 4.0), dpi=120)
    ax.plot(x, native_mean, marker="o", color="#111111", label="ネイティブ")
    ax.plot(x, learner_mean, marker="o", color="#D55E00", label="非ネイティブ")
    ax.set_title("MFCC平均ベクトル比較")
    ax.set_xlabel("MFCC係数番号")
    ax.set_ylabel("平均値")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_score_breakdown(result: dict[str, Any]) -> plt.Figure:
    """Plot score breakdown."""

    scores = result["scores"]
    labels = ["MFCC-DTW", "Pitch曲線", "Duration", "Intensity", "総合"]
    values = [
        scores["mfcc_score"],
        scores["pitch_score"],
        scores["duration_score"],
        scores["intensity_score"],
        scores["overall_score"],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=120)
    ax.bar(labels, values, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#333333"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("スコア（0〜100）")
    ax.set_title("総合スコア内訳")
    ax.grid(True, axis="y", alpha=0.25)
    for label, value in zip(labels, values):
        ax.text(label, min(float(value) + 2, 98), f"{float(value):.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def _resize_1d(values: np.ndarray, target_len: int) -> np.ndarray:
    if len(values) == target_len:
        return values
    if len(values) == 0:
        return np.zeros(target_len, dtype=float)
    old_x = np.linspace(0.0, 1.0, len(values))
    new_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(new_x, old_x, values)


def _mean_abs_finite(a: np.ndarray, b: np.ndarray, target_len: int) -> float:
    a2 = _resample_finite(a, target_len)
    b2 = _resample_finite(b, target_len)
    valid = np.isfinite(a2) & np.isfinite(b2)
    if np.sum(valid) < 2:
        return float("nan")
    return float(np.mean(np.abs(a2[valid] - b2[valid])))


def _relative_curve_diff(a: np.ndarray, b: np.ndarray, target_len: int) -> float:
    a2 = _resample_finite(a, target_len)
    b2 = _resample_finite(b, target_len)
    valid = np.isfinite(a2) & np.isfinite(b2) & (a2 > 0) & (b2 > 0)
    if np.sum(valid) < 3:
        return float("nan")
    a_rel = _relative_semitone(a2[valid])
    b_rel = _relative_semitone(b2[valid])
    return float(np.mean(np.abs(a_rel - b_rel)))


def _resample_finite(values: np.ndarray, target_len: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if np.sum(valid) < 2:
        return np.full(target_len, np.nan)
    old_x = np.linspace(0.0, 1.0, len(values))
    new_x = np.linspace(0.0, 1.0, target_len)
    return np.interp(new_x, old_x[valid], values[valid])


def _relative_semitone(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values) & (values > 0)]
    if finite.size == 0:
        return np.full_like(values, np.nan)
    median = np.median(finite)
    return 12.0 * np.log2(np.maximum(values, 1e-6) / median)


def _finite_mean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _spectrogram_distance(native_db: np.ndarray, learner_db: np.ndarray) -> float:
    native = _resize_2d(np.asarray(native_db, dtype=float), (80, 120))
    learner = _resize_2d(np.asarray(learner_db, dtype=float), (80, 120))
    valid = np.isfinite(native) & np.isfinite(learner)
    if np.sum(valid) == 0:
        return float("nan")
    return float(np.mean(np.abs(native[valid] - learner[valid])))


def _resize_2d(values: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if values.size == 0:
        return np.full(target_shape, np.nan)
    rows, cols = values.shape
    target_rows, target_cols = target_shape
    old_x = np.linspace(0.0, 1.0, cols)
    new_x = np.linspace(0.0, 1.0, target_cols)
    resized_cols = np.vstack([np.interp(new_x, old_x, row) for row in values])
    old_y = np.linspace(0.0, 1.0, rows)
    new_y = np.linspace(0.0, 1.0, target_rows)
    return np.vstack([
        np.interp(new_y, old_y, resized_cols[:, col])
        for col in range(target_cols)
    ]).T


def _cmvn(feature: np.ndarray) -> np.ndarray:
    mean = np.mean(feature, axis=1, keepdims=True)
    std = np.std(feature, axis=1, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (feature - mean) / std


def _safe_ratio(num: float, den: float) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < 1e-9:
        return float("nan")
    return float(num / den)
