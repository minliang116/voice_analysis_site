"""Matplotlib graph utilities for research-friendly visualizations."""

from __future__ import annotations

import matplotlib

if hasattr(matplotlib, "use"):
    matplotlib.use("Agg")

import librosa
import librosa.display
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


JP_FONT_CANDIDATES = [
    "Yu Gothic",
    "Meiryo",
    "MS Gothic",
    "Noto Sans CJK JP",
    "IPAexGothic",
    "DejaVu Sans",
]


def setup_japanese_font() -> None:
    """Configure matplotlib so Japanese labels do not become tofu boxes."""

    plt.rcParams["font.family"] = [_select_font()]
    plt.rcParams["axes.unicode_minus"] = False


def plot_waveform_comparison(result: dict) -> tuple[plt.Figure, str]:
    """Create a waveform comparison figure."""

    setup_japanese_font()
    native = result["native"]
    learner = result["learner"]
    metrics = result["metrics"]

    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=120)
    native_time = np.arange(len(native["y"])) / native["sr"]
    learner_time = np.arange(len(learner["y"])) / learner["sr"]

    ax.plot(native_time, _normalize_for_plot(native["y"]), label="ネイティブ", color="#111111", linewidth=1.2)
    ax.plot(learner_time, _normalize_for_plot(learner["y"]), label="学習者", color="#C44E52", linewidth=1.0, alpha=0.9)
    ax.set_title("波形比較")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("振幅（正規化）")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    signed = metrics["duration_signed_diff"]
    if abs(signed) < 0.15:
        insight = "発音時間と音量の山はおおむね近いです。"
    elif signed < 0:
        insight = "学習者音声の波形が短く、ネイティブより早く発音している可能性があります。"
    else:
        insight = "学習者音声の波形が長く、ネイティブよりゆっくり発音している可能性があります。"
    return fig, insight


def plot_pitch_comparison(result: dict) -> tuple[plt.Figure, str]:
    """Create a Pitch/F0 line graph."""

    setup_japanese_font()
    native = result["native"]
    learner = result["learner"]
    metrics = result["metrics"]

    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=120)
    ax.plot(native["pitch_time"], native["f0"], label="ネイティブ", color="#111111", linewidth=1.5)
    ax.plot(learner["pitch_time"], learner["f0"], label="学習者", color="#C44E52", linewidth=1.3)
    ax.set_title("Pitch / F0 比較")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("周波数（Hz）")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    pitch_diff = metrics["pitch_diff"]
    if not np.isfinite(pitch_diff):
        insight = "Pitch/F0が十分に抽出できないため、録音環境や音量の確認が必要です。"
    elif pitch_diff < 18:
        insight = "声の高さの平均的な差は小さく、ネイティブ音声に近いです。"
    elif pitch_diff < 35:
        insight = "声の高さに少し差があり、イントネーション練習の余地があります。"
    else:
        insight = "声の高さの差が大きく、ネイティブ音声の上がり下がりをよく聞く必要があります。"
    return fig, insight


def plot_rmse_comparison(result: dict) -> tuple[plt.Figure, str]:
    """Create an RMSE/RMS energy comparison graph."""

    setup_japanese_font()
    native = result["native"]
    learner = result["learner"]
    metrics = result["metrics"]

    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=120)
    ax.plot(native["rmse_time"], native["rmse"], label="ネイティブ", color="#111111", linewidth=1.5)
    ax.plot(learner["rmse_time"], learner["rmse"], label="学習者", color="#C44E52", linewidth=1.3)
    ax.set_title("RMSE比較")
    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("音量エネルギー")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    diff = metrics["rmse_signed_diff"]
    if abs(diff) < 0.03:
        insight = "音量の強弱はネイティブ音声に近いです。"
    elif diff < 0:
        insight = "学習者音声の音量エネルギーが弱く、語頭や語尾が小さく聞こえる可能性があります。"
    else:
        insight = "学習者音声の音量エネルギーが強く、録音音量が大きい可能性があります。"
    return fig, insight


def plot_mfcc_comparison(result: dict) -> tuple[plt.Figure, str]:
    """Create a mean MFCC comparison graph."""

    setup_japanese_font()
    native_mean = result["native"]["mfcc_mean"]
    learner_mean = result["learner"]["mfcc_mean"]
    metrics = result["metrics"]

    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=120)
    x = np.arange(1, len(native_mean) + 1)
    ax.plot(x, native_mean, marker="o", label="ネイティブ", color="#111111", linewidth=1.5)
    ax.plot(x, learner_mean, marker="o", label="学習者", color="#C44E52", linewidth=1.3)
    ax.set_title("MFCC平均比較")
    ax.set_xlabel("MFCC係数番号")
    ax.set_ylabel("平均値")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    distance = metrics["mfcc_distance"]
    if distance < 25:
        insight = "MFCCの形が近く、音色の特徴はネイティブ音声に近いです。"
    elif distance < 45:
        insight = "MFCCに少し差があり、母音や子音の音色に違いがある可能性があります。"
    else:
        insight = "MFCC距離が大きく、口の開き方や子音の出し方に違いがある可能性があります。"
    return fig, insight


def plot_spectrogram_comparison(result: dict) -> tuple[plt.Figure, str]:
    """Create black-white spectrograms similar to Praat-style inspection."""

    setup_japanese_font()
    native = result["native"]
    learner = result["learner"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), dpi=120, sharex=False)
    for ax, item, title in [
        (axes[0], native, "ネイティブ音声"),
        (axes[1], learner, "学習者音声"),
    ]:
        stft = librosa.stft(item["y"], n_fft=1024, hop_length=256)
        db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        img = librosa.display.specshow(
            db,
            sr=item["sr"],
            hop_length=256,
            x_axis="time",
            y_axis="hz",
            cmap="Greys",
            ax=ax,
        )
        ax.set_title(f"スペクトログラム比較：{title}")
        ax.set_xlabel("時間（秒）")
        ax.set_ylabel("周波数（Hz）")

    fig.colorbar(img, ax=axes, format="%+2.0f dB", shrink=0.9)
    fig.subplots_adjust(hspace=0.5, right=0.88)

    insight = "黒い部分が強い周波数成分です。ネイティブと学習者で黒い帯の位置や長さが違う部分に、音色や発音時間の差が表れます。"
    return fig, insight


def plot_overall_score(result: dict) -> tuple[plt.Figure, str]:
    """Create a compact score graph for presentation."""

    setup_japanese_font()
    scores = result["scores"]

    labels = ["MFCC平均", "MFCC-DTW", "Pitch高さ", "Pitch輪郭", "音量", "Duration", "スペクトル", "総合"]
    values = [
        scores["mfcc_score"],
        scores["mfcc_dtw_score"],
        scores["pitch_score"],
        scores["pitch_contour_score"],
        scores["rmse_score"],
        scores["duration_score"],
        scores["spectral_score"],
        scores["overall_score"],
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=120)
    ax.plot(labels, values, marker="o", color="#2F4F4F", linewidth=2.0)
    ax.fill_between(labels, values, color="#2F4F4F", alpha=0.12)
    ax.set_title("総合スコアグラフ")
    ax.set_xlabel("評価項目")
    ax.set_ylabel("スコア（0〜100）")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.25)
    for label, value in zip(labels, values):
        ax.text(label, min(value + 3, 98), f"{value:.1f}", ha="center", fontsize=8)
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()

    overall = scores["overall_score"]
    if overall >= 85:
        insight = "総合スコアが高く、発音全体はネイティブ音声にかなり近いです。"
    elif overall >= 70:
        insight = "全体として近い発音ですが、一部の特徴に改善の余地があります。"
    elif overall >= 55:
        insight = "ネイティブ音声との差がいくつか見られます。MFCC-DTW、Pitch輪郭、Durationなど、低い項目から練習すると効果的です。"
    else:
        insight = "複数の音響特徴に大きな差があります。まずは発音時間、Pitch輪郭、音色の時間変化を確認してください。"
    return fig, insight


def _normalize_for_plot(y: np.ndarray) -> np.ndarray:
    max_abs = np.max(np.abs(y)) if len(y) else 0.0
    if max_abs <= 1e-9:
        return y
    return y / max_abs


def _select_font() -> str:
    """Return the first installed Japanese-capable font candidate."""

    installed = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in JP_FONT_CANDIDATES:
        if candidate in installed:
            return candidate
    return "DejaVu Sans"
