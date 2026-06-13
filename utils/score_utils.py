"""Scoring and feedback helpers for pronunciation comparison."""

from __future__ import annotations

import numpy as np


def calculate_similarity_scores(metrics: dict[str, float]) -> dict[str, float | str]:
    """Calculate 0-100 scores from acoustic differences."""

    mfcc_dtw = _finite(metrics.get("mfcc_dtw_distance"), 16.0)
    pitch_curve = _finite(metrics.get("pitch_curve_diff"), 5.0)
    duration_diff = _finite(metrics.get("active_duration_diff"), 0.8)
    duration_ratio = _finite(metrics.get("active_duration_ratio"), 2.0)
    intensity_diff = _finite(metrics.get("intensity_curve_diff"), 12.0)

    duration_ratio_penalty = abs(np.log(max(duration_ratio, 1e-6)))

    mfcc_score = 100.0 * np.exp(-mfcc_dtw / 9.0)
    pitch_score = 100.0 * np.exp(-pitch_curve / 3.2)
    duration_score = 100.0 * np.exp(-(duration_diff / 0.75) - (duration_ratio_penalty / 0.55))
    intensity_score = 100.0 * np.exp(-intensity_diff / 10.0)

    overall = (
        mfcc_score * 0.38
        + pitch_score * 0.27
        + duration_score * 0.20
        + intensity_score * 0.15
    )
    overall = _clip(overall)

    return {
        "mfcc_score": _clip(mfcc_score),
        "pitch_score": _clip(pitch_score),
        "duration_score": _clip(duration_score),
        "intensity_score": _clip(intensity_score),
        "overall_score": overall,
        "grade": grade_from_score(overall),
    }


def grade_from_score(score: float) -> str:
    """Return the presentation-friendly score label."""

    if score >= 90:
        return "90〜100：非常に近い"
    if score >= 75:
        return "75〜89：かなり近い"
    if score >= 60:
        return "60〜74：やや違いがある"
    return "0〜59：大きな違いがある"


def beginner_feedback(metrics: dict[str, float], scores: dict[str, float | str]) -> list[str]:
    """Create beginner-friendly Japanese feedback."""

    messages: list[str] = []
    duration_signed = _finite(metrics.get("active_duration_signed_diff"), 0.0)
    duration_abs = abs(duration_signed)
    pitch_curve = _finite(metrics.get("pitch_curve_diff"), 0.0)
    pitch_mean = _finite(metrics.get("mean_f0_diff"), 0.0)
    intensity = _finite(metrics.get("intensity_curve_diff"), 0.0)
    mfcc = _finite(metrics.get("mfcc_dtw_distance"), 0.0)
    overall = float(scores.get("overall_score", 0.0))

    if duration_abs >= 0.25:
        if duration_signed < 0:
            messages.append("ネイティブ音声より短く発音されています。語尾まで急がずに発音すると自然になります。")
        else:
            messages.append("ネイティブ音声より長く発音されています。単語全体を少し短くまとめる練習が有効です。")
    else:
        messages.append("発音時間はネイティブ音声に近いです。")

    if pitch_curve >= 4.0:
        messages.append("声の高さの上がり下がりがネイティブ音声と大きく違います。アクセントの動きを聞き比べてください。")
    elif pitch_curve >= 2.0 or pitch_mean >= 30:
        messages.append("Pitch/F0に少し差があります。高さそのものと、上がる位置・下がる位置を確認してください。")
    else:
        messages.append("Pitch/F0の動きはネイティブ音声に近いです。")

    if intensity >= 6.0:
        messages.append("音量の強弱の流れに差があります。強く出す部分と弱くする部分を意識してください。")

    if mfcc >= 7.0:
        messages.append("MFCC-DTW距離が大きく、音色の時間変化に差があります。母音や子音の作り方を確認してください。")
    elif mfcc >= 4.0:
        messages.append("音色に少し差があります。母音の口の開き方や子音の出し方を見直すと改善できます。")
    else:
        messages.append("音色の特徴はネイティブ音声に比較的近いです。")

    if overall >= 90:
        messages.append("総合的に非常にネイティブ音声に近い発音です。")
    elif overall < 60:
        messages.append("全体として差が大きめです。まずは長さ、Pitch、音色の順に練習すると分かりやすいです。")

    return messages


def research_comments(metrics: dict[str, float], scores: dict[str, float | str]) -> list[str]:
    """Create concise comments for research presentation."""

    return [
        f"MFCC-DTW距離は {_fmt(metrics.get('mfcc_dtw_distance'))} で、音色特徴の時間的な近さを示します。",
        f"Pitch曲線差は {_fmt(metrics.get('pitch_curve_diff'))} semitone、平均F0差は {_fmt(metrics.get('mean_f0_diff'))} Hzです。",
        f"有声音長差は {_fmt(metrics.get('active_duration_diff'))} 秒、Intensity曲線差は {_fmt(metrics.get('intensity_curve_diff'))} dBです。",
        f"総合スコアは {_fmt(scores.get('overall_score'))}/100 です。",
    ]


def _finite(value: float | None, default: float) -> float:
    if value is None or not np.isfinite(value):
        return default
    return float(value)


def _clip(value: float) -> float:
    return float(np.clip(value, 0.0, 100.0))


def _fmt(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "未抽出"
    if not np.isfinite(number):
        return "未抽出"
    return f"{number:.3f}"
