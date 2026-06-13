"""Beginner-friendly Japanese feedback generation."""

from __future__ import annotations

import numpy as np


def grade_from_score(overall_score: float) -> str:
    """Convert a 0-100 overall score into A-D evaluation."""

    if overall_score >= 85:
        return "A：かなり近い"
    if overall_score >= 70:
        return "B：やや近い"
    if overall_score >= 55:
        return "C：少し違いがある"
    return "D：大きな違いがある"


def generate_feedback(metrics: dict[str, float], scores: dict[str, float]) -> dict[str, object]:
    """Create feedback sentences from acoustic metrics."""

    messages: list[str] = []

    duration_signed_diff = metrics.get("duration_signed_diff", 0.0)
    duration_diff = metrics.get("duration_diff", 0.0)
    pitch_diff = metrics.get("pitch_diff", float("nan"))
    pitch_variation_ratio = metrics.get("pitch_variation_ratio", float("nan"))
    mfcc_distance = metrics.get("mfcc_distance", 0.0)
    mfcc_dtw_distance = metrics.get("mfcc_dtw_distance", 0.0)
    pitch_contour_diff = metrics.get("pitch_contour_diff", float("nan"))
    pitch_correlation = metrics.get("pitch_correlation", float("nan"))
    rmse_envelope_distance = metrics.get("rmse_envelope_distance", 0.0)
    spectral_centroid_diff = metrics.get("spectral_centroid_diff", 0.0)
    initial_rmse_ratio = metrics.get("initial_rmse_ratio", float("nan"))
    rmse_signed_diff = metrics.get("rmse_signed_diff", 0.0)
    waveform_similarity = metrics.get("waveform_similarity", float("nan"))

    if np.isfinite(waveform_similarity) and waveform_similarity > 0.995:
        messages.append("注意：ネイティブ音声と学習者音声がほぼ同一に見えます。同じ音声ファイルを比較していないか確認してください。")

    if duration_diff >= 0.25:
        if duration_signed_diff < 0:
            messages.append("ネイティブ音声より少し短く発音されています。語尾まで急がずに発音すると、より自然に聞こえます。")
        else:
            messages.append("ネイティブ音声より少し長く発音されています。単語全体をもう少し短くまとめると、自然な長さに近づきます。")
    else:
        messages.append("発音時間はネイティブ音声に近いです。")

    if np.isfinite(pitch_diff):
        if pitch_diff >= 35:
            messages.append("Pitch/F0 の差が大きいため、声の高さがネイティブ音声と違って聞こえる可能性があります。")
        elif pitch_diff >= 18:
            messages.append("声の高さに少し差があります。ネイティブ音声の高さの動きをまねると、さらに自然になります。")
        else:
            messages.append("声の高さはネイティブ音声に近いです。")
    else:
        messages.append("Pitch/F0 を十分に抽出できませんでした。録音音量や周囲の雑音を確認してください。")

    if np.isfinite(pitch_variation_ratio) and pitch_variation_ratio < 0.7:
        messages.append("音の高さの変化が少ないため、少し平坦に聞こえる可能性があります。")

    if np.isfinite(pitch_contour_diff):
        if pitch_contour_diff >= 4.0:
            messages.append("Pitch/F0の上がり下がりの形がネイティブ音声と大きく違います。単語全体の高さの動きを聞きながら練習してください。")
        elif pitch_contour_diff >= 2.0:
            messages.append("Pitch/F0の輪郭に少し差があります。声の高さそのものだけでなく、上がる位置と下がる位置を確認してください。")

    if np.isfinite(pitch_correlation) and pitch_correlation < 0.3:
        messages.append("Pitch/F0の相関が低いため、イントネーションの流れがネイティブ音声と異なる可能性があります。")

    if mfcc_distance >= 45:
        messages.append("MFCC距離が大きいため、音色に差があります。母音の口の開き方や子音の出し方を確認してください。")
    elif mfcc_distance >= 25:
        messages.append("MFCC距離に少し差があります。音色は近い部分もありますが、一部の母音や子音を見直すとよくなります。")
    else:
        messages.append("MFCC距離は小さく、全体的な音色はネイティブ音声に近いです。")

    if mfcc_dtw_distance >= 7.0:
        messages.append("MFCC-DTW距離が大きいため、音色の時間変化がネイティブ音声と違います。母音から子音へ移る部分をゆっくり聞き比べてください。")
    elif mfcc_dtw_distance >= 4.0:
        messages.append("MFCC-DTW距離に少し差があります。発音の途中で音色が変わるタイミングに違いがある可能性があります。")

    if rmse_envelope_distance >= 0.35:
        messages.append("音量の山の位置がネイティブ音声と違います。強く出す部分と弱くする部分を確認してください。")

    if spectral_centroid_diff >= 1200:
        messages.append("スペクトル重心の差が大きく、音が明るすぎる、またはこもって聞こえる可能性があります。")
    elif spectral_centroid_diff >= 700:
        messages.append("スペクトル重心に少し差があり、子音や母音の響き方に違いがある可能性があります。")

    if np.isfinite(initial_rmse_ratio) and initial_rmse_ratio < 0.75:
        messages.append("語頭の音量が弱いため、語頭の母音が弱くなっている可能性があります。最初の音をはっきり出してみてください。")

    if abs(rmse_signed_diff) >= 0.03:
        if rmse_signed_diff < 0:
            messages.append("学習者音声は全体的に音量が小さめです。マイクに近づくか、少し大きめに発音してください。")
        else:
            messages.append("学習者音声は全体的に音量が大きめです。音割れしないように、マイクとの距離を少し調整してください。")

    overall_score = scores.get("overall_score", 0.0)
    grade = grade_from_score(overall_score)

    if overall_score >= 85:
        messages.append("全体的にネイティブ音声に近い発音です。")
    elif overall_score < 55:
        messages.append("全体としてネイティブ音声との差が大きめです。まずは長さと声の高さの動きを意識して練習してください。")

    return {
        "grade": grade,
        "overall_score": overall_score,
        "messages": messages,
        "feedback_text": "\n".join(messages),
    }
