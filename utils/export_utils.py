"""Detailed CSV, JSON, and GPT-ready export helpers."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .file_utils import append_csv_row, ensure_csv_with_header, sanitize_filename


DETAILED_ANALYSIS_COLUMNS = [
    "datetime",
    "word",
    "hiragana",
    "native_audio_path",
    "non_native_audio_path",
    "speaker_id",
    "native_language",
    "gender",
    "native_duration",
    "non_native_duration",
    "duration_diff",
    "native_voiced_duration",
    "non_native_voiced_duration",
    "voiced_duration_diff",
    "native_mean_f0",
    "non_native_mean_f0",
    "mean_f0_diff",
    "native_max_f0",
    "non_native_max_f0",
    "max_f0_diff",
    "native_min_f0",
    "non_native_min_f0",
    "min_f0_diff",
    "pitch_curve_distance",
    "native_mean_intensity",
    "non_native_mean_intensity",
    "mean_intensity_diff",
    "intensity_curve_distance",
    "mfcc_mean_distance",
    "mfcc_dtw_distance",
    "spectrogram_distance",
    "overall_score",
    "grade",
    "beginner_feedback",
    "research_comment",
    "possible_problem_points",
    "created_by",
]

GPT_ANALYSIS_COLUMNS = [
    "word",
    "hiragana",
    "speaker_id",
    "native_language",
    "gender",
    "duration_summary",
    "pitch_summary",
    "intensity_summary",
    "mfcc_summary",
    "spectrogram_summary",
    "overall_summary",
    "beginner_feedback",
    "research_comment",
    "problem_tags",
]

GROUP_COMPARISON_COLUMNS = [
    "datetime",
    "word",
    "hiragana",
    "speaker_id",
    "native_language",
    "overall_score",
    "same_word_average_score",
    "same_language_average_score",
    "all_non_native_average_score",
    "speaker_relative_comment",
    "language_group_comment",
]


def build_export_bundle(
    *,
    result: dict[str, Any],
    selected_word: dict[str, Any],
    native_path: Path,
    learner_path: Path | None,
    learner_label: str,
    user_info: dict[str, Any],
    analysis_datetime: str,
) -> dict[str, Any]:
    """Build all export rows and GPT prompt text without writing files."""

    metrics = result["metrics"]
    scores = result["scores"]
    speaker_id = infer_speaker_id(user_info, learner_path, learner_label)
    native_language = infer_native_language(user_info, learner_path)
    gender = infer_gender(user_info, learner_path)
    tags = build_problem_tags(metrics, scores)
    possible_points = build_possible_problem_points(tags)
    beginner_feedback = " / ".join(result.get("beginner_feedback", []))
    research_comment = " / ".join(result.get("research_comments", []))

    detailed_row = {
        "datetime": analysis_datetime,
        "word": selected_word["word"],
        "hiragana": selected_word["hiragana"],
        "native_audio_path": str(native_path),
        "non_native_audio_path": str(learner_path or ""),
        "speaker_id": speaker_id,
        "native_language": native_language,
        "gender": gender,
        "native_duration": _round(metrics.get("native_original_duration")),
        "non_native_duration": _round(metrics.get("learner_original_duration")),
        "duration_diff": _round(_signed_diff(metrics.get("learner_original_duration"), metrics.get("native_original_duration"))),
        "native_voiced_duration": _round(metrics.get("native_active_duration")),
        "non_native_voiced_duration": _round(metrics.get("learner_active_duration")),
        "voiced_duration_diff": _round(metrics.get("active_duration_signed_diff")),
        "native_mean_f0": _round(metrics.get("native_mean_f0")),
        "non_native_mean_f0": _round(metrics.get("learner_mean_f0")),
        "mean_f0_diff": _round(_signed_diff(metrics.get("learner_mean_f0"), metrics.get("native_mean_f0"))),
        "native_max_f0": _round(metrics.get("native_max_f0")),
        "non_native_max_f0": _round(metrics.get("learner_max_f0")),
        "max_f0_diff": _round(_signed_diff(metrics.get("learner_max_f0"), metrics.get("native_max_f0"))),
        "native_min_f0": _round(metrics.get("native_min_f0")),
        "non_native_min_f0": _round(metrics.get("learner_min_f0")),
        "min_f0_diff": _round(_signed_diff(metrics.get("learner_min_f0"), metrics.get("native_min_f0"))),
        "pitch_curve_distance": _round(metrics.get("pitch_curve_diff")),
        "native_mean_intensity": _round(metrics.get("native_mean_intensity")),
        "non_native_mean_intensity": _round(metrics.get("learner_mean_intensity")),
        "mean_intensity_diff": _round(metrics.get("mean_intensity_diff")),
        "intensity_curve_distance": _round(metrics.get("intensity_curve_diff")),
        "mfcc_mean_distance": _round(metrics.get("mfcc_mean_distance")),
        "mfcc_dtw_distance": _round(metrics.get("mfcc_dtw_distance")),
        "spectrogram_distance": _round(metrics.get("spectrogram_distance")),
        "overall_score": _round(scores.get("overall_score")),
        "grade": str(scores.get("grade", "")),
        "beginner_feedback": beginner_feedback,
        "research_comment": research_comment,
        "possible_problem_points": " / ".join(possible_points),
        "created_by": "voice_analysis_site",
    }

    json_data = build_json_data(detailed_row, tags, possible_points)
    gpt_row = build_gpt_dataset_row(detailed_row, tags)
    prompt_text = build_gpt_prompt_text(detailed_row, gpt_row, None)
    file_stem = build_file_stem(analysis_datetime, speaker_id, selected_word["word"])

    return {
        "detailed_row": detailed_row,
        "json_data": json_data,
        "gpt_row": gpt_row,
        "prompt_text": prompt_text,
        "problem_tags": tags,
        "possible_problem_points": possible_points,
        "file_stem": file_stem,
    }


def save_extended_analysis_outputs(base_dir: str | Path, bundle: dict[str, Any]) -> dict[str, Any]:
    """Write detailed CSV, JSON, GPT dataset, group comparison, and prompt."""

    base = Path(base_dir)
    results_dir = base / "results"
    json_dir = results_dir / "json"
    prompt_dir = results_dir / "gpt_prompts"
    json_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir.mkdir(parents=True, exist_ok=True)

    detailed_csv = results_dir / "detailed_analysis_results.csv"
    gpt_csv = results_dir / "gpt_analysis_dataset.csv"
    group_csv = results_dir / "group_comparison_results.csv"
    ensure_csv_with_header(detailed_csv, DETAILED_ANALYSIS_COLUMNS)
    ensure_csv_with_header(gpt_csv, GPT_ANALYSIS_COLUMNS)
    ensure_csv_with_header(group_csv, GROUP_COMPARISON_COLUMNS)

    detailed_row = bundle["detailed_row"]
    gpt_row = bundle["gpt_row"]
    append_csv_row(detailed_csv, detailed_row, DETAILED_ANALYSIS_COLUMNS)
    append_csv_row(gpt_csv, gpt_row, GPT_ANALYSIS_COLUMNS)

    group_row = build_group_comparison_row(detailed_csv, detailed_row)
    append_csv_row(group_csv, group_row, GROUP_COMPARISON_COLUMNS)

    json_data = dict(bundle["json_data"])
    json_data["group_comparison"] = _json_safe(group_row)
    prompt_text = build_gpt_prompt_text(detailed_row, gpt_row, group_row)

    json_path = json_dir / f"{bundle['file_stem']}.json"
    prompt_path = prompt_dir / f"{bundle['file_stem']}_gpt_prompt.txt"
    json_path.write_text(json.dumps(_json_safe(json_data), ensure_ascii=False, indent=2), encoding="utf-8")
    prompt_path.write_text(prompt_text, encoding="utf-8")

    return {
        "detailed_csv": detailed_csv,
        "gpt_csv": gpt_csv,
        "group_csv": group_csv,
        "json_path": json_path,
        "prompt_path": prompt_path,
        "prompt_text": prompt_text,
        "group_row": group_row,
    }


def build_json_data(detailed_row: dict[str, Any], tags: list[str], possible_points: list[str]) -> dict[str, Any]:
    """Build the GPT-friendly JSON payload requested by the research workflow."""

    return {
        "metadata": {
            "datetime": detailed_row["datetime"],
            "word": detailed_row["word"],
            "hiragana": detailed_row["hiragana"],
            "speaker_id": detailed_row["speaker_id"],
            "native_language": detailed_row["native_language"],
            "gender": detailed_row["gender"],
            "native_audio_path": detailed_row["native_audio_path"],
            "non_native_audio_path": detailed_row["non_native_audio_path"],
        },
        "duration": {
            "native_duration": detailed_row["native_duration"],
            "non_native_duration": detailed_row["non_native_duration"],
            "duration_diff": detailed_row["duration_diff"],
            "native_voiced_duration": detailed_row["native_voiced_duration"],
            "non_native_voiced_duration": detailed_row["non_native_voiced_duration"],
            "voiced_duration_diff": detailed_row["voiced_duration_diff"],
        },
        "pitch": {
            "native_mean_f0": detailed_row["native_mean_f0"],
            "non_native_mean_f0": detailed_row["non_native_mean_f0"],
            "mean_f0_diff": detailed_row["mean_f0_diff"],
            "native_max_f0": detailed_row["native_max_f0"],
            "non_native_max_f0": detailed_row["non_native_max_f0"],
            "max_f0_diff": detailed_row["max_f0_diff"],
            "native_min_f0": detailed_row["native_min_f0"],
            "non_native_min_f0": detailed_row["non_native_min_f0"],
            "min_f0_diff": detailed_row["min_f0_diff"],
            "pitch_curve_distance": detailed_row["pitch_curve_distance"],
        },
        "intensity": {
            "native_mean_intensity": detailed_row["native_mean_intensity"],
            "non_native_mean_intensity": detailed_row["non_native_mean_intensity"],
            "mean_intensity_diff": detailed_row["mean_intensity_diff"],
            "intensity_curve_distance": detailed_row["intensity_curve_distance"],
        },
        "mfcc": {
            "mfcc_mean_distance": detailed_row["mfcc_mean_distance"],
            "mfcc_dtw_distance": detailed_row["mfcc_dtw_distance"],
        },
        "spectrogram": {
            "spectrogram_distance": detailed_row["spectrogram_distance"],
        },
        "score": {
            "overall_score": detailed_row["overall_score"],
            "grade": detailed_row["grade"],
        },
        "feedback": {
            "beginner_feedback": detailed_row["beginner_feedback"],
            "research_comment": detailed_row["research_comment"],
            "possible_problem_points": possible_points,
            "problem_tags": tags,
        },
    }


def build_gpt_dataset_row(detailed_row: dict[str, Any], tags: list[str]) -> dict[str, Any]:
    """Build one text-rich row for GPT batch analysis."""

    return {
        "word": detailed_row["word"],
        "hiragana": detailed_row["hiragana"],
        "speaker_id": detailed_row["speaker_id"],
        "native_language": detailed_row["native_language"],
        "gender": detailed_row["gender"],
        "duration_summary": duration_summary(detailed_row),
        "pitch_summary": pitch_summary(detailed_row, tags),
        "intensity_summary": intensity_summary(detailed_row, tags),
        "mfcc_summary": mfcc_summary(detailed_row, tags),
        "spectrogram_summary": spectrogram_summary(detailed_row, tags),
        "overall_summary": overall_summary(detailed_row),
        "beginner_feedback": detailed_row["beginner_feedback"],
        "research_comment": detailed_row["research_comment"],
        "problem_tags": ", ".join(tags),
    }


def build_problem_tags(metrics: dict[str, Any], scores: dict[str, Any]) -> list[str]:
    """Attach compact tags from acoustic thresholds."""

    tags: list[str] = []
    duration_signed = _finite(metrics.get("active_duration_signed_diff"))
    mean_f0_signed = _signed_diff(metrics.get("learner_mean_f0"), metrics.get("native_mean_f0"))
    pitch_curve = _finite(metrics.get("pitch_curve_diff"))
    intensity_signed = _finite(metrics.get("mean_intensity_diff"))
    intensity_curve = _finite(metrics.get("intensity_curve_diff"))
    mfcc_dtw = _finite(metrics.get("mfcc_dtw_distance"))
    spectrogram_distance = _finite(metrics.get("spectrogram_distance"))
    overall_score = _finite(scores.get("overall_score"))

    native_range = _signed_diff(metrics.get("native_max_f0"), metrics.get("native_min_f0"))
    learner_range = _signed_diff(metrics.get("learner_max_f0"), metrics.get("learner_min_f0"))

    if duration_signed > 0.20:
        tags.append("duration_long")
    elif duration_signed < -0.20:
        tags.append("duration_short")
    if mean_f0_signed > 30:
        tags.append("pitch_high")
    elif mean_f0_signed < -30:
        tags.append("pitch_low")
    if native_range and np.isfinite(native_range) and learner_range < native_range * 0.70:
        tags.append("pitch_flat")
    if pitch_curve > 5.0:
        tags.append("pitch_unstable")
    if intensity_signed < -4.0:
        tags.append("intensity_weak")
    if intensity_curve > 8.0:
        tags.append("intensity_flat")
    if mfcc_dtw > 5.0:
        tags.append("mfcc_large")
    if spectrogram_distance > 12.0:
        tags.append("spectrogram_difference")
    if overall_score >= 90.0 and not tags:
        tags.append("native_like")

    if tags:
        return tags
    if overall_score >= 85.0:
        return ["native_like"]
    return ["needs_review"]


def build_possible_problem_points(tags: list[str]) -> list[str]:
    messages = {
        "duration_long": "ネイティブより発音時間が長く、リズムが遅く聞こえる可能性があります。",
        "duration_short": "ネイティブより発音時間が短く、音が省略されて聞こえる可能性があります。",
        "pitch_high": "平均F0が高く、声の高さがネイティブ基準から離れています。",
        "pitch_low": "平均F0が低く、声の高さがネイティブ基準から離れています。",
        "pitch_flat": "Pitchの上下変化が小さく、アクセントが平坦に聞こえる可能性があります。",
        "pitch_unstable": "Pitch曲線の差が大きく、イントネーションの形が異なる可能性があります。",
        "intensity_weak": "平均Intensityが低く、音量や語頭の強さが弱い可能性があります。",
        "intensity_flat": "Intensity曲線の差が大きく、強弱やリズムが異なる可能性があります。",
        "mfcc_large": "MFCC-DTW距離が大きく、母音・子音を含む音色に差があります。",
        "spectrogram_difference": "スペクトログラム距離が大きく、周波数成分の分布が異なります。",
        "native_like": "全体的にネイティブ音声に近い発音です。",
        "needs_review": "複数の指標を見ながら、発音差の原因を確認する必要があります。",
    }
    return [messages[tag] for tag in tags if tag in messages]


def build_group_comparison_row(detailed_csv: Path, current_row: dict[str, Any]) -> dict[str, Any]:
    """Compare the current result with accumulated saved results."""

    try:
        df = pd.read_csv(detailed_csv, encoding="utf-8-sig")
    except Exception:
        df = pd.DataFrame([current_row])

    df["overall_score"] = pd.to_numeric(df["overall_score"], errors="coerce")
    current_score = _finite(current_row.get("overall_score"))
    same_word = df[df["word"].astype(str) == str(current_row["word"])]["overall_score"].dropna()
    same_language = df[df["native_language"].astype(str) == str(current_row["native_language"])]["overall_score"].dropna()
    all_scores = df["overall_score"].dropna()

    same_word_average = _mean_or_current(same_word, current_score)
    same_language_average = _mean_or_current(same_language, current_score)
    all_average = _mean_or_current(all_scores, current_score)

    return {
        "datetime": current_row["datetime"],
        "word": current_row["word"],
        "hiragana": current_row["hiragana"],
        "speaker_id": current_row["speaker_id"],
        "native_language": current_row["native_language"],
        "overall_score": _round(current_score),
        "same_word_average_score": _round(same_word_average),
        "same_language_average_score": _round(same_language_average),
        "all_non_native_average_score": _round(all_average),
        "speaker_relative_comment": relative_comment(current_score, same_word_average, "同じ単語の平均との差"),
        "language_group_comment": relative_comment(current_score, same_language_average, "同じ母語話者平均との差"),
    }


def build_gpt_prompt_text(
    detailed_row: dict[str, Any],
    gpt_row: dict[str, Any],
    group_row: dict[str, Any] | None,
) -> str:
    group = group_row or {}
    return f"""以下は日本語発音分析サイトで出力された音響分析結果です。
このデータをもとに、ネイティブ音声との差、他の非ネイティブ音声との差、発音上の問題点、改善点、研究発表で使えるコメントを日本語で分析してください。

【基本情報】
単語：{detailed_row['word']}
ひらがな：{detailed_row['hiragana']}
話者ID：{detailed_row['speaker_id']}
母語：{detailed_row['native_language']}
性別：{detailed_row['gender']}

【ネイティブ音声との差】
Duration差：{_signed_text(detailed_row['duration_diff'], '秒')}
有声音Duration差：{_signed_text(detailed_row['voiced_duration_diff'], '秒')}
平均F0差：{_signed_text(detailed_row['mean_f0_diff'], 'Hz')}
最大F0差：{_signed_text(detailed_row['max_f0_diff'], 'Hz')}
最小F0差：{_signed_text(detailed_row['min_f0_diff'], 'Hz')}
Pitch曲線距離：{_fmt(detailed_row['pitch_curve_distance'])}
平均Intensity差：{_signed_text(detailed_row['mean_intensity_diff'], 'dB')}
Intensity曲線距離：{_fmt(detailed_row['intensity_curve_distance'])}
MFCC平均距離：{_fmt(detailed_row['mfcc_mean_distance'])}
MFCC-DTW距離：{_fmt(detailed_row['mfcc_dtw_distance'])}
スペクトログラム距離：{_fmt(detailed_row['spectrogram_distance'])}
総合スコア：{_fmt(detailed_row['overall_score'])}点
評価：{detailed_row['grade']}

【他の非ネイティブ音声との比較】
同じ単語の平均スコア：{_fmt(group.get('same_word_average_score'))}点
同じ母語話者の平均スコア：{_fmt(group.get('same_language_average_score'))}点
全非ネイティブ平均スコア：{_fmt(group.get('all_non_native_average_score'))}点
話者相対コメント：{group.get('speaker_relative_comment', '未保存のため未計算')}
母語グループコメント：{group.get('language_group_comment', '未保存のため未計算')}

【自動サマリー】
{gpt_row['duration_summary']}
{gpt_row['pitch_summary']}
{gpt_row['intensity_summary']}
{gpt_row['mfcc_summary']}
{gpt_row['spectrogram_summary']}
{gpt_row['overall_summary']}

【問題タグ】
{gpt_row['problem_tags']}

【自動フィードバック】
初心者向け：{detailed_row['beginner_feedback']}
研究用コメント：{detailed_row['research_comment']}
"""


def duration_summary(row: dict[str, Any]) -> str:
    diff = _finite(row.get("voiced_duration_diff"))
    if diff > 0.05:
        return f"非ネイティブ音声はネイティブ音声より有声音長が{abs(diff):.2f}秒長い。"
    if diff < -0.05:
        return f"非ネイティブ音声はネイティブ音声より有声音長が{abs(diff):.2f}秒短い。"
    return "非ネイティブ音声とネイティブ音声の有声音長は近い。"


def pitch_summary(row: dict[str, Any], tags: list[str]) -> str:
    diff = _finite(row.get("mean_f0_diff"))
    direction = "高い" if diff > 0 else "低い"
    flat = "Pitch曲線の変化が小さい。" if "pitch_flat" in tags else f"Pitch曲線距離は{_fmt(row.get('pitch_curve_distance'))}。"
    return f"平均F0がネイティブより{abs(diff):.1f}Hz{direction}、{flat}"


def intensity_summary(row: dict[str, Any], tags: list[str]) -> str:
    diff = _finite(row.get("mean_intensity_diff"))
    if "intensity_weak" in tags:
        return f"平均Intensityがネイティブより{abs(diff):.1f}dB低く、音が弱い可能性がある。"
    if "intensity_flat" in tags:
        return f"Intensity曲線距離が{_fmt(row.get('intensity_curve_distance'))}で、音量変化がネイティブと異なる。"
    return f"平均Intensity差は{diff:+.1f}dBで、音量面の差は限定的である。"


def mfcc_summary(row: dict[str, Any], tags: list[str]) -> str:
    if "mfcc_large" in tags:
        return f"MFCC-DTW距離が{_fmt(row.get('mfcc_dtw_distance'))}で、音色に差がある。"
    return f"MFCC-DTW距離は{_fmt(row.get('mfcc_dtw_distance'))}で、音色差は比較的小さい。"


def spectrogram_summary(row: dict[str, Any], tags: list[str]) -> str:
    if "spectrogram_difference" in tags:
        return f"スペクトログラム距離が{_fmt(row.get('spectrogram_distance'))}で、周波数成分に差がある。"
    return f"スペクトログラム距離は{_fmt(row.get('spectrogram_distance'))}である。"


def overall_summary(row: dict[str, Any]) -> str:
    return f"総合スコアは{_fmt(row.get('overall_score'))}点で、評価は「{row.get('grade', '')}」。"


def infer_speaker_id(user_info: dict[str, Any], learner_path: Path | None, learner_label: str) -> str:
    if str(user_info.get("話者ID", "")).strip():
        return str(user_info["話者ID"]).strip()
    text = f"{learner_path or ''} {learner_label}"
    if "S_fixed_wav" in text:
        return "S001"
    if str(user_info.get("名前", "")).strip():
        return sanitize_filename(str(user_info["名前"]).strip())
    return "unknown"


def infer_native_language(user_info: dict[str, Any], learner_path: Path | None) -> str:
    if str(user_info.get("母語", "")).strip():
        return str(user_info["母語"]).strip()
    path_text = str(learner_path or "")
    if "chinese_speakers" in path_text:
        return "Chinese"
    return "未入力"


def infer_gender(user_info: dict[str, Any], learner_path: Path | None) -> str:
    if str(user_info.get("性別", "")).strip() and user_info.get("性別") != "未回答":
        return str(user_info["性別"]).strip()
    path_text = str(learner_path or "")
    if "\\male\\" in path_text or "/male/" in path_text:
        return "男性"
    if "\\female\\" in path_text or "/female/" in path_text:
        return "女性"
    return "未入力"


def build_file_stem(analysis_datetime: str, speaker_id: str, word: str) -> str:
    try:
        dt = datetime.strptime(analysis_datetime, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        dt = datetime.now()
    return f"{dt.strftime('%Y%m%d_%H%M%S')}_{sanitize_filename(speaker_id)}_{sanitize_filename(word)}"


def relative_comment(score: float, average: float, label: str) -> str:
    diff = score - average
    if not np.isfinite(diff):
        return f"{label}はまだ計算できません。"
    if diff >= 5:
        return f"{label}: 平均より{diff:.1f}点高く、比較的ネイティブに近い。"
    if diff <= -5:
        return f"{label}: 平均より{abs(diff):.1f}点低く、この話者に特徴的な差がある可能性があります。"
    return f"{label}: 平均との差は{diff:+.1f}点で、大きな差はありません。"


def _mean_or_current(values: pd.Series, current_score: float) -> float:
    if len(values) == 0:
        return current_score
    return float(values.mean())


def _signed_diff(num: Any, den: Any) -> float:
    return _finite(num) - _finite(den)


def _round(value: Any, digits: int = 4) -> float | None:
    number = _finite(value)
    if not np.isfinite(number):
        return None
    return round(float(number), digits)


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _fmt(value: Any) -> str:
    number = _finite(value)
    if not np.isfinite(number):
        return "未計算"
    return f"{number:.2f}"


def _signed_text(value: Any, unit: str) -> str:
    number = _finite(value)
    if not np.isfinite(number):
        return f"未計算{unit}"
    return f"{number:+.2f}{unit}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value
