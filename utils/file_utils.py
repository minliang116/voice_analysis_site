"""Folder, filename, and CSV helpers for the Streamlit app."""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_WORD_COLUMNS = ["word", "hiragana", "native_audio_path"]

USER_INFO_COLUMNS = ["日時", "話者ID", "名前", "母語", "日本語学習歴", "性別", "年齢"]

ANALYSIS_RESULT_COLUMNS = [
    "日時",
    "名前",
    "母語",
    "日本語学習歴",
    "性別",
    "年齢",
    "選択単語",
    "ひらがな",
    "ネイティブ音声ファイル",
    "学習者音声ファイル",
    "認識結果",
    "正解単語",
    "認識一致",
    "MFCC距離",
    "Pitch差",
    "Duration差",
    "総合評価",
    "フィードバック文",
]


def ensure_directories(base_dir: str | Path) -> None:
    """Create folders and CSV files needed by the app."""

    base = Path(base_dir)
    for relative in [
        "dataset",
        "native_audio/male",
        "native_audio/female",
        "user_audio",
        "results",
        "results/json",
        "results/gpt_prompts",
        "utils",
    ]:
        (base / relative).mkdir(parents=True, exist_ok=True)

    ensure_csv_with_header(base / "results" / "user_info.csv", USER_INFO_COLUMNS)
    ensure_csv_with_header(base / "results" / "analysis_results.csv", ANALYSIS_RESULT_COLUMNS)


def ensure_csv_with_header(csv_path: str | Path, fieldnames: list[str]) -> None:
    """Create a CSV with a header if it does not exist yet."""

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        try:
            existing = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            return
        if list(existing.columns) == fieldnames:
            return
        for column in fieldnames:
            if column not in existing.columns:
                existing[column] = ""
        existing = existing[fieldnames]
        existing.to_csv(path, index=False, encoding="utf-8-sig")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def append_csv_row(csv_path: str | Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    """Append one row to a CSV, keeping a stable column order."""

    path = Path(csv_path)
    ensure_csv_with_header(path, fieldnames)

    safe_row = {column: row.get(column, "") for column in fieldnames}
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(safe_row)


def sanitize_filename(value: str, max_length: int = 60) -> str:
    """Make a filename safe on Windows while keeping Japanese characters."""

    text = str(value).strip()
    text = re.sub(r'[\\/:*?"<>|]', "_", text)
    text = re.sub(r"\s+", "_", text)
    text = text.strip("._")
    if not text:
        text = "unknown"
    return text[:max_length]


def timestamp_for_filename() -> str:
    """Return a compact timestamp for saved audio files."""

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def timestamp_for_csv() -> str:
    """Return a readable timestamp for CSV rows."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_word_list(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate the 212-word CSV."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"212語CSVが見つかりません: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_WORD_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"212語CSVに必要な列がありません: {', '.join(missing)}")

    df = df[REQUIRED_WORD_COLUMNS].fillna("")
    return df


def resolve_site_path(base_dir: str | Path, path_text: str | Path) -> Path:
    """Resolve a path that may be absolute or relative to the app folder."""

    raw = Path(str(path_text))
    if raw.is_absolute():
        return raw
    normalized = str(path_text).replace("/", os.sep)
    return Path(base_dir) / normalized


def save_user_info(base_dir: str | Path, user_info: dict[str, Any]) -> None:
    """Save personal information to results/user_info.csv."""

    row = {"日時": timestamp_for_csv(), **user_info}
    append_csv_row(Path(base_dir) / "results" / "user_info.csv", row, USER_INFO_COLUMNS)


def save_analysis_result(base_dir: str | Path, row: dict[str, Any]) -> None:
    """Save one analysis result to results/analysis_results.csv."""

    append_csv_row(Path(base_dir) / "results" / "analysis_results.csv", row, ANALYSIS_RESULT_COLUMNS)


def save_uploaded_audio_as_wav(
    uploaded_file: Any,
    output_dir: str | Path,
    user_name: str,
    selected_word: str,
) -> Path:
    """Save an uploaded WAV file.

    The stable app uses WAV upload only.  Avoiding MP3/M4A conversion removes
    FFmpeg-related failures and keeps the research demo predictable on Windows.
    """

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    timestamp = timestamp_for_filename()
    safe_name = sanitize_filename(user_name)
    safe_word = sanitize_filename(selected_word)
    wav_path = output / f"{timestamp}_{safe_name}_{safe_word}.wav"

    data = uploaded_file.getvalue()
    source_name = getattr(uploaded_file, "name", "").lower()

    if not source_name.endswith(".wav"):
        raise RuntimeError("現在の安定版ではWAVファイルのみ対応しています。WAV形式でアップロードしてください。")

    wav_path.write_bytes(data)
    return wav_path
