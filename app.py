from __future__ import annotations

import hashlib
import importlib
import re
import unicodedata
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    import japanize_matplotlib  # noqa: F401
except ImportError:
    japanize_matplotlib = None

import utils.praat_style_analysis as praat_style_analysis_module
from utils.export_utils import build_export_bundle, save_extended_analysis_outputs
from utils.file_utils import (
    ANALYSIS_RESULT_COLUMNS,
    ensure_directories,
    load_word_list,
    resolve_site_path,
    save_analysis_result,
    save_user_info,
    timestamp_for_csv,
)
from utils.ui_components import (
    apply_dashboard_style,
    feedback_card,
    graph_explanation_card,
    title_card,
)


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
WORD_LIST_PATH = BASE_DIR / "dataset" / "word_list_212.csv"
NON_NATIVE_AUDIO_LIST_PATH = BASE_DIR / "dataset" / "non_native_audio_list.csv"
SPEAKER_METADATA_PATH = BASE_DIR / "dataset" / "speaker_metadata.csv"
S_FIXED_WAV_DIR = (
    PROJECT_ROOT
    / "professor_audio"
    / "non_native_audio"
    / "chinese_speakers"
    / "male"
    / "S_fixed_wav"
)
FEMALE_NATIVE_DIR = PROJECT_ROOT / "professor_audio" / "native_audio" / "female" / "SP950"

TARGET_SR = 22050
GRAPH_OPTIONS = [
    "波形",
    "スペクトログラム",
    "Pitch/F0",
    "Intensity",
    "MFCCヒートマップ",
    "MFCC平均",
    "総合スコア",
]
GRAPH_EXPLANATIONS = {
    "波形": "波形は音の大きさの時間変化を表します。ネイティブ音声と非ネイティブ音声の山の位置や長さが近いほど、発音リズムが近いと考えられます。",
    "スペクトログラム": "スペクトログラムは音の周波数成分を表します。黒く濃い部分は音の成分が強い部分です。ネイティブ音声と形が近いほど、音色や発音の特徴が近いと考えられます。",
    "Pitch/F0": "Pitchは声の高さを表します。日本語ではアクセントやイントネーションに関係します。ネイティブ音声と線の上下の動きが近いほど、自然な発音に近いと考えられます。",
    "Intensity": "Intensityは音の強さを表します。音量の上がり下がりがネイティブ音声と近いほど、発音のリズムや強弱が近いと考えられます。",
    "MFCCヒートマップ": "MFCCは音色の特徴を数値化したものです。母音や子音の違いを分析する際に使われます。時間ごとの係数パターンが近いほど、発音の音色が近いと考えられます。",
    "MFCC平均": "MFCC平均ベクトルは音声全体の音色傾向を比較します。線の形が近く、MFCC距離が小さいほど、ネイティブ音声に近い音色で発音できていると考えられます。",
    "総合スコア": "総合スコアはMFCC-DTW距離、Pitch曲線差、Duration差、Intensity差を統合した0〜100点の指標です。点数だけでなく、各項目の内訳も合わせて確認します。",
}


st.set_page_config(
    page_title="日本語発音学習支援 音声分析ダッシュボード",
    page_icon="声",
    layout="wide",
)

plt.rcParams["axes.unicode_minus"] = False


def init_session_state() -> None:
    """Streamlitの再実行に備えて、必要な状態を一箇所で初期化する。"""

    defaults: dict[str, Any] = {
        "user_info": {},
        "selected_word_key": "",
        "uploaded_audio_hash": "",
        "uploaded_learner_path": "",
        "analysis_done": False,
        "analysis_result": None,
        "analysis_time": "",
        "analysis_saved": False,
        "extended_export_paths": None,
        "current_analysis_key": "",
        "recognition_result": "",
        "status_message": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_analysis_state() -> None:
    """分析結果だけを消す。単語やアップロード済み音声は残す。"""

    st.session_state.analysis_done = False
    st.session_state.analysis_result = None
    st.session_state.analysis_time = ""
    st.session_state.analysis_saved = False
    st.session_state.extended_export_paths = None


def clear_audio_and_analysis_state() -> None:
    """単語変更時は、古い学習者音声と分析結果を同時に消す。"""

    st.session_state.uploaded_audio_hash = ""
    st.session_state.uploaded_learner_path = ""
    st.session_state.recognition_result = ""
    clear_analysis_state()


@st.cache_data(show_spinner=False)
def cached_word_list(csv_path: str, modified_time: float) -> pd.DataFrame:
    """212語CSVをキャッシュして読み込む。更新時刻が変われば再読込する。"""

    _ = modified_time
    return load_word_list(csv_path)


@st.cache_data(show_spinner=False)
def cached_csv(csv_path: str, modified_time: float) -> pd.DataFrame:
    """Small CSV loader for speaker metadata and non-native audio catalog."""

    _ = modified_time
    return pd.read_csv(csv_path, encoding="utf-8-sig").fillna("")


def main() -> None:
    ensure_directories(BASE_DIR)
    init_session_state()
    apply_dashboard_style()

    title_card(
        "日本語発音学習支援 音声分析ダッシュボード",
        "Whisperで212語の認識精度が100％に到達した後の発展として、ネイティブ音声と非ネイティブ音声の違いをPraat風に可視化します。",
    )

    if st.session_state.status_message:
        st.warning(st.session_state.status_message)
        st.session_state.status_message = ""

    words_df = load_words_or_stop()
    speaker_df = load_speaker_metadata_or_stop()
    non_native_df = load_non_native_audio_catalog_or_stop()
    sidebar = render_sidebar(words_df, speaker_df, non_native_df)

    selected_word = sidebar["selected_word"]
    selected_non_native_audio = sidebar["non_native_audio"]
    native_path, native_label = resolve_native_audio(selected_word, sidebar["native_speaker"])
    learner_path, learner_label = render_main_cards(
        selected_word=selected_word,
        native_path=native_path,
        native_label=native_label,
        non_native_audio=selected_non_native_audio,
        fmin=sidebar["fmin"],
        fmax=sidebar["fmax"],
    )

    update_analysis_key(
        selected_word=selected_word,
        native_path=native_path,
        learner_path=learner_path,
        fmin=sidebar["fmin"],
        fmax=sidebar["fmax"],
        max_frequency=sidebar["max_frequency"],
    )

    if sidebar["analysis_clicked"]:
        run_analysis(
            selected_word=selected_word,
            native_path=native_path,
            learner_path=learner_path,
            fmin=sidebar["fmin"],
            fmax=sidebar["fmax"],
            max_frequency=sidebar["max_frequency"],
        )

    result_area = st.empty()
    render_analysis_result_area(
        result_area=result_area,
        selected_word=selected_word,
        native_path=native_path,
        native_label=native_label,
        learner_path=learner_path,
        learner_label=learner_label,
        non_native_audio=selected_non_native_audio,
        graph_selection=sidebar["graph_selection"],
    )


def load_words_or_stop() -> pd.DataFrame:
    """212語CSVを安全に読み込む。壊れている場合はアプリ全体を落とさず説明する。"""

    if not WORD_LIST_PATH.exists():
        st.error(f"212語CSVが見つかりません: {WORD_LIST_PATH}")
        st.stop()

    try:
        df = cached_word_list(str(WORD_LIST_PATH), WORD_LIST_PATH.stat().st_mtime)
    except Exception as exc:
        st.error("212語CSVを読み込めません。`word, hiragana, native_audio_path` の3列を確認してください。")
        st.exception(exc)
        st.stop()

    required = {"word", "hiragana", "native_audio_path"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"212語CSVの必須列が不足しています: {', '.join(sorted(missing))}")
        st.stop()
    if df.empty:
        st.error("212語CSVに単語が入っていません。")
        st.stop()

    missing_audio_count = sum(
        not resolve_site_path(BASE_DIR, path_text).exists()
        for path_text in df["native_audio_path"].fillna("")
    )
    if missing_audio_count:
        st.sidebar.warning(f"CSV内のネイティブ音声パスで、{missing_audio_count}件が見つかりません。")

    return df


def load_speaker_metadata_or_stop() -> pd.DataFrame:
    """Load speaker metadata for future language-level comparison."""

    required = {"speaker_id", "native_language", "gender", "level"}
    if not SPEAKER_METADATA_PATH.exists():
        st.error(f"話者メタデータCSVが見つかりません: {SPEAKER_METADATA_PATH}")
        st.stop()
    try:
        df = cached_csv(str(SPEAKER_METADATA_PATH), SPEAKER_METADATA_PATH.stat().st_mtime)
    except Exception as exc:
        st.error("speaker_metadata.csv を読み込めません。")
        st.exception(exc)
        st.stop()
    missing = required - set(df.columns)
    if missing:
        st.error(f"speaker_metadata.csv の必須列が不足しています: {', '.join(sorted(missing))}")
        st.stop()
    return df


def load_non_native_audio_catalog_or_stop() -> pd.DataFrame:
    """Load non-native audio catalog and validate required columns."""

    required = {"word", "hiragana", "non_native_audio_path", "speaker_id", "native_language", "gender"}
    if not NON_NATIVE_AUDIO_LIST_PATH.exists():
        st.error(f"非ネイティブ音声リストCSVが見つかりません: {NON_NATIVE_AUDIO_LIST_PATH}")
        st.stop()
    try:
        df = cached_csv(str(NON_NATIVE_AUDIO_LIST_PATH), NON_NATIVE_AUDIO_LIST_PATH.stat().st_mtime)
    except Exception as exc:
        st.error("non_native_audio_list.csv を読み込めません。")
        st.exception(exc)
        st.stop()
    missing = required - set(df.columns)
    if missing:
        st.error(f"non_native_audio_list.csv の必須列が不足しています: {', '.join(sorted(missing))}")
        st.stop()
    return df


def render_sidebar(words_df: pd.DataFrame, speaker_df: pd.DataFrame, non_native_df: pd.DataFrame) -> dict[str, Any]:
    """サイドバーに、単語選択・話者設定・分析開始・グラフ選択をまとめる。"""

    with st.sidebar:
        st.header("分析設定")
        st.caption(f"212語CSV: {len(words_df)}語 / 非ネイティブ音声: {len(non_native_df)}件")

        search = st.text_input("単語検索", placeholder="例: あさひ / WN1ではなく単語名で検索")
        filtered = filter_words(words_df, search)
        if filtered.empty:
            st.warning("検索に一致する単語がありません。全単語を表示します。")
            filtered = words_df.copy()

        labels = {
            f"{idx + 1:03d}. {row['word']}（{row['hiragana']}）": int(idx)
            for idx, row in filtered.iterrows()
        }
        selected_label = st.selectbox("単語選択", list(labels.keys()))
        selected_row = words_df.loc[labels[selected_label]]
        selected_word = {
            "index": int(labels[selected_label]),
            "word": str(selected_row["word"]),
            "hiragana": str(selected_row["hiragana"]),
            "native_audio_path": str(selected_row["native_audio_path"]),
        }

        selected_key = build_selected_word_key(selected_word)
        if st.session_state.selected_word_key != selected_key:
            st.session_state.selected_word_key = selected_key
            clear_audio_and_analysis_state()
            st.session_state.recognition_result = selected_word["word"]

        native_speaker = st.selectbox(
            "話者選択（ネイティブ）",
            ["男性 SP104（CSV基準音声）", "女性 SP950（同じWN番号）"],
        )

        word_audio_df = filter_non_native_audio_by_word(non_native_df, selected_word)
        selected_non_native_audio = render_non_native_audio_selectors(word_audio_df, speaker_df)

        pitch_profile = st.radio(
            "Pitch範囲",
            ["男性 75〜300 Hz", "女性 100〜500 Hz", "カスタム"],
            horizontal=False,
        )
        if pitch_profile == "男性 75〜300 Hz":
            fmin, fmax = 75.0, 300.0
        elif pitch_profile == "女性 100〜500 Hz":
            fmin, fmax = 100.0, 500.0
        else:
            fmin = float(st.number_input("fmin（Hz）", min_value=50, max_value=300, value=75, step=5))
            fmax = float(st.number_input("fmax（Hz）", min_value=150, max_value=700, value=300, step=10))
            if fmax <= fmin:
                st.warning("fmaxはfminより大きくしてください。")
                fmax = fmin + 50.0

        max_frequency = float(
            st.slider("スペクトログラム周波数上限（Hz）", min_value=2000, max_value=10000, value=5000, step=500)
        )
        st.caption(
            "表示する周波数の上限です。一般的な日本語発音分析では、"
            "男性は5000Hz、女性は6000〜8000Hz程度がよく使われます。"
        )
        with st.expander("周波数上限とは？"):
            st.write("周波数とは、音の高さや細かさを表す値で、単位はHzです。")
            st.write("スペクトログラムは、音に含まれる周波数成分が時間とともにどう変化するかを示す図です。")
            st.write("周波数上限を変えると、図に表示する音の成分の範囲を調整できます。")
            st.write("母音の大まかな特徴は低〜中周波に出やすく、子音、とくに摩擦音や破擦音の分析では高周波成分も重要です。")
        graph_selection = st.multiselect("表示するグラフ", GRAPH_OPTIONS, default=GRAPH_OPTIONS)
        analysis_clicked = stretch_button("分析開始", button_type="primary")

    return {
        "selected_word": selected_word,
        "native_speaker": native_speaker,
        "non_native_audio": selected_non_native_audio,
        "fmin": fmin,
        "fmax": fmax,
        "max_frequency": max_frequency,
        "graph_selection": graph_selection,
        "analysis_clicked": analysis_clicked,
    }


def filter_words(words_df: pd.DataFrame, search: str) -> pd.DataFrame:
    """単語・ひらがなを対象に部分一致検索する。"""

    query = search.strip()
    if not query:
        return words_df.copy()
    mask = (
        words_df["word"].astype(str).str.contains(query, case=False, na=False)
        | words_df["hiragana"].astype(str).str.contains(query, case=False, na=False)
    )
    return words_df[mask].copy()


def filter_non_native_audio_by_word(df: pd.DataFrame, selected_word: dict[str, Any]) -> pd.DataFrame:
    """After word selection, keep only non-native recordings of the same word."""

    target_keys = {
        normalize_audio_label(selected_word["word"]),
        normalize_audio_label(selected_word["hiragana"]),
    }
    word_keys = df["word"].astype(str).map(normalize_audio_label)
    hiragana_keys = df["hiragana"].astype(str).map(normalize_audio_label)
    filtered = df[word_keys.isin(target_keys) | hiragana_keys.isin(target_keys)].copy()
    return filtered.reset_index(drop=True)


def render_non_native_audio_selectors(word_audio_df: pd.DataFrame, speaker_df: pd.DataFrame) -> dict[str, Any] | None:
    """Render non-native speaker and audio selectors in the sidebar."""

    st.subheader("比較する非ネイティブ音声")
    if word_audio_df.empty:
        st.warning("選択単語に対応する非ネイティブ音声が non_native_audio_list.csv にありません。")
        return None

    speaker_options: dict[str, str] = {}
    for speaker_id in sorted(word_audio_df["speaker_id"].astype(str).unique()):
        meta = speaker_metadata_for(speaker_df, word_audio_df, speaker_id)
        speaker_options[f"{speaker_id}（{meta['native_language']}）"] = speaker_id

    speaker_label = st.selectbox("非ネイティブ話者", list(speaker_options.keys()))
    speaker_id = speaker_options[speaker_label]
    speaker_audio_df = word_audio_df[word_audio_df["speaker_id"].astype(str) == speaker_id].reset_index(drop=True)

    audio_options: dict[str, int] = {}
    for index, row in speaker_audio_df.iterrows():
        path = resolve_non_native_audio_path(row["non_native_audio_path"])
        audio_options[path.name] = int(index)

    audio_label = st.selectbox("非ネイティブ音声", list(audio_options.keys()))
    selected = speaker_audio_df.loc[audio_options[audio_label]].to_dict()
    selected.update(speaker_metadata_for(speaker_df, word_audio_df, str(selected["speaker_id"])))
    return selected


def speaker_metadata_for(speaker_df: pd.DataFrame, audio_df: pd.DataFrame, speaker_id: str) -> dict[str, str]:
    """Return speaker metadata, falling back to the audio catalog row."""

    meta_rows = speaker_df[speaker_df["speaker_id"].astype(str) == speaker_id]
    if not meta_rows.empty:
        row = meta_rows.iloc[0]
        return {
            "speaker_id": str(row.get("speaker_id", speaker_id)),
            "native_language": str(row.get("native_language", "")),
            "gender": str(row.get("gender", "")),
            "level": str(row.get("level", "")),
        }

    audio_rows = audio_df[audio_df["speaker_id"].astype(str) == speaker_id]
    if not audio_rows.empty:
        row = audio_rows.iloc[0]
        return {
            "speaker_id": speaker_id,
            "native_language": str(row.get("native_language", "")),
            "gender": str(row.get("gender", "")),
            "level": "",
        }
    return {"speaker_id": speaker_id, "native_language": "未入力", "gender": "未入力", "level": ""}


def render_main_cards(
    *,
    selected_word: dict[str, Any],
    native_path: Path,
    native_label: str,
    non_native_audio: dict[str, Any] | None,
    fmin: float,
    fmax: float,
) -> tuple[Path | None, str]:
    """メイン画面のカード類を表示し、現在使う非ネイティブ音声パスを返す。"""

    render_research_purpose()
    render_user_info_card()

    learner_path, learner_label = resolve_learner_audio(
        non_native_audio=non_native_audio,
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        render_selected_word_card(selected_word, native_path, native_label, learner_path, learner_label, non_native_audio, fmin, fmax)
    with col2:
        render_audio_playback_card(native_path, learner_path)

    return learner_path, learner_label


def render_research_purpose() -> None:
    """研究目的を短く表示する。長くしすぎると操作部分が下がるため要点に絞る。"""

    with st.container(border=True):
        st.subheader("研究目的")
        st.write(
            "本サイトは、AI音声認識モデルで日本語212語の認識精度が100％に達した後、"
            "次の段階として発音そのものの違いを分析する研究用Webサイトです。"
        )
        st.write(
            "ネイティブ音声と非ネイティブ音声を比較し、波形、スペクトログラム、Pitch/F0、Intensity、MFCC、DTW距離を使って、発音の違いを可視化します。"
        )


def render_user_info_card() -> None:
    """個人情報をCSVへ保存するカード。分析自体は未入力でも可能にする。"""

    with st.expander("個人情報入力（CSV保存）", expanded=False):
        current = st.session_state.user_info
        with st.form("user_info_form", clear_on_submit=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                speaker_id = st.text_input("話者ID", value=current.get("話者ID", ""), placeholder="例: S001")
                name = st.text_input("名前", value=current.get("名前", ""))
                native_language = st.text_input("母語", value=current.get("母語", ""))
            with col2:
                learning_history = st.text_input("日本語学習歴", value=current.get("日本語学習歴", ""))
                gender_options = ["未回答", "男性", "女性", "その他"]
                gender_value = current.get("性別", "未回答")
                gender_index = gender_options.index(gender_value) if gender_value in gender_options else 0
                gender = st.selectbox("性別", gender_options, index=gender_index)
            with col3:
                age = st.number_input("年齢", min_value=0, max_value=120, value=int(current.get("年齢", 0) or 0), step=1)
            submitted = st.form_submit_button("個人情報を保存")

        if submitted:
            user_info = {
                "話者ID": speaker_id.strip(),
                "名前": name.strip(),
                "母語": native_language.strip(),
                "日本語学習歴": learning_history.strip(),
                "性別": gender,
                "年齢": int(age),
            }
            st.session_state.user_info = user_info
            try:
                save_user_info(BASE_DIR, user_info)
                st.success("results/user_info.csv に保存しました。")
            except Exception as exc:
                st.error("個人情報CSVの保存中にエラーが発生しました。")
                st.exception(exc)


def resolve_native_audio(selected_word: dict[str, Any], native_speaker: str) -> tuple[Path, str]:
    """選択されたネイティブ話者の音声パスを作る。"""

    csv_path = resolve_site_path(BASE_DIR, selected_word["native_audio_path"])
    if native_speaker.startswith("女性"):
        path = FEMALE_NATIVE_DIR / csv_path.name
        return path, f"女性 SP950 / {path.name}"
    return csv_path, f"男性 SP104 / {csv_path.name}"


def resolve_learner_audio(
    *,
    non_native_audio: dict[str, Any] | None,
) -> tuple[Path | None, str]:
    """Resolve the user-selected non-native audio row."""

    if non_native_audio is None:
        return None, "未選択"
    path = resolve_non_native_audio_path(non_native_audio["non_native_audio_path"])
    return path, path.name


def render_selected_word_card(
    selected_word: dict[str, Any],
    native_path: Path,
    native_label: str,
    learner_path: Path | None,
    learner_label: str,
    non_native_audio: dict[str, Any] | None,
    fmin: float,
    fmax: float,
) -> None:
    """選択中の単語と音声ファイルを表示するカード。"""

    with st.container(border=True):
        st.subheader("選択中の単語")
        c1, c2 = st.columns(2)
        c1.metric("単語", selected_word["word"])
        c2.metric("ひらがな", selected_word["hiragana"])
        st.write(f"ネイティブ音声: `{native_label}`")
        st.caption(short_path(native_path))
        if not native_path.exists():
            st.warning("ネイティブ音声ファイルが見つかりません。CSVまたは話者設定を確認してください。")

        st.write("比較する非ネイティブ音声")
        if learner_path is not None:
            speaker_id, native_language, gender = non_native_display_info(non_native_audio, learner_path)
            preview = non_native_audio_preview(learner_path, fmin, fmax)
            st.write(f"ファイル名: `{learner_path.name}`")
            st.write(f"話者ID: `{speaker_id}`")
            st.write(f"母語: `{native_language}`")
            st.write(f"性別: `{gender}`")
            st.write(f"Duration: `{format_float(preview.get('duration'), ' 秒')}`")
            st.write(f"平均F0: `{format_float(preview.get('mean_f0'), ' Hz')}`")
            if not learner_path.exists():
                st.warning("非ネイティブ音声ファイルが見つかりません。")


def render_audio_playback_card(native_path: Path, learner_path: Path | None) -> None:
    """ネイティブ音声と非ネイティブ音声をbytesで再生する。Windowsパスの問題を避ける。"""

    with st.container(border=True):
        st.subheader("音声再生")
        st.write("ネイティブ音声")
        render_audio_file(native_path)
        st.write("比較する非ネイティブ音声")
        if learner_path is None:
            st.info("非ネイティブ音声がまだ選択されていません。")
        else:
            render_audio_file(learner_path)


def update_analysis_key(
    *,
    selected_word: dict[str, Any],
    native_path: Path,
    learner_path: Path | None,
    fmin: float,
    fmax: float,
    max_frequency: float,
) -> None:
    """分析条件が変わったら、古い結果を表示し続けないように消す。"""

    key = "|".join(
        [
            build_selected_word_key(selected_word),
            str(native_path),
            str(learner_path) if learner_path else "",
            f"{fmin:.1f}",
            f"{fmax:.1f}",
            f"{max_frequency:.1f}",
            str(TARGET_SR),
        ]
    )
    if st.session_state.current_analysis_key != key:
        st.session_state.current_analysis_key = key
        clear_analysis_state()


def run_analysis(
    *,
    selected_word: dict[str, Any],
    native_path: Path,
    learner_path: Path | None,
    fmin: float,
    fmax: float,
    max_frequency: float,
) -> None:
    """サイドバーの分析開始ボタンが押された時だけ実行する。"""

    if learner_path is None:
        st.warning("非ネイティブ音声が選択されていないため、分析できません。")
        return
    if not native_path.exists():
        st.warning("ネイティブ音声ファイルが見つかりません。パスを確認してください。")
        return
    if not learner_path.exists():
        st.warning("非ネイティブ音声ファイルが見つかりません。パスを確認してください。")
        return
    if files_have_same_hash(native_path, learner_path):
        st.warning("ネイティブ音声と非ネイティブ音声が同じファイルです。別の音声を選んでください。")
        return

    with st.spinner("Praat風の前処理・Pitch・Intensity・MFCC-DTWを計算しています..."):
        try:
            global praat_style_analysis_module
            praat_style_analysis_module = importlib.reload(praat_style_analysis_module)
            result = praat_style_analysis_module.analyze_pair(
                native_path,
                learner_path,
                target_sr=TARGET_SR,
                fmin=fmin,
                fmax=fmax,
                max_frequency=max_frequency,
            )
        except Exception as exc:
            st.error("音声分析中にエラーが発生しました。")
            st.exception(exc)
            return

    result["metadata"] = {
        "word": selected_word["word"],
        "hiragana": selected_word["hiragana"],
        "native_path": str(native_path),
        "learner_path": str(learner_path),
    }
    st.session_state.analysis_result = result
    st.session_state.analysis_time = timestamp_for_csv()
    st.session_state.analysis_done = True
    st.session_state.analysis_saved = False
    st.success("分析が完了しました。")


def render_analysis_result_area(
    *,
    result_area: Any,
    selected_word: dict[str, Any],
    native_path: Path,
    native_label: str,
    learner_path: Path | None,
    learner_label: str,
    non_native_audio: dict[str, Any] | None,
    graph_selection: list[str],
) -> None:
    """分析結果を単一の固定プレースホルダーへ表示する。"""

    if not st.session_state.analysis_done or st.session_state.analysis_result is None:
        result_area.info("サイドバーの「分析開始」を押すと、ここに分析結果が表示されます。")
        return

    with result_area.container():
        result = st.session_state.analysis_result
        export_bundle = build_export_bundle(
            result=result,
            selected_word=selected_word,
            native_path=native_path,
            learner_path=learner_path,
            learner_label=learner_label,
            user_info=export_user_info_for_non_native(non_native_audio, learner_path),
            analysis_datetime=st.session_state.analysis_time or timestamp_for_csv(),
        )
        render_result_summary_cards(result)
        feedback_card(result["beginner_feedback"], result["research_comments"])
        render_detailed_analysis_cards(result)
        render_gpt_output_card(export_bundle)
        render_detail_tables(result)
        render_graphs(result, graph_selection)
        render_save_result_section(
            result=result,
            selected_word=selected_word,
            native_path=native_path,
            native_label=native_label,
            learner_path=learner_path,
            learner_label=learner_label,
            export_bundle=export_bundle,
        )


def render_result_summary_cards(result: dict[str, Any]) -> None:
    """主要な分析値をメトリクスカードで表示する。"""

    metrics = result["metrics"]
    scores = result["scores"]
    st.subheader("分析結果")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MFCC-DTW距離", format_float(metrics.get("mfcc_dtw_distance")))
    col2.metric("Pitch曲線差", format_float(metrics.get("pitch_curve_diff"), " st"))
    col3.metric("Duration差", format_float(metrics.get("active_duration_diff"), " 秒"))
    col4.metric("総合評価", scores["grade"], f"{scores['overall_score']:.1f} / 100")

    score = float(scores["overall_score"])
    st.progress(int(np.clip(round(score), 0, 100)), text=f"総合スコア: {score:.1f} / 100")


def render_detailed_analysis_cards(result: dict[str, Any]) -> None:
    """GPT分析の前提になる詳細指標を、研究発表で見やすいカードに分けて表示する。"""

    metrics = result["metrics"]
    st.subheader("詳細分析カード")

    row1 = st.columns(3)
    with row1[0]:
        with st.container(border=True):
            st.markdown("#### Duration詳細")
            st.write(f"元音声Duration差: {format_signed(metrics.get('learner_original_duration'), metrics.get('native_original_duration'), ' 秒')}")
            st.write(f"有声音Duration差: {format_float(metrics.get('active_duration_signed_diff'), ' 秒')}")
            st.write(f"Duration比: {format_float(metrics.get('active_duration_ratio'))}")
    with row1[1]:
        with st.container(border=True):
            st.markdown("#### Pitch詳細")
            st.write(f"平均F0差: {format_signed(metrics.get('learner_mean_f0'), metrics.get('native_mean_f0'), ' Hz')}")
            st.write(f"最大F0差: {format_signed(metrics.get('learner_max_f0'), metrics.get('native_max_f0'), ' Hz')}")
            st.write(f"最小F0差: {format_signed(metrics.get('learner_min_f0'), metrics.get('native_min_f0'), ' Hz')}")
            st.write(f"Pitch曲線距離: {format_float(metrics.get('pitch_curve_diff'))}")
    with row1[2]:
        with st.container(border=True):
            st.markdown("#### Intensity詳細")
            st.write(f"平均Intensity差: {format_float(metrics.get('mean_intensity_diff'), ' dB')}")
            st.write(f"ネイティブ平均: {format_float(metrics.get('native_mean_intensity'), ' dB')}")
            st.write(f"非ネイティブ平均: {format_float(metrics.get('learner_mean_intensity'), ' dB')}")
            st.write(f"Intensity曲線距離: {format_float(metrics.get('intensity_curve_diff'))}")

    row2 = st.columns(2)
    with row2[0]:
        with st.container(border=True):
            st.markdown("#### MFCC詳細")
            st.write(f"MFCC平均距離: {format_float(metrics.get('mfcc_mean_distance'))}")
            st.write(f"MFCC-DTW距離: {format_float(metrics.get('mfcc_dtw_distance'))}")
            st.caption("DTW距離は、発音時間のズレを補正して音色差を比較する指標です。")
    with row2[1]:
        with st.container(border=True):
            st.markdown("#### スペクトログラム詳細")
            st.write(f"スペクトログラム距離: {format_float(metrics.get('spectrogram_distance'))}")
            st.caption("dBスペクトログラムを固定サイズにそろえ、周波数成分の分布差を平均絶対差で示します。")


def render_gpt_output_card(export_bundle: dict[str, Any]) -> None:
    """GPTへ貼り付けるための要約テキストと保存ファイル情報を表示する。"""

    with st.container(border=True):
        st.subheader("GPT分析用出力")
        tags = ", ".join(export_bundle["problem_tags"])
        st.write(f"問題タグ: `{tags}`")
        st.text_area(
            "コピー用テキスト",
            value=export_bundle["prompt_text"],
            height=360,
            help="このテキストをGPTに貼り付けると、研究考察用の追加分析を依頼できます。",
        )

        paths = st.session_state.get("extended_export_paths")
        if paths:
            st.success("詳細分析データは保存済みです。")
            st.write(f"JSON: `{Path(paths['json_path']).name}`")
            st.write(f"詳細CSV: `{Path(paths['detailed_csv']).name}`")
            st.write(f"GPT分析CSV: `{Path(paths['gpt_csv']).name}`")
            st.write(f"GPTプロンプト: `{Path(paths['prompt_path']).name}`")
        else:
            st.info("保存ボタンを押すと、JSON、詳細CSV、GPT分析CSV、GPTプロンプトが作成されます。")


def render_detail_tables(result: dict[str, Any]) -> None:
    """Duration、F0、Intensity、MFCCの詳細値を研究発表用に表で出す。"""

    metrics = result["metrics"]
    rows = [
        ["元音声Duration（ネイティブ）", format_float(metrics.get("native_original_duration"), " 秒")],
        ["元音声Duration（非ネイティブ）", format_float(metrics.get("learner_original_duration"), " 秒")],
        ["無音除去後Duration（ネイティブ）", format_float(metrics.get("native_active_duration"), " 秒")],
        ["無音除去後Duration（非ネイティブ）", format_float(metrics.get("learner_active_duration"), " 秒")],
        ["Duration比（非ネイティブ/ネイティブ）", format_float(metrics.get("active_duration_ratio"))],
        ["平均F0差", format_float(metrics.get("mean_f0_diff"), " Hz")],
        ["Pitch曲線差", format_float(metrics.get("pitch_curve_diff"), " semitone")],
        ["Intensity曲線差", format_float(metrics.get("intensity_curve_diff"), " dB")],
        ["MFCC平均距離", format_float(metrics.get("mfcc_mean_distance"))],
        ["MFCC-DTW距離", format_float(metrics.get("mfcc_dtw_distance"))],
    ]
    dataframe_stretch(pd.DataFrame(rows, columns=["項目", "値"]))

    f0_rows = [
        ["ネイティブ", format_float(metrics.get("native_mean_f0"), " Hz"), format_float(metrics.get("native_min_f0"), " Hz"), format_float(metrics.get("native_max_f0"), " Hz")],
        ["非ネイティブ", format_float(metrics.get("learner_mean_f0"), " Hz"), format_float(metrics.get("learner_min_f0"), " Hz"), format_float(metrics.get("learner_max_f0"), " Hz")],
    ]
    st.caption("Pitch/F0統計")
    dataframe_stretch(pd.DataFrame(f0_rows, columns=["音声", "平均F0", "最小F0", "最大F0"]))


def render_graphs(result: dict[str, Any], graph_selection: list[str]) -> None:
    """選択されたグラフだけを描画し、描画後は必ずfigureを閉じる。"""

    if not graph_selection:
        st.info("サイドバーで表示するグラフを選択してください。")
        return

    plotters = {
        "波形": praat_style_analysis_module.plot_waveform_praat,
        "スペクトログラム": praat_style_analysis_module.plot_spectrogram_praat,
        "Pitch/F0": praat_style_analysis_module.plot_pitch_praat,
        "Intensity": praat_style_analysis_module.plot_intensity_praat,
        "MFCCヒートマップ": praat_style_analysis_module.plot_mfcc_heatmap,
        "MFCC平均": praat_style_analysis_module.plot_mfcc_mean,
        "総合スコア": praat_style_analysis_module.plot_score_breakdown,
    }

    st.subheader("Praat風グラフ")
    for graph_name in graph_selection:
        fig = None
        with st.container(border=True):
            st.markdown(f"#### {graph_name}")
            try:
                fig = plotters[graph_name](result)
                st.pyplot(fig, clear_figure=True)
                graph_explanation_card("この図から分かること", GRAPH_EXPLANATIONS[graph_name])
            except Exception as exc:
                st.error(f"{graph_name} の描画中にエラーが発生しました。")
                st.exception(exc)
            finally:
                if fig is not None:
                    plt.close(fig)


def render_save_result_section(
    *,
    result: dict[str, Any],
    selected_word: dict[str, Any],
    native_path: Path,
    native_label: str,
    learner_path: Path | None,
    learner_label: str,
    export_bundle: dict[str, Any],
) -> None:
    """analysis_results.csvへの保存欄。保存ボタンを押した時だけ追記する。"""

    with st.container(border=True):
        st.subheader("結果保存")
        recognition_result = st.text_input(
            "認識結果",
            value=st.session_state.recognition_result or selected_word["word"],
            help="Whisperの認識結果を記録する欄です。研究では既に100％一致している前提のため、発音分析の結果とは分けて保存します。",
        )
        st.session_state.recognition_result = recognition_result

        row = build_analysis_result_row(
            result=result,
            selected_word=selected_word,
            native_path=native_path,
            native_label=native_label,
            learner_path=learner_path,
            learner_label=learner_label,
            recognition_result=recognition_result,
        )
        preview = pd.DataFrame([{column: row.get(column, "") for column in ANALYSIS_RESULT_COLUMNS}])
        dataframe_stretch(preview)

        if st.session_state.analysis_saved:
            st.success("この分析結果は保存済みです。")
            return

        if st.button("analysis_results.csv に保存", type="primary"):
            try:
                save_analysis_result(BASE_DIR, row)
                export_paths = save_extended_analysis_outputs(BASE_DIR, export_bundle)
            except Exception as exc:
                st.error("分析結果CSVの保存中にエラーが発生しました。")
                st.exception(exc)
                return
            st.session_state.analysis_saved = True
            st.session_state.extended_export_paths = {
                key: str(value)
                for key, value in export_paths.items()
                if key.endswith("_path") or key.endswith("_csv")
            }
            st.success("通常CSV、詳細CSV、JSON、GPT分析CSV、グループ比較CSV、GPTプロンプトを保存しました。")


def build_analysis_result_row(
    *,
    result: dict[str, Any],
    selected_word: dict[str, Any],
    native_path: Path,
    native_label: str,
    learner_path: Path | None,
    learner_label: str,
    recognition_result: str,
) -> dict[str, Any]:
    """CSVへ保存する1行を作る。"""

    user = st.session_state.user_info
    metrics = result["metrics"]
    scores = result["scores"]
    correct_word = selected_word["word"]
    recognition_matches = normalize_text(recognition_result) in {
        normalize_text(selected_word["word"]),
        normalize_text(selected_word["hiragana"]),
    }

    feedback_text = " / ".join(result.get("beginner_feedback", []))
    return {
        "日時": st.session_state.analysis_time or timestamp_for_csv(),
        "名前": user.get("名前", ""),
        "母語": user.get("母語", ""),
        "日本語学習歴": user.get("日本語学習歴", ""),
        "性別": user.get("性別", ""),
        "年齢": user.get("年齢", ""),
        "選択単語": selected_word["word"],
        "ひらがな": selected_word["hiragana"],
        "ネイティブ音声ファイル": f"{native_label} | {native_path}",
        "学習者音声ファイル": f"{learner_label} | {learner_path or ''}",
        "認識結果": recognition_result,
        "正解単語": correct_word,
        "認識一致": "True" if recognition_matches else "False",
        "MFCC距離": format_float(metrics.get("mfcc_dtw_distance")),
        "Pitch差": format_float(metrics.get("pitch_curve_diff")),
        "Duration差": format_float(metrics.get("active_duration_diff")),
        "総合評価": f"{scores['grade']}（{scores['overall_score']:.1f}/100）",
        "フィードバック文": feedback_text,
    }


def normalize_audio_label(text: str) -> str:
    """濁点の合成違い、（ソ）などの話者記号、空白を取り除いて比較する。"""

    normalized = unicodedata.normalize("NFC", str(text))
    normalized = re.sub(r"\.wav$", "", normalized, flags=re.IGNORECASE)
    normalized = normalized.replace("（ソ）", "").replace("(ソ)", "")
    normalized = re.sub(r"\s+", "", normalized)
    return normalized


def resolve_non_native_audio_path(path_text: str | Path) -> Path:
    """Resolve catalog paths from app-relative, project-relative, or absolute paths."""

    raw = Path(str(path_text))
    candidates = [raw] if raw.is_absolute() else [
        BASE_DIR / raw,
        PROJECT_ROOT / raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    target_key = normalize_audio_label(raw.stem)
    search_dirs = [candidate.parent for candidate in candidates] + [S_FIXED_WAV_DIR]
    for directory in search_dirs:
        if not directory.exists():
            continue
        for wav_path in directory.glob("*.wav"):
            if normalize_audio_label(wav_path.stem) == target_key:
                return wav_path
    return candidates[0]


def build_selected_word_key(selected_word: dict[str, Any]) -> str:
    return f"{selected_word['index']}|{selected_word['word']}|{selected_word['hiragana']}|{selected_word['native_audio_path']}"


def render_audio_file(path: Path) -> None:
    """st.audioへファイルパスではなくbytesを渡し、Windowsパス由来の再生失敗を避ける。"""

    if not path.exists():
        st.warning("音声ファイルが見つかりません。")
        return
    try:
        st.audio(path.read_bytes(), format="audio/wav")
    except Exception as exc:
        st.error("音声の読み込み中にエラーが発生しました。")
        st.exception(exc)


def files_have_same_hash(path_a: Path, path_b: Path) -> bool:
    """ネイティブ音声を誤って非ネイティブ音声として比較する事故を防ぐ。"""

    if path_a.resolve() == path_b.resolve():
        return True
    return file_sha256(path_a) == file_sha256(path_b)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    """認識一致判定用に、空白と句読点の違いを吸収する。"""

    return (
        unicodedata.normalize("NFC", str(text))
        .strip()
        .replace(" ", "")
        .replace("　", "")
        .replace("、", "")
        .replace("。", "")
    )


def short_path(path: Path) -> str:
    """画面表示用に、可能ならプロジェクト相対パスへ短縮する。"""

    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(path)


def non_native_display_info(non_native_audio: dict[str, Any] | None, path: Path) -> tuple[str, str, str]:
    """UI表示用に、選択された非ネイティブ音声の話者情報を返す。"""

    user = st.session_state.user_info
    speaker_id = str((non_native_audio or {}).get("speaker_id", "")).strip() or str(user.get("話者ID", "")).strip()
    native_language = str((non_native_audio or {}).get("native_language", "")).strip() or str(user.get("母語", "")).strip()
    gender = str((non_native_audio or {}).get("gender", "")).strip() or str(user.get("性別", "")).strip()
    path_text = str(path)

    if not speaker_id:
        speaker_id = "S001" if "S_fixed_wav" in path_text else "unknown"
    if not native_language:
        native_language = "Chinese" if "chinese_speakers" in path_text else "未入力"
    if not gender or gender == "未回答":
        gender = "male" if "\\male\\" in path_text or "/male/" in path_text else "未入力"
    return speaker_id, native_language, gender


def export_user_info_for_non_native(non_native_audio: dict[str, Any] | None, path: Path | None) -> dict[str, Any]:
    """Merge selected speaker metadata into export user_info."""

    user_info = dict(st.session_state.user_info)
    if non_native_audio:
        user_info["話者ID"] = str(non_native_audio.get("speaker_id", "")).strip() or user_info.get("話者ID", "")
        user_info["母語"] = str(non_native_audio.get("native_language", "")).strip() or user_info.get("母語", "")
        user_info["性別"] = str(non_native_audio.get("gender", "")).strip() or user_info.get("性別", "")
    elif path:
        speaker_id, native_language, gender = non_native_display_info(None, path)
        user_info["話者ID"] = speaker_id
        user_info["母語"] = native_language
        user_info["性別"] = gender
    return user_info


@st.cache_data(show_spinner=False)
def cached_non_native_preview(path_text: str, fmin: float, fmax: float, modified_time: float) -> dict[str, float]:
    """Calculate a light preview for the selected non-native audio."""

    _ = modified_time
    audio = praat_style_analysis_module.preprocess_audio(path_text, target_sr=TARGET_SR)
    _, f0 = praat_style_analysis_module.extract_pitch(audio, fmin=fmin, fmax=fmax)
    stats = praat_style_analysis_module.f0_statistics(f0)
    return {
        "duration": audio.original_duration,
        "voiced_duration": audio.active_duration,
        "mean_f0": stats["mean"],
    }


def non_native_audio_preview(path: Path, fmin: float, fmax: float) -> dict[str, float]:
    """Return duration and mean F0 for the selected comparison audio."""

    if not path.exists():
        return {"duration": float("nan"), "voiced_duration": float("nan"), "mean_f0": float("nan")}
    try:
        return cached_non_native_preview(str(path), float(fmin), float(fmax), path.stat().st_mtime)
    except Exception:
        return {"duration": float("nan"), "voiced_duration": float("nan"), "mean_f0": float("nan")}


def format_float(value: Any, suffix: str = "") -> str:
    """NaNや未計算値でアプリを落とさず、表では「未抽出」と表示する。"""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return "未抽出"
    if not np.isfinite(number):
        return "未抽出"
    return f"{number:.3f}{suffix}"


def format_signed(learner_value: Any, native_value: Any, suffix: str = "") -> str:
    """非ネイティブ音声からネイティブ音声を引いた差分を符号付きで表示する。"""

    try:
        diff = float(learner_value) - float(native_value)
    except (TypeError, ValueError):
        return "未抽出"
    if not np.isfinite(diff):
        return "未抽出"
    return f"{diff:+.3f}{suffix}"


def stretch_button(label: str, button_type: str = "secondary") -> bool:
    """Streamlitの新旧バージョン差を吸収して横幅いっぱいのボタンを出す。"""

    try:
        return st.button(label, type=button_type, width="stretch")
    except TypeError:
        return st.button(label, type=button_type, use_container_width=True)


def dataframe_stretch(data: pd.DataFrame) -> None:
    """Streamlitの新旧バージョン差を吸収して横幅いっぱいの表を出す。"""

    try:
        st.dataframe(data, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(data, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
