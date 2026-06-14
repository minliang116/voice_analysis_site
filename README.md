# 日本語発音学習支援用 音声分析Webサイト

## 1. このサイトの目的

本サイトは、AI音声認識モデルを用いた日本語発音学習支援システムです。

Whisperで研究用日本語単語212語の認識精度が100％に達した後、その発展として、ネイティブ音声と学習者音声の違いを分析するサイトとして作成しています。単に「正しく認識できたか」だけではなく、波形、Pitch/F0、Intensity、MFCC、スペクトログラム、MFCC-DTW距離を用いて、「どのように発音が違うか」を分かりやすく示すことを目的としています。

現在の版では、研究発表で見やすいダッシュボードUIに整理し、ネイティブ基準音声と `S_fixed_wav` の非ネイティブ音声を比較できるようにしています。`S_fixed_wav` に存在しない単語は、WAVファイルをアップロードして同じ分析を行えます。

## 2. セットアップ方法

```bash
cd voice_analysis_site
pip install -r requirements.txt
```

Windows + VSCodeでの動作を想定しています。まずはWAVアップロード方式で安定動作させる構成です。ブラウザ録音機能は後から追加できます。

## 3. 実行方法

```bash
streamlit run app.py
```

画面左側のサイドバーで、単語、話者、Pitch範囲、スペクトログラム周波数上限、表示グラフを選び、「分析開始」を押します。分析はこのボタンを押した時だけ実行されます。

## 4. 212語CSVの形式

CSVファイルは次の場所に置きます。

```text
dataset/word_list_212.csv
```

形式は以下です。

```csv
word,hiragana,native_audio_path
朝日,あさひ,native_audio/male/あさひ.wav
昔,むかし,native_audio/male/むかし.wav
```

`native_audio_path` は `voice_analysis_site` フォルダから見た相対パス、または絶対パスで指定できます。現在の初期CSVでは `native_audio/male/WN1.wav` のようにWN番号の音声を参照します。

## 4.1 非ネイティブ音声CSVの形式

非ネイティブ音声は、単語から自動的に1件選ぶのではなく、以下のCSVで管理します。

```text
dataset/non_native_audio_list.csv
```

形式は以下です。

```csv
word,hiragana,non_native_audio_path,speaker_id,native_language,gender
朝日,あさひ,S_fixed_wav/S001/あさひ.wav,S001,Chinese,male
昔,むかし,S_fixed_wav/S001/むかし.wav,S001,Chinese,male
朝日,あさひ,S_fixed_wav/S002/あさひ.wav,S002,Korean,female
```

画面では、まず212語から単語を選び、その単語に対応する非ネイティブ音声だけを候補として表示します。その後、非ネイティブ話者と音声ファイルをユーザーが選択します。

話者情報は以下で管理します。

```text
dataset/speaker_metadata.csv
```

形式は以下です。

```csv
speaker_id,native_language,gender,level
S001,Chinese,male,intermediate
S002,Korean,female,advanced
```

この構成にしておくことで、中国語話者比較、韓国語話者比較、母語別分析、話者ランキング、母語別誤り傾向の分析を追加しやすくなります。

## 5. Praat風分析方法

分析前に以下の前処理を行います。

* サンプリングレートを22050 Hzに統一
* モノラル化
* 無音トリミング
* 音量正規化
* 前処理済み音声を使って各特徴量を抽出

Pitch/F0は `librosa.pyin` を使って抽出します。男性話者は初期値75〜300 Hz、女性話者は100〜500 Hzです。無声区間はNaNとして扱うため、Pitch線は無声部分で切れて表示されます。

IntensityはRMSEをdBFSに変換して表示します。MFCCは `n_mfcc=13` で抽出し、平均ベクトル距離とDTWで時間ズレを補正したMFCC-DTW距離の両方を計算します。

総合スコアは以下を統合して0〜100点で表示します。

* MFCC-DTW距離
* Pitch曲線差
* Duration差
* Intensity差

評価目安は以下です。

* 90〜100：非常に近い
* 75〜89：かなり近い
* 60〜74：やや違いがある
* 0〜59：大きな違いがある

## 6. グラフの見方

* 波形：音の大きさの時間変化です。ネイティブ音声と非ネイティブ音声を上下に並べ、無音部分と発音開始・終了位置を確認できます。
* スペクトログラム：音の周波数成分です。Praatに近い黒〜白系で表示し、黒く濃い部分ほど音の成分が強いことを示します。
* Pitch/F0：声の高さの変化です。日本語のアクセントやイントネーションの違いを確認できます。
* Intensity：音の強さです。音量の上がり下がりから、発音リズムや強弱を確認できます。
* MFCC：音色の特徴です。母音や子音の違いを数値化して比較します。
* 総合スコア：MFCC-DTW、Pitch、Duration、Intensityを統合した発音の近さです。

各グラフの下には「この図から分かること」を自動表示します。研究発表では、グラフと説明文をセットで提示できます。

## 7. 保存されるファイル

個人情報は以下に保存されます。

```text
results/user_info.csv
```

分析結果は以下に保存されます。

```text
results/analysis_results.csv
```

GPTで後から研究考察を行うための詳細分析結果は以下に保存されます。

```text
results/detailed_analysis_results.csv
```

主な保存内容は、Duration、無音除去後Duration、平均F0、最大F0、最小F0、Pitch曲線距離、平均Intensity、Intensity曲線距離、MFCC平均距離、MFCC-DTW距離、スペクトログラム距離、総合スコア、評価、問題点、初心者向けフィードバック、研究用コメントです。

1回の分析ごとのJSONは以下に保存されます。

```text
results/json/
```

ファイル名は次の形式です。

```text
20260614_000000_S001_あさひ.json
```

複数音声をまとめてGPTで分析しやすいCSVは以下に保存されます。

```text
results/gpt_analysis_dataset.csv
```

このCSVには、数値だけではなく、Duration、Pitch、Intensity、MFCC、スペクトログラム、総合評価の説明文と `problem_tags` が入ります。そのままGPTに読み込ませて、母語別の傾向や発音上の問題点を考察しやすくしています。

保存済みデータ全体から平均との差を計算したグループ比較結果は以下に保存されます。

```text
results/group_comparison_results.csv
```

同じ単語の平均スコア、同じ母語話者の平均スコア、全非ネイティブ平均スコアと比較コメントを保存します。保存データが増えるほど、話者別・母語別の比較に使いやすくなります。

GPTにそのまま貼れるプロンプト文は以下に保存されます。

```text
results/gpt_prompts/
```

分析画面にも「コピー用テキスト」として同じ内容を表示します。

アップロードした学習者音声は以下にWAV形式で保存されます。ファイル名には日時、名前、選択単語が入ります。

```text
user_audio/
```

## 8. フォルダ構成

```text
voice_analysis_site/
│
├─ app.py
├─ requirements.txt
├─ README.md
│
├─ dataset/
│   └─ word_list_212.csv
│
├─ native_audio/
│   ├─ male/
│   └─ female/
│
├─ user_audio/
├─ results/
│
└─ utils/
    ├─ audio_analysis.py
    ├─ audio_preprocess.py
    ├─ praat_style_analysis.py
    ├─ score_utils.py
    ├─ graph_utils.py
    ├─ feedback.py
    ├─ file_utils.py
    └─ ui_components.py
```

新しいPraat風分析では主に以下を使います。

* `utils/audio_preprocess.py`：読み込み、モノラル化、リサンプリング、無音除去、音量正規化
* `utils/praat_style_analysis.py`：Pitch、Intensity、スペクトログラム、MFCC、DTW、グラフ作成
* `utils/score_utils.py`：各距離から0〜100点の総合スコアとフィードバックを作成
* `utils/ui_components.py`：タイトルカード、フィードバックカード、グラフ説明カードなどのUI部品

## 9. よくあるエラーと直し方

### 日本語が文字化けする

Streamlit CloudにはWindowsの `Yu Gothic` や `Meiryo` がないため、`japanize-matplotlib` を使って日本語フォントを設定しています。文字化けする場合は、`requirements.txt` に `japanize-matplotlib` が入っているか確認してください。

### 音声ファイルが見つからない

`dataset/word_list_212.csv` の `native_audio_path` が正しいか確認してください。相対パスは `voice_analysis_site` フォルダから見た位置です。

```text
native_audio/male/WN1.wav
```

### S_fixed_wavに単語がない

`S_fixed_wav` には現在一部の単語だけがあります。存在しない単語では、サイドバーで「WAVアップロード」を選び、非ネイティブ音声をアップロードしてください。

### 録音できない

現在の安定版では、まずWAVアップロード方式を優先しています。ブラウザ録音を追加する場合は、Streamlitのバージョンとブラウザのマイク権限を確認してください。

### CSVが読み込めない

`dataset/word_list_212.csv` に次の列があるか確認してください。

```text
word, hiragana, native_audio_path
```

UTF-8で保存することを推奨します。

### グラフが重複表示される

このアプリでは、分析結果表示用に単一の `st.empty()` 領域を使っています。また、matplotlibのfigureは `st.pyplot(fig)` の後に必ず `plt.close(fig)` しています。もし重複表示される場合は、ブラウザを更新してください。

### Streamlit画面が縦に伸びる

Streamlitはクリックのたびにスクリプト全体を再実行します。このアプリでは `analysis_done` と `analysis_result` を `st.session_state` で管理し、分析ボタンを押した時だけ再分析します。グラフオブジェクトはsession_stateに保存しません。

### どの音声でも100点になる

現在のスコアは単純な認識一致ではなく、MFCC-DTW距離、Pitch曲線差、Duration差、Intensity差から計算します。同じファイルを比較しようとした場合は警告を出して分析を止めます。

### GPT用のJSONやCSVが保存されない

詳細CSV、JSON、GPT分析CSV、グループ比較CSV、GPTプロンプトは、分析後に「analysis_results.csv に保存」ボタンを押した時にまとめて保存されます。分析ボタンを押しただけではファイル保存されません。

### problem_tagsの意味

`problem_tags` は音響指標から自動付与される短いタグです。例として、発音時間が長い場合は `duration_long`、Pitch変化が小さい場合は `pitch_flat`、音色差が大きい場合は `mfcc_large`、全体的に近い場合は `native_like` が付きます。

## 研究発表用の説明文

本システムは、AI音声認識モデルによって日本語単語212語の認識精度が100％に達した後の発展的な取り組みとして作成したものである。単に発話内容を正しく認識するだけでなく、ネイティブ音声と学習者音声を比較し、波形、Pitch、RMSE、MFCC、スペクトログラムなどの音響特徴を可視化することで、発音の違いを分かりやすく提示することを目的としている。

特に、MFCC距離、Pitch差、Duration差を用いることで、音色、声の高さ、発音時間の違いを数値化し、学習者に対して初心者にも理解しやすいフィードバックを提示できるようにした。
