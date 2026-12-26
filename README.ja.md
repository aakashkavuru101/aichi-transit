# aichi-transit

[English](README.md) | [日本語](README.ja.md)

愛知県の公共交通オープンデータ（GTFS-JP 時刻表、GTFS-RT、将来的には xROAD 交通量）を使った
オープンソースの ML + LLM ツールキットです。

[公共交通オープンデータチャレンジ2026](https://challenge2026.odpt.org/ja/outline.html) 向けに開発しています。
コードは Apache-2.0、各データフィードは元のライセンスに従います（[ATTRIBUTION.md](ATTRIBUTION.md) 参照）。

## ベンチマークとデータの可視化

![バイリンガルベンチマークの正答率と実行成功率](docs/assets/benchmark_languages.svg)

![ベンチマーク v1 のカテゴリ別正答率と実行成功率](docs/assets/benchmark_v1_categories.svg)

![アーカイブした愛知の GTFS / GTFS-RT データ](docs/assets/data_archive.svg)

![探索的なモデル A2 の遅延異常ベースライン](docs/assets/a2_validation.svg)

グラフの元データ：[`docs/data/benchmark_summary.json`](docs/data/benchmark_summary.json)、
[`docs/data/archive_stats.json`](docs/data/archive_stats.json)、
[`docs/data/a2_validation.json`](docs/data/a2_validation.json)。
SVG は `uv run python scripts/build_charts.py` で再生成できます。

## 現状（2026-12-24）

| 部分 | 内容 | 状態 |
|---|---|---|
| 静的データ取り込み | GTFSデータリポジトリ32フィード（版管理）+ ODPTセンターの名古屋市SRT → 愛知の33フィード | ✅ 日次 ingest で日進市・知立市の更新を検出済み |
| 型付きレイヤー | 停留所・路線・時刻の型付きビュー、運行カレンダー展開、GTFS-RT protobuf → Parquet | ✅ |
| GTFS-RT コレクター | 知多市・尾張旭市・常滑市 + 名古屋市SRT（33フィード・12エンドポイント）を20秒間隔で gzip 保存 | ✅ **launchd + caffeinate で24時間稼働中**、直近24時間カバー率 ~99% |
| エージェントツール + MCP | 多区間経路検索 `plan_journey` を含む9個の決定的ツール、MCP stdio サーバー、OpenCode Go プロバイダー、ツール呼び出しループ | ✅ |
| ドリフト監視・来歴 | `drift` レポート（静的/RT カバレッジ・警告）、`pin-bench`（ベンチマークをフィード版に固定するマニフェスト） | ✅ |
| ベンチマーク v0 | 128問（日本語64問 + 英語64問の対になるペア、13カテゴリ）、正解はコードで計算、評価ハーネス | ✅ クリーン統合: 正答率 100%、実行成功率 98.4% |
| ベンチマーク v1 | v0 + 多段階・日付・集計 50ペア（合計228問、19カテゴリ） | ✅ 固定スナップショット評価: 正答率 96.9% / 実行成功率 93.9%（日 96.5/93.0、英 97.4/94.7）、新規6カテゴリは正答率100% |
| モデル A2 ベースライン | アーカイブした GTFS-RT からの遅延・運行間隔（bunching）のロバスト z スコア | ✅ 探索的（[検証レポート](reports/a2_validation.md)・[ベースライン](reports/a2_baseline_v0.md)） |
| デモアプリ | FastAPI + MapLibre 地図 + チャット UI + ベンチマーク/A2 結果パネル + `/api/plan` | ✅ 最小構成（Codex による UI 刷新は進行中） |
| モデル A1 予測 | 15〜60分先の交通量予測 | ⏳ xROAD データを6〜8週間蓄積後 |

未統合：名古屋市営バス（BODIK）、xROAD 交通量（規約同意待ち）。ODPT開発者登録とチャレンジ2026エントリーは完了済み（チャレンジ限定データ80件は愛知対象なしのため未使用）。

## クイックスタート（macOS）

```bash
brew install uv git
uv sync
uv run pytest                          # オフラインテスト（105 tests）

# 静的時刻表 → Parquet + data/aichi.duckdb
uv run aichi-transit catalog           # フィード一覧 + ATTRIBUTION.md
uv run aichi-transit ingest            # GTFSデータリポジトリの32フィード
uv run aichi-transit ingest-odpt       # 名古屋市SRT静的GTFS-JP（ODPTセンター、CC BY 4.0）
uv run aichi-transit summary

# GTFS-RT アーカイブ（24時間稼働。Ctrl-C で停止）
uv run aichi-transit collect-rt --once # 1回のみ。--once なしで20〜30秒ループ
uv run aichi-transit extract-rt        # protobuf → 型付き Parquet + aichi_rt.duckdb

# ベンチマーク + エージェント（OpenCode Go + DeepSeek V4.1 Flash 1214）
uv run aichi-transit build-bench       # benchmark/benchmark_v0.jsonl を再生成（128問）
uv run aichi-transit build-bench-v1    # benchmark v1 を再生成（228問）
uv run aichi-transit pin-bench         # v1 を現在のフィード版に固定するマニフェスト
uv run aichi-transit drift             # 静的/RT データのカバレッジとドリフト警告（JSON）
export OPENCODE_API_KEY=...            # .env に置く場合はコミットしない
uv run aichi-transit ask "知多市のあいあいバスで朝倉駅前の停留所は？"
uv run aichi-transit bench --limit 10 --results benchmark/results_smoke.jsonl
uv run aichi-transit bench --dataset benchmark/benchmark_v1.jsonl --limit 10

# モデル A2 ベースライン
uv run aichi-transit delay-anomalies
uv run aichi-transit headway-anomalies

# インターフェース
uv run aichi-transit-demo              # http://127.0.0.1:8000/ 地図 + チャット UI
uv run aichi-transit-mcp               # MCP stdio サーバー（エージェントツール）
```

直接クエリする：

```bash
duckdb data/aichi.duckdb "SELECT feed_key, count(*) FROM stops_current GROUP BY 1"
```

## エージェントツール（Model B）

すべてのツールは読み取り専用の DuckDB ビューを参照し、CLI・MCP サーバー・ベンチマークで共有されます：
`list_feeds`、`search_stops`、`list_routes`、`departures_at_stop`、`find_trips`、`trip_stops`、
`feed_diff`、`query_sql`（読み取り専用の SELECT/WITH/DESCRIBE/SHOW、200行上限、ファイル/ネットワーク関数は禁止。
アーカイブした RT は `rt_db` としてアタッチ）、`plan_journey`（徒歩乗換を含む静的マルチ区間経路検索、
最大乗換2回、24時以降の GTFS 時刻対応。`POST /api/plan` でも公開）。
ツールのフィード引数は正規の `feed_key` または完全一致の公開者名・サービス名を受け付けます。

- `src/aichi_transit/agent/tools.py` — ツール実装と JSON スキーマ
- `src/aichi_transit/agent/mcp_server.py` — MCP サーバー（`aichi-transit-mcp`）
- `src/aichi_transit/agent/llm.py` — プロバイダー非依存のインターフェース。主実装は `OpenCodeGoProvider`
  - OpenCode Go Chat Completions エンドポイント：`https://opencode.ai/inference/go/openai/v1`
  - モデル：`deepseek-v4.1-flash`（DeepSeek V4.1 Flash 1214）。`AICHI_OPENCODE_MODEL` または `--model` で変更可
  - 認証：`OPENCODE_API_KEY`（Go 契約のある OpenCode Console キー。`.env` から読み込み、`OPENCODE_GO_API_KEY` も可）。
    会話ごとに安定した `x-opencode-session` ヘッダーとプロジェクトの `User-Agent` を送信
  - レート制限：リクエスト間隔（`AICHI_LLM_REQUEST_INTERVAL_SEC`、既定 1.0 秒）、HTTP 429/5xx と
    トランスポートタイムアウト時に `Retry-After`/指数バックオフで再試行（`AICHI_LLM_MAX_RETRIES` 既定 3、
    `AICHI_LLM_BACKOFF_BASE_SEC` 既定 2.0）、タイムアウト `AICHI_LLM_TIMEOUT_SEC` 既定 180 秒、
    出力上限 `AICHI_LLM_MAX_TOKENS` 既定 2048
- `src/aichi_transit/agent/loop.py` — 小さなツール呼び出しループ

## ベンチマーク

方法・カテゴリ別結果・失敗分析・マニフェスト固定は [benchmark/README.md](benchmark/README.md) を参照してください。
正解はすべて DuckDB からコードで計算しており、手書きや LLM 生成ではありません。
`bench` は日本語・英語別に正答率（accuracy）と実行成功率（execution-success rate）を報告します。

| ベンチマーク | 問題数 | 正答率 | 実行成功率 |
|---|---:|---:|---:|
| v0（クリーン統合） | 128（日英64ペア、13カテゴリ） | **100.0%** | **98.4%** |
| v1 固定評価 run 1 | 228（日英114ペア、19カテゴリ） | **96.9%**（日 96.5 / 英 97.4） | **93.9%**（日 93.0 / 英 94.7） |

v1 の新規6カテゴリはすべて正答率100%でした。v1 の不正解7問はすべて `max_turns_exceeded` で、
計算結果の誤りではありません。固定評価の結果は `benchmark/results_v1_run1.*` に保存し、
`benchmark/benchmark_v1.manifest.json` で静的フィードのバージョンを固定しています。

## モデル A2（異常検知・探索的。検証済みの知見ではありません）

- **データの癖:** 愛知の RT フィード3件は予測絶対時刻の `arrival_time` / `departure_time` を配信しますが、
  明示的な遅延フィールドや `start_date` はありません。尾張旭市は `stop_id` を省略します。
  遅延は予測時刻 − 静的時刻表の予定時刻として算出し、JST の運行日を静的秒数から推定します
  （`24:00` 以降の GTFS 時刻に対応）。停留所・路線 ID は静的ビューから補完します。
- **ベースライン:** フィード・停留所・時間帯（JST）ごとの中央値/MAD のロバスト z スコアを、遅延と
  連続到着の運行間隔に適用。閾値 3.5、グループ n < 5 はフィード全体にフォールバック、
  MAD=0 は標準偏差→1秒にフォールバック。`fit_robust_baseline` / `apply_robust_baseline` で
  学習統計とスコアリングを分離し、厳密な時系列ローリング検証を行います。
- **検証:** `reports/a2_validation.md` — 12月19〜23日の運行日に対するローリング検証（学習2日以上）：
  838 / 15,170 フラグ = 5.52%（Wilson 95% CI 5.17–5.90%）。日別フラグ率は 2.5–10.1% と不安定で、
  小規模フィード・正解ラベルなし。アラートは 41,844 スナップショットを重複除去すると知多市の
  定期告知2件のみで、弱ラベルとしての precision/recall はまだ意味を持ちません。
- **正解ラベルは未整備:** 監査済みラベルやより良い弱ラベルが得られるまで、異常統計は探索的として扱います。

## データレイアウト

```
data/raw/<org>__<feed>/<sha12>.zip                          # 未加工ダウンロード（内容ハッシュで重複排除）
data/parquet/<table>/feed_key=<key>/version=<sha12>/        # GTFS ファイルごとのテーブル
data/aichi.duckdb                                           # ビュー: <table>, <table>_current, *_typed
data/raw_rt/<feed_key>/<kind>/<YYYY-MM-DD>/<ts>.pb.gz       # GTFS-RT 生スナップショット
data/parquet_rt/<rt_table>/feed_key=.../capture_date=.../   # 型付き RT テーブル
data/aichi_rt.duckdb                                        # ビュー: rt_trip_updates, rt_stop_time_updates,
                                                            #        rt_vehicle_positions, rt_alerts
benchmark/benchmark_v0.jsonl                                # 生成済みバイリンガルベンチマーク（128問）
benchmark/benchmark_v1.jsonl                                # v1 ベンチマーク（228問）
benchmark/benchmark_v1.manifest.json                        # v1 のフィード版/バージョン/ハッシュを固定
reports/                                                    # A2 ベースライン・検証レポート
docs/assets/                                                # ベンチマーク・データの SVG グラフ
docs/data/                                                  # グラフ用の元データ（JSON）
scripts/build_charts.py                                     # docs/assets/*.svg を再生成
```

静的な生カラムはすべてテキストのまま保持します。型付きビューが時刻（`25:10:00` → `90600` 秒）、
緯度経度、運行日を変換します。GTFS ファイルは UTF-8（BOM 許容）でデコードし、CP932 にフォールバックします。
常滑市フィードの非 GTFS ファイル `result.txt` はスキップします。

## データソースとライセンス

- 時刻表 + GTFS-RT：[GTFS Data Repository](https://gtfs-data.jp/)（AIGID と日本バス情報協会）。
  ライセンスはフィードごとに異なります（[ATTRIBUTION.md](ATTRIBUTION.md) 参照）。
- 名古屋市 SRT 静的 GTFS-JP + GTFS-RT：[ODPT センター / CKAN](https://ckan.odpt.org/dataset)
  （公開エンドポイント、CC BY 4.0）。チャレンジ限定データ（80件・愛知対象なし）は再配布しません。
- 未統合：名古屋市営バス（BODIK）、xROAD 交通量（JARTIC）。

秘密情報は `.env` に置いてください。`data/` と `.env` は Git 管理外です。

## ライセンス

コード：Apache-2.0。データはそれぞれ元のライセンスに従います。
