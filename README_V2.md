# bs2 v2 — 11×11・1対1のBattlesnake

学習済みの方策・価値CNN、同時手番の行列ゲームMCTS、短い戦術探索を組み合わせた蛇です。測定結果は [BENCHMARKS.md](BENCHMARKS.md) を参照してください。対象は **11×11 / 2匹 / standardルール・standardマップ / hazardなし** です。

## 同梱モデルで起動

Python 3.11以上と対応するNumPy・PyTorchが必要です。既に依存ライブラリがあればインストールは省略できます。

```powershell
python -m pip install -r requirements.txt
python -m bs2 serve --model runs/strong/best.pt
```

接続先は `http://127.0.0.1:8000`。`GET /`、`POST /start`、`POST /move`、`POST /end` に対応します。既定値は**戦術深さ2・MCTS 16回・探索予算300ms**。モデル未指定でも手作りの戦略評価と探索で動作します。

重い設定の例は `--tactical-depth 3 --simulations 64`。探索量を増やせば必ず勝率が上がるとは限りません。

## 評価

```powershell
python -m bs2 evaluate --model runs/strong/best.pt --opponent heuristic --games 40 --seed 20261204 --device cpu --workers 4 --output runs/check.json
python -m bs2 evaluate --model runs/strong/best.pt --opponent heuristic-search --opponent-simulations 96 --games 20 --device cpu --workers 4
```

同じ初期盤面で席を入れ替えるので試合数は偶数です。環境と各プレイヤーの乱数を分離し、試合ごとにリセットします。モデルは評価開始時にコピーして固定し、SHA-256をレポートに残します。並列評価はCPU専用です。`--replay runs/replays` でJSON盤面履歴も保存します。

相手は `heuristic`、`heuristic-search`（v1の手作り評価 + Decoupled PUCT）、`random`、`tactical`（ネットなしのv2探索）、チェックポイントのパスから選べます。`--engine legacy` は古い探索、`--engine policy` は探索なしのネット単体です。`--opponent-engine` も指定できます。

勝ち・負け・両者死亡の引き分け・ターン上限の打ち切りを分けます。`score_finished` は完了試合だけのスコアなので、打ち切り数と併せて見てください。

## 継続学習

```powershell
python -m bs2 improve --output runs/strong --resume runs/strong/latest.pt --rounds 4 --games 32 --steps 600 --batch-size 128 --workers 4 --simulations 8 --max-turns 400 --device cpu
```

`latest.pt` は最終学習時点、`best.pt` は共通の開発用評価で選んだモデルです。追加学習しても `best.pt` は自動更新しません。評価して良いモデルを採用してください。再開にはチェックポイントに対応する `replay_XXXXXX.npz` も必要です。

新規学習では初回に戦術探索を教師にした96試合、その後に学習モデルを使った対戦を行います。自己対戦・基準蛇・ランダム蛇を混ぜ、探索の方策と終局の勝敗から学習します。ターン制限に達した試合は最終盤面の戦略評価でbootstrapし、`truncated` に記録します。回転・反転の8種類でデータを拡張します。

```powershell
python -m bs2 improve --output runs/new --rounds 4 --bootstrap-games 96 --games 32 --steps 600 --workers 4
```

v1の重みから引き継ぐには `--init runs/main/latest.pt` を指定します。重みを読み、出力ヘッドのReLUをSiLUへ明示的に移行して新しいoptimizerで学習します。`--resume` はv2 improve形式の完全な再開です。v1の従来の `train --resume` も残しています。

CPU actorは別プロセスで動作し、Windowsのspawn方式もテストしています。`--device auto` は学習側のCUDAを自動判定しますが、今回CUDAでの検証は行っていません。CPU再現性が必要な場合は `--device cpu` と条件を固定してください。

## 修正と設計

- **出力ヘッドの学習停止を修正**: v1では1〜2チャネルに圧縮した直後のReLUが全てゼロになり、出力が盤面に依存しなくなるケースを再現しました。新モデルはSiLUを使い、負の入力でも勾配が通るテストを追加しました。古いモデルの通常ロードは当時の動作を維持します。
- **戦術初期化**: 各行動の組合せを実際に進めて衝突を調べ、短い先読みでMCTSの価値を初期化します。確実に生き残る手がある場合、相手の行動次第で即死する手をrootで除外します。この制約は生存優先で、自滅して相手を巻き込む手を除く場合があります。
- **行列ゲームの方策**: 訪問数のargmaxをそのまま出さず、行動の組合せをゼロ和の行列ゲームとして解き、必要なら混合方策からサンプルします。支持集合列挙で解けない退化ケースは有限回のfictitious playで近似します。
- **領域評価**: bitboardによる到達距離、長さを考慮した領域、閉じ込め、体力と餌への経路を評価します。尾の移動と同時衝突はシミュレーターで判定します。
- **席と乱数**: 必ず自分をplayer 0に並べ替えて判断します。ラベルを交換した同じ盤面・乱数で同じ行動になるテストがあります。有限試合で席別勝率が完全に一致する保証ではありません。
- **推論キャッシュ**: 同じ局面の方策・価値を重複計算しません。

## 位置づけと限界

v2は**手作り戦略評価を併用するハイブリッド**であり、純粋なAlphaZero再現ではありません。13チャネルの盤面から4方向の方策と期待効用を学習し、MCTSのpriorとleaf評価に使います。既定のleaf評価は戦略評価80%・ネット評価20%。ネット単体と探索付きの蛇を混同しないでください。

rootの戦術探索は標準2ターン先で、内部は保守的なmaximin評価です。戦術bootstrapでは将来の新しい餌を確実なものと仮定せず、MCTSでは実際の餌設定から確率的にサンプルします。実環境の将来乱数は参照しません。最適方策・均衡への収束の保証はありません。

初期配置分布は独自です（端付近の8候補から2地点、中心と各蛇の近くに餌）。公式マップ初期化との同一性や、公式実装との網羅的な差分検証はしていません。HTTPの標準の餌設定は探索に反映しますが、ネットの学習は既定設定です。

探索はtimeoutから75msを引いた値と `--budget-ms` の小さい方を使います。戦術初期化・1回の推論の途中では強制停止しないため、ハードリアルタイム保証はありません。同時リクエストは推論ロックを共有します。

## テスト

```powershell
python -m unittest discover -s tests -v
```

ルール、尾の成長、同時衝突、視点と回転、勾配、旧形式互換、行列ゲーム、確率探索、再開、別プロセス、実際のローカルHTTP接続を検証します。公式対戦サーバーでの稼働確認とは別です。

旧版の仕様と初期記録は [README_V1.md](README_V1.md)、[RESULTS.md](RESULTS.md) に残しています。
