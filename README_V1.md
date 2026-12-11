# bs2 — 11×11・1対1のBattlesnake

AlphaGo Zero系の「方策・価値ネットワーク + MCTS + 自己対戦」を、同時手番のBattlesnake向けに実装したPythonプロジェクトです。

今回の実行結果と同梱モデルの起動・継続学習コマンドは [RESULTS.md](RESULTS.md) にあります。

対象は **11×11、2匹、standardルール、standardマップ、hazardなし**。標準の学習設定は最大体力100、初期長3、餌の最低数1、追加出現率25%です。wrapped / royale / squad / 多人数戦は対象外です。

## 起動

Python 3.11以上と、そのPythonに対応したNumPy・PyTorchが必要です。PowerShellでこのフォルダを開いて実行します。既に依存ライブラリがあればインストール手順は省略できます。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bs2 --help
```

以下では使用するPythonを `python` と表記します。仮想環境を使う場合は `.\.venv\Scripts\python.exe` に置き換えてください。CUDAを使う場合は [PyTorch公式のインストール案内](https://pytorch.org/get-started/locally/) に従って対応するビルドを入れてください。

## 自己対戦で学習

```powershell
python -m bs2 train --output runs/main --iterations 10 --games 16 --simulations 96
```

1反復ごとに、自己対戦16試合 → リプレイバッファから100バッチ学習 → チェックポイント保存を行います。終了時の勝敗を価値の教師、探索の訪問回数分布を方策の教師にします。対戦の各ターンから両者の視点でデータを作り、回転・反転の8種類で拡張します。1反復目からニューラルネットを使い、人間の棋譜や手作りの評価関数による事前学習は行いません。

出力:

| ファイル | 内容 |
|---|---|
| `latest.pt` | 最新モデル・optimizer・乱数状態・再開情報 |
| `iteration_000001.pt` など | 各反復のモデル履歴 |
| `replay_000001.npz` など | 対応する反復時点の学習バッファ |
| `metrics.jsonl` | 損失、試合数、打ち切り数、処理時間 |

学習を再開するには、チェックポイントとその `replay_XXXXXX.npz` を同じフォルダに置きます。`--iterations` は追加する反復数です。

```powershell
python -m bs2 train --output runs/main --resume runs/main/latest.pt --iterations 10
```

再開時はモデル構造・optimizer・学習率・乱数状態をチェックポイントから復元します。試合数、探索回数などの実行条件は今回の引数を使います。CPUで同じ条件なら、中断を挟まない場合と同じモデルになることをテストしています。`--device auto` はCUDAが利用可能ならCUDA、そうでなければCPUです。小さいネットの逐次推論ではGPUが必ず速いとは限りません。

軽い動作確認:

```powershell
python -m bs2 train --output runs/quick --iterations 1 --games 2 --simulations 8 --train-steps 4 --batch-size 16 --channels 16 --blocks 1 --max-turns 120 --device cpu
```

## 強さを評価

```powershell
python -m bs2 evaluate --model runs/main/latest.pt --opponent heuristic --games 20 --simulations 96 --output runs/main/evaluation.json --replay runs/main/replays
```

`--model` と `--opponent` は、チェックポイントのパス、`heuristic`（空間・餌・頭同士の衝突を考慮した手作りの蛇）、`heuristic-search`（その評価関数 + MCTS）、`random`（即死回避マスク内でランダム）から指定できます。過去のモデルとも比較できます。

```powershell
python -m bs2 evaluate --model runs/main/latest.pt --opponent runs/main/iteration_000001.pt --games 20
```

試合数は偶数にし、同じ初期盤面で席を交換します。行動が異なると、その後の餌の配置も分岐します。評価時のモデルは開始時に読み込まれたものに固定されます。学習中に `latest.pt` が更新されても評価対象は変わりません。再現可能な比較には `iteration_XXXXXX.pt` を指定してください。

勝ち・負け・両者死亡の引き分け・ターン制限による打ち切りを分けて記録します。`score_finished` は完了した試合だけの `(勝ち + 引き分け/2) / 完了試合数` で、打ち切りが多い場合には偏りがあるため打ち切り数と併せて見てください。少数試合の結果で強くなったとは判定できません。自動昇格や勝率によるモデル選抜は実装していません。

## Battlesnake HTTPサーバー

```powershell
python -m bs2 serve --model runs/main/latest.pt --port 8000 --simulations 96 --budget-ms 300
```

`GET /`、`POST /start`、`POST /move`、`POST /end` を実装しています。接続先は `http://127.0.0.1:8000`。モデル未指定なら手作り評価関数 + MCTSで動作するため、学習前でも試せます。

`--budget-ms` とゲームのタイムアウトから75msを引いた値の小さい方を探索時間に使います。探索の各シミュレーションの間で期限を確認するため、1回の推論の途中で強制停止するハードリアルタイム保証はありません。混雑時は即死回避マスク内の行動にフォールバックします。複数ゲームの同時処理は同じ推論ロックを共有するため、競技利用時は処理時間を測ってください。

標準ではローカル接続のみです。別ホストから接続する用途では `--host 0.0.0.0` と適切な接続経路が必要です。サイズやルールが対象外ならHTTP 400を返します。

## 探索とモデルの設計

- **入力13チャネル**: 自分と相手それぞれの頭、占有マス、体の順番、尾、体力、長さ、および餌。自分視点で共通のネットを使います。
- **小型Residual CNN**: 標準32チャネル・3ブロック。上下左右の方策と `[-1, 1]` の価値を出します。価値は勝ち=1、負け=-1、引き分け=0に対応する期待効用です。
- **Decoupled PUCT**: それぞれのプレイヤーが自身の行動統計から独立に選び、その後で同時に盤面を進めます。相手の今回の手を見てから応答する木にはしていません。
- **ゼロ和の価値**: 両視点のネット評価を `(v(自分視点) - v(相手視点))/2` にして、探索中は一貫してplayer 0の価値を保持します。交互手番用の「深さごとに符号を反転」はしません。
- **確率的な餌**: 探索専用乱数でサンプルします。実際の対戦の将来乱数は参照しません。確率分岐はサンプル数を訪問数の平方根に比例させるprogressive wideningで近似します。
- **探索結果を教師にする**: 各手の訪問割合と試合結果を保存し、方策の交差エントロピー + 価値の平均二乗誤差で更新します。rootのDirichletノイズは学習時のみです。

これはAlphaZeroの完全な再現やNash均衡を解くアルゴリズムではなく、同時手番向けに改めた実験用の実装です。探索はPython内で逐次実行し、ニューラルネットの推論だけ両者分をまとめています。並列actor、大規模推論バッチ、過去モデルを混ぜた対戦リーグは未実装です。

壁・自己衝突・餓死が確定する行動は探索マスクで除外します。全手が該当する場合は4方向を残します。このマスクは完全なゲーム理論上の合法手集合ではなく、生存を優先する枝刈りです。相手を巻き込んで引き分ける自滅手を除外する場合があります。相手との衝突は同時シミュレーションで判定します。

学習時に `--max-turns` に達した場合、引き分けと決めつけず最終盤面のネット評価で価値ターゲットをbootstrapします。これは学習の近似であり、ログの `truncated` が多ければターン制限を増やしてください。評価時の打ち切りは勝敗と別枠です。

移動・食事・衝突はstandardルールを参照して実装していますが、初期配置の分布は独自です（端付近の8候補から2地点を選び、中心と各蛇付近に餌）。公式マップエンジンとの網羅的な差分検証はまだ行っていません。HTTPで受け取った標準の餌設定は探索に反映しますが、ネットは既定の餌設定で学習します。

参考: [Battlesnake公式ルール](https://docs.battlesnake.com/rules)、[公式standardルール実装](https://github.com/BattlesnakeOfficial/rules/blob/main/standard.go)、[AlphaGo Zeroの説明](https://deepmind.google/blog/alphago-zero-starting-from-scratch/)。

## 検証

```powershell
python -m unittest discover -s tests -v
```

ルールの境界条件、同時衝突、成長後の尾、入力視点、回転反転と行動の整合、探索の価値と訪問数、モデル更新、保存復元、再開時の再現性、HTTPのリクエスト解析と応答をテストします。HTTPテストはソケット制限のある環境でも動くようメモリ上で実行します。実際のTCP接続や公式対戦エンジンでの稼働確認とは別です。

`runs/initial` が同梱されている場合、それは短時間の自己対戦による初期モデルです。完成した強い蛇として扱わず、学習を継続するか、評価コマンドで比較してください。
