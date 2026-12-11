# V4追加学習の試行結果（2026-12-11）

追加学習144試合、候補選択用84試合、別seedでの確認64試合を実施した。今回の採用基準を満たす候補は得られず、推奨モデルの更新は見送った。

重み平均候補が別seedの32試合で18勝14敗（56.25%）だったが、ペア単位bootstrapの参考95%区間は40.55–71.88%で、改善を確認するには不確かさが大きい。

この実験ブランチには学習設定の改善、再現用スクリプト、評価記録を保存する。新しい候補の重みは推奨版に追加していない。作成したチェックポイントとリプレイは実行元の `experiments/v4_20261211/bs2/runs/v4/` に保存した。

## 比較結果

| 試行 | 試合 | 勝 | 負 | 分 | 打切 | スコア | 探索回数 | seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [development_000001.json](experiments/v4_20261211/reports/development_000001.json) | 12 | 3 | 8 | 1 | 0 | 0.2917 | 16 | 1100000 |
| [development_000002.json](experiments/v4_20261211/reports/development_000002.json) | 12 | 5 | 7 | 0 | 0 | 0.4167 | 16 | 1100000 |
| [development_000003.json](experiments/v4_20261211/reports/development_000003.json) | 12 | 7 | 5 | 0 | 0 | 0.5833 | 16 | 1100000 |
| [development_anchored_025.json](experiments/v4_20261211/reports/development_anchored_025.json) | 12 | 6 | 4 | 2 | 0 | 0.5833 | 16 | 1100000 |
| [development_balanced.json](experiments/v4_20261211/reports/development_balanced.json) | 12 | 2 | 9 | 1 | 0 | 0.2083 | 16 | 2000000 |
| [development_matched_000001.json](experiments/v4_20261211/reports/development_matched_000001.json) | 12 | 5 | 6 | 1 | 0 | 0.4583 | 16 | 1700000 |
| [development_matched_000002.json](experiments/v4_20261211/reports/development_matched_000002.json) | 12 | 5 | 6 | 1 | 0 | 0.4583 | 16 | 1700000 |
| [holdout_anchored_vs_v3.json](experiments/v4_20261211/reports/holdout_anchored_vs_v3.json) | 32 | 18 | 14 | 0 | 0 | 0.5625 | 48 | 1400000 |
| [holdout_vs_v3.json](experiments/v4_20261211/reports/holdout_vs_v3.json) | 32 | 15 | 16 | 1 | 0 | 0.4844 | 48 | 1200000 |

全て同じ固定V3モデルとの比較。両者の探索深さ・探索回数・ニューラル価値比率は同一。初期盤面を共有して両席で対戦し、物理席に結びつく乱数系列を使った。候補選択用と確認用のseed群は分離した。

複数候補・複数seed群を試した探索的な結果であり、区間は記述的な目安。逐次検定や候補全体に対する有意性を保証するものではなく、外部の強豪蛇に勝てることも示していない。

## 学習条件

- 元のleague条件: 16試合×3反復、400更新、学習率0.0001。
- 元モデル75%＋最後の学習モデル25%の重み平均も比較。
- 相手の探索条件を揃えた条件: 32試合×2反復、300更新、学習率0.00005、双方探索深さ3・探索8回。
- 上記に両席均等化を加えた条件: 32試合×1反復。

採用条件は確認用スコア62.5%以上、ペアbootstrapの下限50%超、打切なし、heuristic相手のスコア90%以上。確認用の基準に届かなかったため、heuristicの最終回帰確認には進まなかった。重み平均候補の追加確認は初回スコア62.5%以上のときだけと事前に決め、56.25%だったため実行していない。

## 学習コードの変更

`league --frozen-depth` と `--frozen-simulations` で固定相手の探索条件を指定できるようにした。既定値は従来と同じ。
従来は相手種別の4試合周期とseedの偶奇が重なり、固定相手との対戦が候補席0に偏っていた。`--balanced-seats` を指定すると相手種別ごとに両席へ均等に配分する。指定時の試合数は8の倍数が必要。推論エンジンとゲームの移動ルールは変更していない。

63テスト通過。従来の既定条件と明示的な同条件が同じエピソードになること、席1指定時に候補自身の視点を学習記録に使うことも検証した。

## HTTP確認

重み平均候補は到達可能な90局面の推論と16回のHTTP moveで正常動作した。平均271.3ms、p95 309.7ms、最大309.9ms、500ms超過なし。探索の300ms予算はソフト上限。Windowsで評価workerを動かしながらのlocalhost測定であり、専用機・実大会の遅延保証ではない。

## 再現用の準備

既存のV3データを入力としてコピーする。記録済み結果は `experiments/v4_20261211/reports/` に、再実行時の出力は `runs/v4/` に分離した。

```powershell
New-Item -ItemType Directory -Force runs/v4
Copy-Item runs/league/iteration_000003.pt runs/v4/frozen_v3.pt
Copy-Item runs/league/replay_000003.npz runs/v4/bootstrap_replay.npz
```

各 `tools/v4_*.py` と保存したprotocol JSONに学習・評価条件を記録している。`tools/offline.py` はPythonの外部ソケットアクセスを拒否し、ツールの診断送信停止用環境変数も設定する。ネイティブプロセスの通信をOS全体で遮断するものではない。

固定V3モデルSHA256: `b64136052bea2f0fc809f65792e5b9e171a2d02e617f770af6bd69aa1d499019`。基準コミット: `a269f029f6583e474b98172face4edcdab28a6b4`。
