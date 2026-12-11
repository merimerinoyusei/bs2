# 初期実行の記録

2026-11-27にCPUで検証しました。Python 3.15.2、PyTorch 2.15.0+cpu、NumPy 2.5.4。CUDAはこの実行環境では利用できませんでした。

## テスト

`python -m unittest discover -s tests -v`: **35件成功**。HTTPリクエスト解析と応答はメモリ上で検証しています。実行環境が接続を制限しているため、実際のTCP接続および公式エンジンを介した試合は未検証です。

## 自己対戦による初期学習

```powershell
python -m bs2 train --output runs/initial --iterations 3 --games 8 --simulations 32 --max-turns 300 --train-steps 50 --batch-size 64 --channels 32 --blocks 3 --device cpu
```

24試合、2,151ターン、両視点で4,302件の学習データ。打ち切りなし。ネットワークは68,432パラメーター。学習処理は合計約96秒でした。これは動作確認用の短い学習であり、十分な強さに到達したという意味ではありません。

## 初期モデルの対戦評価

```powershell
python -m bs2 evaluate --model runs/initial/iteration_000003.pt --opponent heuristic --games 8 --simulations 32 --max-turns 500 --output runs/initial/evaluation.json --replay runs/initial/replays --device cpu
```

手作りの基準蛇に **1勝7敗、引き分け0、打ち切り0**。8試合だけの予備評価です。過去モデルとの改善比較はまだ行っていません。詳細は `runs/initial/evaluation.json`、盤面履歴は `runs/initial/replays` にあります。

CPUで探索時間を100msに設定した単一盤面の確認では、70シミュレーション、実測100.07msでした。盤面・ハードウェア・同時実行数によって変わり、応答時間の保証ではありません。

## 同梱モデルを使う

```powershell
python -m bs2 serve --model runs/initial/latest.pt
```

同じ構成・探索量で学習を続ける例:

```powershell
python -m bs2 train --output runs/initial --resume runs/initial/latest.pt --iterations 10 --games 8 --simulations 32 --max-turns 300 --train-steps 50 --batch-size 64 --device cpu
```

探索量を増やすこともできます。強さの改善は、基準蛇や過去のモデルとの対戦結果で別途確かめてください。
