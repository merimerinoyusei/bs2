# bs2 v3 試作版

現在版v2を固定保存したうえで、探索と追加学習を比較したパッケージです。結果は [TRIALS.md](TRIALS.md)、推奨試作条件は [V3_RECIPE.json](V3_RECIPE.json) にあります。元の安定版を自動で置き換えるものではありません。

## 起動

このリポジトリのルートで実行します。既にNumPy・PyTorchがあるPythonを使えます。

```powershell
python -m bs2 serve --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --budget-ms 300 --port 8001
```

試作版は `http://127.0.0.1:8001`。v2の既定ポート8000と並べて使える例です。学習モデルを変えず探索だけ増やす場合は `--model runs/strong/best.pt` を使います。

仮想環境を使う場合は、Activate.ps1を実行せずPythonを直接指定できます。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bs2 serve --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --port 8001
```

## 評価・再開

```powershell
python -m bs2 evaluate --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --opponent runs/strong/best.pt --opponent-tactical-depth 2 --opponent-simulations 16 --games 24 --seed 50000 --workers 3 --device cpu --output runs/another_check.json
python -m bs2 league --resume runs/league/latest.pt --output runs/league --rounds 3
python -m unittest discover -s tests -v
```

基準の移動ルール、モデル、戦略、matrix探索はv2と同じコードです。試作エンジンは評価コマンドの `--engine refined/merged/dynamic/lean/native` で個別に選べます。通常のHTTP起動例は従来のmatrixエンジンです。`lean` は `--neural-weight 0` が必要です。nativeは任意のWindows x64向け実験で、通常の起動には不要です。

標準ルールの11×11・1対1限定。CUDA未検証。時間予算はソフト上限です。v2の詳しい仕様と過去の評価は [README_V2.md](README_V2.md)、[BENCHMARKS.md](BENCHMARKS.md) に残しています。

## Pythonをインストールせずに実行（Windows x64）

このリポジトリを `Code → Download ZIP` からダウンロードして「すべて展開」し、`distributions/assemble-windows.cmd` をダブルクリックします。復元された `bs2-portable-win64.zip` をさらに「すべて展開」して、`start.cmd` を実行します。大きなZIPは転送のため `distributions/parts/` に分割保存し、復元時にバイト単位で元のZIPへ戻します。Python・依存パッケージ・V3モデル同梱のCPU推論専用版です。起動ポートは8001。Windows実機での動作確認は未実施です。詳細は [説明書](distributions/README-win64.txt) を参照してください。

## 保存済みの学習データ

`runs/strong/` にV2、`runs/league/` にV3のチェックポイントとリプレイ、`runs/v3_final/` などに評価結果を保存しています。新規の実行出力は `.gitignore` で除外します。新しい出力を追加で保存する場合は対象を確認して `git add -f runs/<path>` で追加してください。

この初回移行にはZIPから復元できる最終状態を保存しています。開発途中のGit履歴は元のZIPに含まれていないため、復元していません。


## V4追加学習の実験記録

追加学習144試合と比較評価を行いましたが、採用基準を満たす新モデルは得られませんでした。推奨モデルは引き続きV3です。この実験ブランチでは、学習相手の探索設定、学習時の席偏りを修正するオプション、再現スクリプトと評価結果を保存しています。[V4_TRIALS.md](V4_TRIALS.md) を参照してください。

