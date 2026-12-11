from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
load = lambda name: json.loads((root / name).read_text())
h = load('runs/benchmarks/heuristic.json')
s = load('runs/benchmarks/heuristic-search.json')
p = load('runs/benchmarks/policy-only.json')
http = load('runs/benchmarks/http.json')
selection = load('runs/strong/best.selection.json')
diagnostics = load('verification/learning_diagnostics.json')
metrics = [json.loads(line) for line in (root/'runs/strong/metrics.jsonl').read_text().splitlines()]
sha = h['model_sha256']
assert sha == s['model_sha256'] == p['model_sha256'] == http['model_sha256']
rows = '\n'.join(f"| {label} | {r['games']} | {r['wins']} | {r['losses']} | {r['draws']} | {r['truncated']} | {100*r['score_finished']:.1f}% |" for label,r in [('CNN＋行列MCTS → 基準蛇',h),('CNN＋行列MCTS → 基準蛇＋旧MCTS 96回',s),('CNN単体 → 基準蛇',p)])
validation = '\n'.join(f"| {Path(c['model']).name} | {c['wins']} | {c['losses']} | {c['draws']} |" for c in selection['candidates'])
learning = '\n'.join(f"| {m['iteration']} | {m['games']} | {m['samples']} | {m['policy_loss']:.4f} | {m['value_loss']:.4f} |" for m in metrics)
text = f'''# bs2 v2 強化・検証記録

2026-12-04。Python 3.12.16、PyTorch {diagnostics['torch']}、NumPy {diagnostics['numpy']}、Linux CPU。CUDAなし。

## 最終評価

開発用とは別の seed=20261204。初期配置の候補集合とルールは学習時と同じで、盤面サイズやマップを変えた一般化試験ではありません。同じ初期盤面で席を交換します。試合ごとに環境・両者の乱数を独立にリセットし、モデルを固定した後に測定しました。

| 構成と対戦相手 | 試合 | 勝ち | 負け | 引き分け | 打ち切り | スコア |
|---|---:|---:|---:|---:|---:|---:|
{rows}

スコアは `(勝ち＋引き分け/2)/完了試合`。この評価は全て打ち切り0です。CNN＋探索側は戦術深さ2、MCTS 16回、leafのネット評価比率0.2。探索付き基準蛇はv1の評価関数＋Decoupled PUCT 96回です。CPUを並列使用しており、両者の実時間を同じに固定した比較ではありません。

基準蛇40試合の席別結果は、player 0が{h['seats']['0']['wins']}勝{h['seats']['0']['losses']}敗、player 1が{h['seats']['1']['wins']}勝{h['seats']['1']['losses']}敗。ラベル交換時の同一行動もユニットテストで確認しました。これだけで統計的な席依存が皆無とは断定しません。

**強いのはCNN＋戦術評価＋探索の組合せです。ネット単体はまだ弱く、今回の結果を純粋な自己対戦学習だけの成果として扱わないでください。** 同じv2戦術探索でネットを外した場合との差分は最終評価に含めていないため、学習だけの寄与量は未確定です。公式ランキングや外部の強豪蛇との比較も未実施です。

JSONの全試合結果は `runs/benchmarks`、基準蛇との40試合の盤面履歴は `runs/benchmarks/replays` にあります。

## 何を修正したか

v1の初期モデルを128盤面で調べたところ、出力ヘッド直前のReLUが全てゼロになり、4方向全てで盤面間のlogit標準偏差が0でした。新しいSiLUモデルでは同じ入力で約1.65〜2.82、価値出力の標準偏差は約0.188です。負のヘッド入力でも勾配が通る回帰テストを追加しています。診断の入力は学習データの一部であり、これ自体は強さの評価ではありません。

rootで全行動組合せの衝突を確認し、避けられる即死を除く制約、領域・餌への到達性のbitboard評価、混合方策を返す行列ゲーム解法を追加しました。MCTSのpriorとleaf評価に学習モデルを使います。

## 学習

今回は提供済みコードと同梱初期モデルを調査し、別モデルを新規学習しました。ユーザー側にある160試合学習済みの `runs/main/latest.pt` を継続したものではありません。

教師探索による96試合・12,293サンプルをbootstrap用に引き継ぎ、その後32試合ずつ3ラウンドを追加。合計192試合分、最終36,757サンプル、600バッチ×4ラウンド、バッチサイズ128です。追加対戦は自己対戦・基準蛇・ランダム蛇を混ぜています。自己対戦生成時の探索は戦術深さ2・MCTS 8回。学習用の打ち切りは全て0でした。

`metrics.jsonl` の `total_games` はこの新しい学習ジョブで生成した試合だけなので最終96です。最初の96試合分は同梱の `replay_000001.npz` から読み込んだ教師データです。

| ラウンド | 今回生成した試合 | バッファ件数 | 方策損失の平均 | 価値損失の平均 |
|---|---:|---:|---:|---:|
{learning}

方策損失は下がりましたが、価値損失は大幅には改善していません。損失と勝率は別物です。

## モデルの選抜

開発用seed=8000、各12試合、戦術深さ2・MCTS 16回で比較しました。全試合ベースのスコアを最大化し、同点なら後のラウンドを採用しました。最終評価の結果でモデルを選び直していません。

| チェックポイント | 勝ち | 負け | 引き分け |
|---|---:|---:|---:|
{validation}

採用: `runs/strong/best.pt`（第4ラウンド）。ファイルのSHA-256:

`{sha}`

`best.selection.json` に選抜条件を保存しています。`latest.pt` は学習再開用です。試験時の一時的なディレクトリ名 `strong_v2` は配布時に `strong` に揃え、元のパスも評価JSONに残しました。

## HTTPと実行時間

同じ学習済みモデルを実際のローカルHTTPサーバーに読み込み、40試合それぞれの中盤から1盤面ずつ `/move` に送りました。**{http['valid_responses']}/{http['requests']}件がHTTP 200かつ有効な方向**でした。

- 平均 {http['mean_ms']:.1f}ms、中央値 {http['p50_ms']:.1f}ms、95パーセンタイル {http['p95_ms']:.1f}ms、最大 {http['max_ms']:.1f}ms。
- 500ms超は{http['over_500ms']}件。設定はゲームtimeout=500ms、探索予算300ms。
- 他の評価処理も同時実行していた環境の値です。CPU・盤面・同時負荷で変わります。探索途中の1回の推論を強制停止しないため、300ms以内の保証ではありません。

## 検証と配布物

- `python -m unittest discover -s tests -v`: **50件成功、skipなし**。実際のTCPでのHTTPライフサイクル、Windowsと同じspawn方式のworkerも含みます。
- 完全なチェックポイントから2試合・2更新を別フォルダに再開し、次のチェックポイントを保存する動作も確認しました。6ターン制限で試したため、この再開確認の2試合は意図的に打ち切りです。学習・最終評価の成績には含めません。
- 配布ZIPはCRCを確認し、展開したコピーでCLI起動とモデル読み込みを検証します。`MANIFEST.json` はファイルサイズとSHA-256の一覧です。
- 公式エンジンとの網羅的なルール差分検証・公式サーバー上の対戦は未実施です。

最短の起動コマンド:

```powershell
python -m bs2 serve --model runs/strong/best.pt
```
'''
(root/'BENCHMARKS.md').write_text(text,encoding='utf-8')
print('BENCHMARKS.md generated from frozen reports')
