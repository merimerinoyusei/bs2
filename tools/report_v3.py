"""Build the final trial report only from completed, frozen evaluations."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np

root=Path(__file__).resolve().parents[1]
def read(name):return json.loads((root/name).read_text(encoding='utf-8-sig'))
paths=['runs/v3_final/deep48_vs_v2.json','runs/v3_final/league3_same_search.json',
       'runs/v3_final/combined_vs_v2.json','runs/v3_final/combined_vs_heuristic.json',
       'runs/v3_final/combined_vs_heuristic_search.json','runs/v3_final/http_combined.json']
reports=[read(p) for p in paths]
deep,learning,combined,heuristic,search,http=reports
stable_sha=hashlib.sha256((root/'runs/strong/best.pt').read_bytes()).hexdigest()
candidate_sha=hashlib.sha256((root/'runs/league/iteration_000003.pt').read_bytes()).hexdigest()
assert deep['model_sha256']==stable_sha
assert all(r['model_sha256']==candidate_sha for r in reports[1:])
snapshot=root.parents[2]/'checkpoints/v2_20261204/bs2-v2-baseline.zip'
assert hashlib.sha256(snapshot.read_bytes()).hexdigest()=='6672f711ff68cb5162e63642057d6df9a2b26e28d6f40289371799d42db9a8fe'
with zipfile.ZipFile(snapshot) as archive:
    for name in ('game.py','matrix_search.py','strategy.py','model.py'):
        assert archive.read('bs2/bs2/'+name)==(root/'bs2'/name).read_bytes(),name

def interval(report):
    utility={'wins':1,'draws':0.5,'losses':0,'truncated':0}
    ds=report['details']
    pairs=np.asarray([(utility[ds[i]['outcome']]+utility[ds[i+1]['outcome']])/2
                      for i in range(0,len(ds),2)])
    rng=np.random.default_rng(20261204)
    samples=pairs[rng.integers(len(pairs),size=(50000,len(pairs)))].mean(1)
    return [float(x) for x in np.percentile(samples,[2.5,97.5])]

final_rows=[]
for label,r in [('追加学習のみ・探索2/16',learning),('旧重み＋探索3/48',deep),
                ('追加学習＋探索3/48',combined)]:
    lo,hi=interval(r)
    final_rows.append(f"| {label} | {r['seed']} | {r['wins']} | {r['losses']} | {r['draws']} | {r['truncated']} | {100*r['score_finished']:.1f}% | {100*lo:.1f}–{100*hi:.1f}% |")
dev_rows=[]
for p in sorted((root/'runs/v3_development').glob('*.json')):
    r=json.loads(p.read_text(encoding='utf-8-sig'))
    dev_rows.append(f"| {p.stem} | {r.get('rng_protocol','agent')} | {r['wins']} | {r['losses']} | {r['draws']} |")
metrics=[json.loads(s) for s in (root/'runs/league/metrics.jsonl').read_text().splitlines()]
metric_rows='\n'.join(f"| {m['round']} | {m['recent_samples']} | {m['samples']} | {m['policy_loss']:.4f} | {m['value_loss']:.4f} |" for m in metrics)
recipe={'status':'experimental; stable v2 remains separately saved',
        'stable_model':'runs/strong/best.pt','stable_sha256':stable_sha,
        'candidate_model':'runs/league/iteration_000003.pt','candidate_sha256':candidate_sha,
        'engine':'matrix','tactical_depth':3,'simulations':48,'neural_weight':0.2,
        'port':8001,'budget_ms':300,'seed_protocol':'seat',
        'reports':paths,'paired_score_intervals':{'deep':interval(deep),'learning':interval(learning),'combined':interval(combined)}}
(root/'V3_RECIPE.json').write_text(json.dumps(recipe,indent=2),encoding='utf-8')
text=f'''# 追加強化の試行記録（v3）

## 保存した現在版

v2は `bs2-v2-baseline.zip` として固定保存しました。固定モデルのSHA-256は `{stable_sha}`。
今回の作業は別フォルダで行い、元のプロジェクトや固定版ZIPを上書きしていません。固定版の移動・評価・モデルのコードがアーカイブと同一であることもチェックしています。

## 主な比較結果

全て固定v2（探索深さ2、MCTS 16回、ネット価値比率0.2）との直接対戦です。各24試合、同じ初期盤面を両席でプレイする12組。環境と物理的な席に結びついた乱数列をペア内で共有します。A/A確認では同一の蛇同士が4勝4敗となり、ペア内の盤面履歴が一致するテストも通りました。

| 試作構成 | seed | 勝ち | 負け | 引分 | 打切 | スコア | ペア単位bootstrap参考95%区間 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(final_rows)}

スコアは `(勝ち＋引き分け/2)/完了試合`。行ごとに別seedを使っているので、行間の優劣を直接断定する比較ではありません。参考区間は初期盤面のペアを単位に5万回リサンプルしたものです。少数の初期盤面・同じ対戦相手に限った結果で、外部の強豪蛇に対する優位を示すものではありません。

**追加学習だけの改善は小さく、今回の差の多くは探索量を増やした設定によります。** 固定版を廃止せず、試作設定とモデルを別に提供します。設定上のMCTS上限は3倍なので、同じ計算量での比較ではありません。

追加学習＋探索3/48の基準蛇チェックは、heuristicに{heuristic['wins']}勝{heuristic['losses']}敗{heuristic['draws']}分（{heuristic['games']}試合）、heuristic-search 96回に{search['wins']}勝{search['losses']}敗{search['draws']}分（{search['games']}試合）でした。これらはseed=49000の別評価です。

## 応答時間

追加学習モデル＋探索3/48を実際のローカルHTTPサーバーで測定し、40の中盤盤面からの40リクエストが全て有効な200応答でした。

- 平均 {http['mean_ms']:.1f}ms、中央値 {http['p50_ms']:.1f}ms、95パーセンタイル {http['p95_ms']:.1f}ms、最大 {http['max_ms']:.1f}ms。
- 500ms超は{http['over_500ms']}件。探索予算300ms、ゲームtimeout=500ms。
- CPUで他の評価も同時実行した値です。実機・同時負荷で変わります。予算に達すると48回未満で探索を止めるので、固定回数で測った勝率をそのまま実サービスに保証するものではありません。
- 深さ3・48回の旧重みだけのHTTP測定も `runs/v3_final/http_deep48.json` にあります。

## 追加学習

固定v2との対戦50%、自己対戦25%、手作り基準蛇25%のリーグで、24試合×3ラウンド、合計72試合を生成しました。actorは深さ3・MCTS 8回、固定対戦相手は深さ2・16回。学習は各ラウンド400バッチ、バッチサイズ128、学習率0.0003です。

ミニバッチの半分を直近ラウンド、半分を過去のバッファから選びます。価値ターゲットは終局の効用75%＋戦略評価の教師25%です。純粋な勝敗ターゲットとは異なるので、価値損失の減少をv2との直接の性能比較には使えません。

| ラウンド | 新規サンプル | バッファ | 方策損失 | 価値損失 |
|---|---:|---:|---:|---:|
{metric_rows}

新モデルのSHA-256: `{candidate_sha}`。
チェックポイント、optimizer、リプレイ、乱数状態を保存しています。学習途中で接続が切れましたが、確認時には3ラウンドまで完了していました。

## 比較した案

| 開発用比較 | 乱数プロトコル | 勝ち | 負け | 引分 |
|---|---|---:|---:|---:|
{chr(10).join(dev_rows)}

開発用は主にseed=44000の12試合です。`agent` はv2と同じ各agent固定の乱数列、`seat` は後で追加した物理席固定のペア列です。最終評価は全て `seat` です。プロトコルの異なる予備結果を最終結果と合算していません。

- `refined`: 子局面の1ターン先の行列価値を親へ伝える。
- `merged`: 重複する餌の確率分岐の探索統計を共有し、分岐の確率質量は保持する。
- `dynamic`: 体がどく時刻を使う領域推定を補助評価に加える。将来の体の動きや成長は近似なので、安全性の証明ではありません。
- `weight0`: 学習した価値の比率を0にする。
- `lean`: rootだけでCNN方策を使い、内部の方策を行列ゲームから作る。CNN価値は使いません。
- `native`: 盤面評価だけをCへ移植。608局面ではPythonとの差が0でしたが、測った1局面の探索全体の時間は約100msでほぼ変わらず、標準設定には採用していません。Windows x64向けDLLとソース、clang/lld-linkによるビルド手順を残しています。通常のmatrixエンジンはこれを使いません。

## 中断からの復旧と検証

深さ3/48・旧モデルの最終比較は19試合の結果がログに残っていました。固定モデルのハッシュと条件を確認し、残り5試合だけを同じゲーム番号・乱数条件で再実行しました。元の19試合の時間情報は復旧できないので、その比較の時間統計は残り5試合分だと明記しています。

`runs/tests-v3-final.log` にテスト結果を保存しています（61件成功）。Native評価の同値性、混合方策、子局面の価値、分岐共有、同一agent同士のペア、最近データの混合、HTTP、spawn方式も対象です。

公式エンジンとの網羅的な差分検証、公式サーバー上の対戦、外部ランキングの強豪蛇との対戦は引き続き未実施です。
'''
(root/'TRIALS.md').write_text(text,encoding='utf-8')
if not (root/'README_V2.md').exists():shutil.copyfile(root/'README.md',root/'README_V2.md')
(root/'README.md').write_text('''# bs2 v3 試作版

現在版v2を固定保存したうえで、探索と追加学習を比較したパッケージです。結果は [TRIALS.md](TRIALS.md)、推奨試作条件は [V3_RECIPE.json](V3_RECIPE.json) にあります。元の安定版を自動で置き換えるものではありません。

## 起動

別フォルダへ展開し、その中の `bs2` フォルダで実行します。既にNumPy・PyTorchがあるPythonを使えます。

```powershell
python -m bs2 serve --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --budget-ms 300 --port 8001
```

試作版は `http://127.0.0.1:8001`。v2の既定ポート8000と並べて使える例です。学習モデルを変えず探索だけ増やす場合は `--model runs/strong/best.pt` を使います。

仮想環境を使う場合は、Activate.ps1を実行せずPythonを直接指定できます。

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.\\.venv\\Scripts\\python.exe -m bs2 serve --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --port 8001
```

## 評価・再開

```powershell
python -m bs2 evaluate --model runs/league/iteration_000003.pt --tactical-depth 3 --simulations 48 --opponent runs/strong/best.pt --opponent-tactical-depth 2 --opponent-simulations 16 --games 24 --seed 50000 --workers 3 --device cpu --output runs/another_check.json
python -m bs2 league --resume runs/league/latest.pt --output runs/league --rounds 3
python -m unittest discover -s tests -v
```

基準の移動ルール、モデル、戦略、matrix探索はv2と同じコードです。試作エンジンは評価コマンドの `--engine refined/merged/dynamic/lean/native` で個別に選べます。通常のHTTP起動例は従来のmatrixエンジンです。`lean` は `--neural-weight 0` が必要です。nativeは任意のWindows x64向け実験で、通常の起動には不要です。

標準ルールの11×11・1対1限定。CUDA未検証。時間予算はソフト上限です。v2の詳しい仕様と過去の評価は [README_V2.md](README_V2.md)、[BENCHMARKS.md](BENCHMARKS.md) に残しています。
''',encoding='utf-8')
print(json.dumps({'report':'TRIALS.md','candidate_sha256':candidate_sha,'combined_score':combined['score_finished']}))
