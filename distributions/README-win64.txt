bs2 V3 ポータブル版（Windows 11 / x64 / CPU推論用）
====================================================

使い方
1. ZIPを右クリックして「すべて展開」。ZIPの中から直接起動しない。
2. 展開したフォルダーの start.cmd をダブルクリック。
3. 「Battlesnake server: http://127.0.0.1:8001」と出れば起動完了。
   対戦中はウィンドウを開いたままにする。終了は Ctrl+C。

Python、pip、仮想環境、PyTorch、CUDAの事前インストールは不要。
必要なPython本体・CPU推論エンジン・学習済みモデル・C++ランタイムを同梱。
管理者権限、PowerShellの実行ポリシー変更、PATHの設定も不要。
展開後の起動に依存パッケージのダウンロードは行わない。

起動しない場合
- check.cmd を実行すると、ライブラリの読み込みとモデル推論を確認できる。
- Python側の起動エラーは startup-error.txt にも保存される。
- python.exe 自体が起動しない場合は、表示されたWindowsのエラーを確認する。
- 8001が使用中なら、コマンドプロンプトで start.cmd --port 8002 を実行。
- start.cmd の隣に runtime、packages、app、model の各フォルダーが必要。
- Windows ARM64、32bit Windows、macOS、Linux用の実行パッケージではない。

接続
標準ではこのPC内の http://127.0.0.1:8001 に待ち受ける。
ブラウザーでこのURLを開くとBattlesnake APIの情報JSONが表示される。
ゲーム画面は含まれていない。
LANから接続する場合は start.cmd --host 0.0.0.0 を使い、PCのLAN IP:8001へ接続。
Battlesnakeの外部サービスから使う場合は、別途到達可能な公開URLが必要。

内容
- 11x11 / 1対1 / standardルール / hazardなし。
- V3試行版の iteration_000003.pt をONNX形式に変換したモデル。
- 探索設定: matrix / tactical-depth=3 / simulations=48 / neural-weight=0.2。
- 1手の探索予算300ms。実際の処理時間はPCと局面に依存し、厳密な上限ではない。
- CPUで動作。GPUドライバーやCUDAは使わない。
- 実行・対戦専用。追加学習は従来のソース版とPyTorch環境で行う。
- Pythonはruntimeフォルダー内にだけ同梱。PC全体にはインストールしない。
- このフォルダー一式を削除すれば同梱プログラムも削除できる。

確認状況
LinuxでONNXモデルと元のPyTorchモデルの出力比較、PyTorchを読み込まない
起動チェック、Battlesnake APIのHTTP往復を確認。
Windows用の実行ファイル・拡張モジュールのx64形式とDLL依存を静的確認。
Windows実機での起動は未確認。詳細は verification 内のJSONを参照。
元と異なる推論エンジンのため微小な数値差があり、対戦結果の一致は保証しない。

ファイル
start.cmd       サーバーを起動
check.cmd       推論の起動チェック
app/            推論・探索・HTTPのソースコード
model/          学習済みONNXモデル
runtime/        同梱PythonとC++ランタイム
packages/       Windows x64用依存パッケージ（各ライセンスを含む）
licenses/       Python・Microsoft C++ライセンス
PROVENANCE.json バージョン・取得元・SHA256・探索設定
SHA256SUMS.txt  同梱ファイルのチェックサム
verification/   変換・HTTP・DLL依存の確認結果

第三者ソフトウェアは各配布物に含まれるライセンスに従う。
ONNX Runtime: packages/onnxruntime/LICENSE, ThirdPartyNotices.txt
NumPyほか: packages内の各 *.dist-info/licenses または LICENSE ファイル
Python: licenses/PYTHON-LICENSE.txt
Microsoft C++: licenses/MICROSOFT-VC-LICENSE.rtf（日本語版も同梱）
