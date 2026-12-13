# 『PyTorch高速化入門』サンプルコード

全13章のPythonサンプルです。小型Transformerで学習と推論を計測し、torch.compile、FlashAttention、メモリ最適化、知識蒸留、量子化、TensorRTの効果を比較します。

```sh
gh repo clone convergence-lab/pytorch-kosokuka-nyumon-examples
cd pytorch-kosokuka-nyumon-examples
```

## セットアップ

Python 3.11以上とCUDA 12.8対応のドライバを用意します。CUDAビルドの例です。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.10.0' \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[plots]'
```

`torch.cuda.is_available()` でGPUが使用できることを確認します。量子化の章では `python -m pip install -e '.[quant]'` を追加します。TorchAOのINT4はGPUとカーネル構成に合わせて試します。

## 章別実習

| 章 | 実習コマンド |
|---|---|
| 1 | `python examples/01_gpu/run.py --batch-sizes 1 4 16 --output results/gpu.json` |
| 2 | `python examples/02_profiling/run.py --output results/profile.json` |
| 3 | `python examples/03_optimization/run.py --output results/overhead.json` |
| 4 | `python examples/04_amp/run.py --output results/amp.json` |
| 5 | `python examples/05_compile/run.py --vary-shapes --profile --output results/compile.json` |
| 6 | `python examples/06_memory/run.py --memory-snapshot --output results/memory.json` |
| 7 | `python examples/07_flash_attention/run.py --batch 1 --profile --output results/attention.json` |
| 8 | `python examples/08_transformer/run.py --output results/transformer.json` |
| 9 | `make data train-classifiers distill` |
| 10 | `make data train-lm quant` |
| 11 | `make tensorrt` （第9章の学習済みモデルを使用） |
| 12 | `make data train-lm inference` |
| 13 | `python examples/13_benchmark/run.py --output results/summary.json` |

CLIの共通オプションは `--help` で確認できます。計測結果はJSONとCSVで保存されます。`--profile` はChrome形式のタイムラインも保存します。FlashAttentionの精度照合は既定で系列長256以下です。CPUで動作を確認する場合は `--device cpu --tiny --warmup 0 --repeats 2` などを指定し、別の出力先を使います。AttentionではCPUに `--precision fp32 --lengths 32 64 --batch 1` を指定できます。CPUでコンパイルの入口だけを検証する場合は `--compile-backend eager` を使えます。

### 第11章　TensorRTによる推論高速化

第9章で作った `runs/student-kd-11.pt` と同じ訓練・評価データを使います。Torch-TensorRT 2.10の配布環境に合わせ、Linux x86-64、Python 3.12、CUDA 13.0対応のGPUとドライバを使う場合の例です。通常の環境とは分け、リポジトリ直下で実行します。

```sh
python3.12 -m venv .venv-trt
source .venv-trt/bin/activate
python -m pip install 'torch==2.10.0' \
  'torch-tensorrt==2.10.0' nvidia-modelopt
python -m pip install -e .
python -m pip check
python -m pip freeze > runs/trt-versions.txt
make tensorrt
deactivate
```

結果は `results/tensorrt.json` と同名のCSVです。各条件は新しいプロセスで実行しますが、ディスク上のコンパイルキャッシュは共有され得ます。校正は訓練用の最大128件を使います。テスト用の短い抜粋に対し、バッチ1で各形状を100回測ります。失敗した条件は理由とともに記録します。未対応の条件を速度ゼロとして集計しません。

標準の環境に戻してから `make figures` で結果を作図できます。個別の方式は `PYTHONPATH=src python examples/11_tensorrt/run.py --help` で確認できます。全方式を指定しても、名称は設定を表します。エンジン内部の型やPyTorchに残った演算は変換ログとプロファイラで確認してください。[対応環境](https://github.com/pytorch/TensorRT/releases/tag/v2.10.0)

## データと評価

`make data` は青空文庫の新字新仮名作品から著作権フラグなしの4作家を抽出します。取得時の索引と各作品のチェックサム、出典、分割をマニフェストに保存します。作品単位の分割と訓練データだけから作った文字語彙を両タスクで共用します。再現には実験に使ったマニフェストとデータを控えます。[青空文庫の案内](https://www.aozora.gr.jp/guide/nyuumon.html)

Teacher・Studentの比較は同じシード11、23、37で実施します。すべての学習記録は `runs/`、推論比較は `results/` に出力します。

## CPUでの動作確認

セットアップ後、次のコマンドで外部データを使わずに計測処理を確認できます。

```sh
python examples/01_gpu/run.py --device cpu --tiny --batch 1 \
  --lengths 32 --warmup 0 --repeats 2 --output results/smoke.json
```

GPU向けの機能や速度はCUDA環境で確認してください。各章の計測後は `make figures` で `results/` の結果からグラフを生成できます。
