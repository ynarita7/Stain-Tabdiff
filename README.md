# TabDiff: 表形式データ生成のための混合型拡散モデル

<p align="center">
  <a href="https://github.com/MinkaiXu/TabDiff/blob/main/LICENSE">
    <img alt="MIT License" src="https://img.shields.io/badge/License-MIT-yellow.svg">
  </a>
  <a href="https://openreview.net/forum?id=swvURjrt8z">
    <img alt="Openreview" src="https://img.shields.io/badge/review-OpenReview-blue">
  </a>
  <a href="https://arxiv.org/abs/2410.20626">
    <img alt="Paper URL" src="https://img.shields.io/badge/cs.LG-2410.20626-B31B1B.svg">
  </a>
</p>

<div align="center">
  <img src="images/tabdiff_demo.gif" alt="モデルのロゴ" width="800" style="margin-left:'auto' margin-right:'auto' display:'block'"/>
  <p><em>図1: TabDiffの生成プロセスの可視化。高品質バージョンの動画は <a href="images/tabdiff_demo.mp4" download>tabdiff_demo.mp4</a> で確認できます</em></p>
</div>

このリポジトリは「TabDiff: 表形式データ生成のための混合型拡散モデル」（ICLR 2025）の公式実装を提供しています。

## 最新の更新情報
- [2025.04]：論文で評価されたカテゴリ重視のデータセット **[Diabetes](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)** がリリースされました！
- [2025.02]：コードが最終的にリリースされました！テストしたデータセットの一部をリリースしました。残りは近日公開予定です！

## はじめに

<div align="center">
  <img src="images/tabdiff_flowchart.jpg" alt="モデルのロゴ" width="800" style="margin-left:'auto' margin-right:'auto' display:'block'"/>
  <p><em>図2: TabDiffの高レベルな概要図</a></em></p>
</div>
TabDiffは、表形式データのすべてのマルチモーダル分布を単一モデルでモデル化するための統一された拡散フレームワークです。主な革新点は次のとおりです：

1) 連続時間における結合拡散プロセスのフレーム化
2) 異なる特徴分布間の不均一性を相殺する特徴単位の学習可能な拡散プロセス
3) 欠損列値の補完のためのクラシファイアフリーガイダンス条件付き生成

TabDiffの概要図は上の図に示されています。詳細については、[論文](https://arxiv.org/abs/2410.20626)を参照してください。

## 環境のセットアップ

### Condaを使用する場合

メイン環境を[tabdiff.yaml](tabdiff.yaml)で作成します。この環境は、追加のデータ忠実度メトリクス（つまり、$\alpha$-精度と$\beta$-リコールスコア）の評価を除くすべてのタスクに使用されます。

```bash
conda env create -f tabdiff.yaml
```

追加のデータ忠実度メトリクスを評価するために、[synthcity.yaml](synthcity.yaml)で別の環境を作成します。

```bash
conda env create -f synthcity.yaml
```

### UVを使用する場合

[UV](https://github.com/astral-sh/uv)を使用すると、依存関係の解決とインストールが大幅に高速化されます。以下のコマンドで簡単に環境をセットアップできます：

#### 1. メイン環境のセットアップ

```bash
# メイン環境を作成
uv venv -p python3.10 .venv

# 環境をアクティブ化
source .venv/bin/activate  # Linuxの場合
# または
# .venv\Scripts\activate   # Windowsの場合

# 依存関係をインストール（開発モードで）
uv pip install -e .
```

#### 2. Synthcity環境のセットアップ

```bash
# Synthcity環境を作成
uv venv -p python3.10 .venv-synthcity

# 環境をアクティブ化
source .venv-synthcity/bin/activate  # Linuxの場合
# または
# .venv-synthcity\Scripts\activate   # Windowsの場合

# 依存関係をインストール（synthcityオプションを含む）
uv pip install -e .[synthcity]
```

UVはPythonパッケージマネージャーで、標準のpipに比べて最大100倍高速です。pyproject.tomlから直接依存関係を解決するため、別途requirements.txtは必要ありません。

## データセットの準備

### 論文で実験したデータセットを使用する

生データセットをダウンロード：

```bash
python download_dataset.py
```

データセットを処理：

```bash
python process_dataset.py
```

### 独自のデータセットを使用する

まず、[./data](./data)にデータセット用のディレクトリを作成します：
```bash
cd data
mkdir <データセット名>
```

生の表形式データを.csv形式にまとめます。**最初の行はヘッダー**として各列の名前を示し、残りの行はレコードです。これらの手順を完了したら、作成したディレクトリにデータのcsvファイルを配置し、<データセット名>.csvとして名前を付けます。

次に、[./data/Info](./data/Info)に<データセット名>.jsonを作成します。このファイルには、以下の情報を含むデータセットのメタデータを記述します：
```json
{
    "name": "<データセット名>",
    "task_type": "[タスク名]", # binclassまたはregression
    "header": "infer",
    "column_names": null,
    "num_col_idx": [リスト],  # 数値列のインデックスのリスト
    "cat_col_idx": [リスト],  # カテゴリ列のインデックスのリスト
    "target_col_idx": [リスト], # 目標列のインデックスのリスト（MLEの場合）
    "file_type": "csv",
    "data_path": "data/<データセット名>/<データセット名>.csv"
    "test_path": null,
}
```

### 情報ファイル作成時の重要な注意点
- MLE評価と欠損値補完タスク（詳細は後のセクションを参照）では、データの1列が回帰または分類のターゲットであることを前提としています。これらのタスクを有効にするには、`target_col_idx`を指定する必要があります。MLEを評価する必要がない場合は、次の行をコメントアウトできます: https://github.com/MinkaiXu/TabDiff/blob/0c4fc3bbfa19046d36c5dce64628df52d5c73d15/tabdiff/main.py#L152
- フィールド`target_col_idx`、`num_col_idx`、`cat_col_idx`は相互に排他的でなければなりません—どの列も複数のリストに現れるべきではありません。
- ターゲット列が数値の場合は"regression"、カテゴリの場合は"binclass"をtask_typeに設定します。

最後に、以下のコマンドを実行してデータセットを処理します：
```bash
python process_dataset.py --dataname <データセット名>
```

## TabDiffのトレーニング

テーブル全体に対して無条件のTabDiffモデルをトレーニングするには、次のコマンドを実行します：

```bash
python main.py --dataname <データセット名> --mode train
```

現在の```<データセット名>```のオプションは：adult、default、shoppers、magic、beijing、newsです。

Wandbログ記録はデフォルトで有効になっています。無効にしてローカルにログを記録するには、```--no_wandb```フラグを追加します。

学習可能なノイズスケジュールを無効にするには、```--non_learnable_schedule```を追加します。コードが適切にモデルをテスト/サンプリングできるように、このフラグを以下のすべてのコマンドに追加する必要があることに注意してください。

ログの記録とファイルの保存に使用される独自の実験名を指定するには、```--exp_name <実験名>```を追加します。このフラグはデフォルトの実験名（learnable_schedule/non_learnable_schedule）を上書きするため、```--non_learnable_schedule```と同様に、トレーニングに追加した場合は、以下のすべてのコマンドにも追加する必要があります。

## TabDiffのサンプリングと評価（密度、MLE、C2ST）

トレーニングされたTabDiffモデルから合成テーブルをサンプリングして評価するには、次のコマンドを実行します：
```bash
python main.py --dataname <データセット名> --mode test --report --no_wandb
```

これにより、20の合成テーブルがランダムにサンプリングされます。同時に、各サンプルの密度、MLE、C2STスコアが評価され、それらの平均と標準偏差が報告されます。結果はターミナルに表示され、サンプルと詳細な評価結果は./eval/report_runs/<実験名>/<データセット名>/に配置されます。

## 追加の忠実度メトリクス評価（$\alpha$-精度と$\beta$-リコールスコア）
追加の忠実度メトリクス（$\alpha$-精度と$\beta$-リコールスコア）でTabDiffを評価するには、まず前のコマンドでサンプルを生成したことを確認する必要があります。次に、`synthcity`環境に切り替える必要があります（synthcityパケットはメイン環境と競合するため）：
```bash
conda activate synthcity
# または UVを使用している場合
source .venv-synthcity/bin/activate  # Linux/Mac
# .venv-synthcity\Scripts\activate    # Windows
```
次に、以下のコマンドでメトリクスを評価します：
```bash
python eval/eval_quality.py --dataname <データセット名>
```

同様に、結果はターミナルに表示され、./eval/report_runs/<実験名>/<データセット名>/に追加されます。

## データプライバシーの評価（DCRスコア）
DCRスコアというプライバシーメトリクスを評価するには、まずすべてのモデルを再トレーニングする必要があります。このメトリクスでは、トレーニングデータとテストデータの等分割が必要です（初期分割は90/10の比率を使用しています）。等分割で再トレーニングするには、トレーニングコマンドを実行し、```<データセット名>```に`_dcr`を追加します：
```bash
python main.py --dataname <データセット名>_dcr --mode train
```

次に、同じ`_dcr`サフィックスを使用してDCRでモデルをテストします：
```bash
python main.py --dataname <データセット名>_dcr --mode test --report --no_wandb
```

## クラシファイアフリーガイダンス（CFG）による欠損値の補完
現在の実験にはターゲット列の補完のみが含まれていますが、[unified_ctime_diffusion.py](./tabdiff/models/unified_ctime_diffusion.py)の```sample_impute()```にある実装は、異なるデータ型を持つ複数の列の補完をサポートしているはずです。

### ガイダンスモデルのトレーニング
クラシファイアフリーガイダンス（CFG）を有効にするには、まず`--y_only`フラグを使用してトレーニングコマンドを実行し、ターゲット列に対して無条件のガイダンスモデルをトレーニングする必要があります：
```bash
python main.py --dataname <データセット名> --mode train --y_only
```

### 補完されたテーブルのサンプリング
トレーニングされたガイダンスモデルを使用して、`--impute`フラグを使用してテストコマンドを実行し、欠損しているターゲット列を補完できます：
```bash
python main.py --dataname <データセット名> --mode test --impute --no_wandb
```
これにより、デフォルトで50の補完されたテーブルがランダムに生成され、./impute/<データセット名>/<実験名>に保存されます。

### 補完の評価
次のコマンドを実行して、補完の品質を評価できます：
```bash
python eval_impute.py --dataname <データセット名>
```

## ライセンス

この作品はMITライセンスの下でライセンスされています。

## 謝辞
このリポジトリは、以前の作品であるTabSynの[[コードベース]](https://github.com/amazon-science/tabsyn)をベースにしています。Hengruiに感謝します！

## 引用
研究に役立つと思われる場合は、私たちの作品を引用することを検討してください！
```
@inproceedings{
shi2025tabdiff,
title={TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation},
author={Juntong Shi and Minkai Xu and Harper Hua and Hengrui Zhang and Stefano Ermon and Jure Leskovec},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=swvURjrt8z}
}
```
## 連絡先
問題が発生した場合は、このGitHubリポジトリに課題を提出してください。

論文に関する質問がある場合は、[minkai@stanford.edu](minkai@stanford.edu)のMinkaiまたは[shisteve@usc.edu](shisteve@usc.edu)のJuntongに連絡してください。