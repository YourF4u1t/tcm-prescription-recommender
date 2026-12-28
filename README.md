# 中药处方推荐

给定一组症状编号，模型从 805 味候选中药中选出 5 味。每条输入对应一条处方记录，输出按推荐分数从高到低排列的药物编号。

本仓库包含模型实现、训练与推断代码、参数配置和文件校验清单。**原始数据和预训练模型未随仓库发布。** 克隆后可以用下方的小例子查看症状编码过程。复现完整预测需要另外准备[数据与模型文件](#数据与模型文件)。

## 模型如何工作

1. **表示症状。** 每个症状组合表示为 390 维编号指示向量和 512 维名称语义向量，两者分别归一化后拼接。相同的症状组合只需计算一次。
2. **为每味药打分。** 基础分支结合历史用药分布、整方模型的名次投票和分段趋势。它根据症状组合出现的频次调整首味药预测的权重，并单独估计多症状记录中各症状对用药的贡献。
3. **按整张处方训练多个模型。** 药物集合完全相同的记录划为一组。每个模型独立为各组抽取正权重，训练期间保持不变。8 个模型各训练 8 轮，再对归一化的预测取平均。
4. **选出前五名。** 基础分支占 90%，整方集成占 10%。对 805 味药融合打分后取前五名，同分时优先选择编号较小的药物。

## 快速示例

使用 Python 3.12 和 CPU。在仓库根目录安装依赖。以下命令适用于 macOS 和 Linux。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

下面用两条编号顺序不同的记录和模拟的名称向量演示编码。两条记录包含相同的症状，因此共享一个 902 维向量。

```python
import torch
from source.data import issued_queries
from source.features import set_features

records = {101: [3, 7], 102: [7, 3]}
query = issued_queries(records, records.keys())
vectors = torch.eye(390, 512)
features = set_features(query.combos, vectors)

print(query.combos)           # [(3, 7)]
print(features.shape)         # torch.Size([1, 902])
print(query.inverse.tolist()) # [0, 0]
```

## 数据与模型文件

完整推断使用固定的输入文件和模型参数。[checksums.json](checksums.json) 列出了每个文件的相对路径与 SHA256 校验值。

| 所需文件 | 来源与放置位置 |
| --- | --- |
| 处方数据与名称向量 | 使用《WEB搜索与推荐系统导论》中药处方推荐实验提供的原始数据。将 `--course-dir` 指向同时包含 `data/` 和 `features/` 的目录。 |
| 模型权重、校准曲线和预计算分数 | 使用项目作者单独提供的 `models/` 目录，将其放在 `reproduce.py` 同级。仓库未提供公开下载链接。 |

例如，数据目录为 `/path/to/dataset` 时，应有以下文件。

```text
/path/to/dataset/
├── data/
│   ├── items.csv
│   ├── symptoms.csv
│   ├── train_interactions.csv
│   ├── user_features.csv
│   └── test.csv
└── features/
    ├── herb_bge.npz
    └── symptom_bge.npz
```

根目录的 `models/` 存放模型参数和分数，[`source/models/`](source/models/) 存放网络定义。程序启动时会核对全部输入文件，请保留原始文件的编码和换行格式。

## 生成预测

将命令中的示例路径替换为数据目录的实际路径。

```sh
python -I -B reproduce.py --course-dir /path/to/dataset --output submission.csv
```

默认流程读取预计算的基础分数并运行 8 个整方模型。程序校验预测结果后写出 UTF-8 BOM 编码的 CSV。`user_id` 为记录编号，`item_ids` 为含 5 个不同药物编号的 JSON 数组。若输出文件已存在，请指定新文件名。

还可以在同一命令后添加以下选项。两者均依赖完整的 `models/` 目录，以便逐项核对重建结果。

- `--rebuild-base` 从上游分数 `models/prior.npz` 和网络检查点重建基础分支。
- `--retrain-committee` 使用训练记录和固定随机种子重新训练 8 个整方模型。

## 代码结构

| 文件 | 功能 |
| --- | --- |
| `reproduce.py` | 命令行入口、输入校验、融合与预测文件导出 |
| `config.json` | 模型参数、融合权重和随机种子 |
| `checksums.json` | 数据、模型和输出的校验值 |
| `source/data.py` | 读取数据、建立症状组合索引、生成 CSV |
| `source/features.py` | 拼接症状与语义特征 |
| `source/models/` | 环境网络、整方混合网络、随机药序解码器 |
| `source/ranking.py` | 排名投票、基础分支融合与首味药修正 |
| `source/trend.py` | 训练记录的分段趋势估计 |
| `source/attribution.py` | 多症状用药归因 |
| `source/committee.py` | 整方分组加权训练与成员预测聚合 |
