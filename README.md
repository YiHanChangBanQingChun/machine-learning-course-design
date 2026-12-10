# Omniglot 单样本学习

项目在 Omniglot 上复现 Koch 的孪生网络，实现对比损失、三元组损失和常规分类网络。任务 1–3 与任务 4 的方式 1 在新字符上做 20-way 1-shot 识别。任务 4 的方式 2 直接预测 1,623 个已知字符类别，ViT 扩展沿用该协议比较骨干与训练方案。[课程任务与实现核对](course-audit.md)

[项目结构](#项目结构) · [环境与数据](#环境与数据) · [运行和归档](#运行和归档) · [批量复现](#批量复现) · [任务 1 Koch 论文复现](#任务-1-koch-论文复现) · [任务 2 对比损失孪生网络](#任务-2-对比损失孪生网络) · [任务 3 三胞胎网络](#任务-3-三胞胎网络) · [任务 4 常规分类网络](#任务-4-常规分类网络) · [ViT 骨干对照](#vit-骨干对照) · [任务 5 分析正文](docs/analysis.md) · [课程实验报告](docs/Omniglot手写字符识别与小样本学习实验报告-3.md)

## 项目结构

| 模块 | 命令入口 | 源码与配置 |
| --- | --- | --- |
| 任务 1 · Koch 复现 | `omniglot task1` | [task1/](src/omniglot_learning/task1/) · [预设](configs/task1/) · [历史与专项配置](configs/task1/experiments/) |
| 任务 2 · 对比损失 | `omniglot task2` | [task2/](src/omniglot_learning/task2/) · [预设](configs/task2/) |
| 任务 3 · 三元组损失 | `omniglot task3` | [task3/](src/omniglot_learning/task3/) · [预设](configs/task3/) |
| 任务 4 · 常规分类 | `omniglot task4` | [task4/](src/omniglot_learning/task4/) · [预设](configs/task4/) |
| 任务 4 扩展 · ViT | `omniglot task-t` | [task_t/](src/omniglot_learning/task_t/) · [实验配置](configs/task-t/) |
| 任务 5 · 分析与讨论 | `omniglot task5` | [task5/](src/omniglot_learning/task5/) · [分析正文](docs/analysis.md) |
| 同字母表 20-way 1-shot 扩展 | `omniglot experiment` | [experiment/](src/omniglot_learning/experiment/) · [实验记录](src/omniglot_learning/experiment/EXPERIMENTS.md) |

`omniglot` 按任务名分发到各自的 `cli.py`。`config.py` 读取配置，`model.py` 定义网络，`experiment.py` 组织训练和评估。数据划分、采样、CNN 编码器和评估工具由 [common/](src/omniglot_learning/common/) 共享。批量复现入口位于 [script/run_experiments.sh](script/run_experiments.sh)，任务 2–4 的补充预设位于 [script/script-cfg/](script/script-cfg/)。

TOML 内的数据和运行路径仍相对于项目根目录解析。旧命令里的预设路径（例如 `--config configs/task2.toml`）会定位到对应的新文件。如果原位置有自定义文件，则优先读取该文件。

结果和训练成本见 [AGENTS.md](AGENTS.md)，后续对照与完成状态见 [todos.md](todos.md)。[course-audit.md](course-audit.md) 对照作业要求和实现，[reference.md](reference.md) 汇总各任务对应的论文。

## 环境与数据

需要 Python 3.11 或更新版本。从项目目录的上一级执行对应的进入命令。已有环境可直接激活。以下示例在项目根目录创建虚拟环境。

**macOS · zsh**

```zsh
cd machine-learning-course-design
python3 -m venv .venv
source .venv/bin/activate
```

**Windows 11 · PowerShell**

```powershell
Set-Location .\machine-learning-course-design
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

用 CUDA 训练时，先在该环境安装 CUDA 版 PyTorch，安装后用 `python -c "import torch; print(torch.cuda.is_available())"` 确认输出为 `True`。

**安装项目命令**

新建的空环境用 `python -m pip install -e .` 安装项目和依赖。已有 PyTorch 等项目依赖及 setuptools 时可用以下安装命令。从其他目录迁入项目后，在原环境中从新目录重新执行可编辑安装，以更新 CLI 指向。

```text
python -m pip install -e . --no-deps --no-build-isolation
omniglot --help
omniglot task1 --help
omniglot task-t --help
```

后续打开新终端，回到项目目录并激活同一环境即可。也可将示例中的 `omniglot` 换成 `python -m omniglot_learning`。未安装项目时，zsh 在命令前加 `PYTHONPATH=src`，PowerShell 先设置 `$env:PYTHONPATH = 'src'`。旧版 `omniglot-learning`、`omniglot-contrastive`、`omniglot-triplet`、`omniglot-classifier`、`omniglot-analysis` 和各任务的模块入口仍可执行。

**Omniglot 数据**

解压作者发布的两份数据到 `data/omniglot-py/`。该目录下应直接包含 `images_background/` 和 `images_evaluation/`，各自按字母表、字符目录存放 PNG。[背景集](https://github.com/brendenlake/omniglot/blob/master/python/images_background.zip) · [评估集](https://github.com/brendenlake/omniglot/blob/master/python/images_evaluation.zip)

任务 1–3 和任务 4 的方式 1 沿用 Koch 等的 30／10／10 个字母表划分。讲义所说的 40 个背景字母表包括公开数据 `images_background` 的 30 个训练字母表和 `images_evaluation` 中的 10 个验证字母表。`images_evaluation` 中另有讲义列出的 10 个固定测试字母表。每个字母表先选一组书写编号，整套字符共用。训练选择编号 01–12，验证选择 13–16，测试的四个编号由该表的两轮 Lake 题确定。公开 PNG 的编号用于表内书写者分组，跨字母表的真实参与者身份无法从编号确认。[讲义任务 1 摘录](docs/mission-2.md) · [Koch 等 §4.1–4.3](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf#page=5)

任务 1–3 和任务 4 方式 1 各用 320 次固定验证查询。新版任务 1 的验证组独立抽取字母表，任务 2、3 和任务 4 方式 1 沿用按字母表轮流抽样的验证题。正式测试共用 Lake 的 20 组公开轮次，每组 20 次查询、20 类各一张候选，共 400 次查询。[协议核对](course-audit.md#2026-12-03--任务-1-与-koch-原流程逐项核对) · [Lake 官方评估包](https://github.com/brendenlake/omniglot/blob/master/python/one-shot-classification/all_runs.zip)

## 运行和归档

1. 在项目根目录运行 `omniglot <任务> [运行选项] <阶段> [阶段选项]`。先用 `inspect` 核对数据划分和模型设置。任务 1–4 及 ViT 的 `--config`、`--seed`、`--device` 和 `--project-root` 写在阶段前，`--resume` 等具体阶段的选项写在阶段后。
2. `train` 新建带时间戳的运行目录，可用 `--run-prefix` 指定新目录前缀。任务 1–3 与任务 4 方式 1 按固定 320 次查询选模，任务 4 方式 2 及 ViT 按 6,492 张图的闭集验证准确率选模。
3. 用相同配置运行 `evaluate`，需要时通过 `--run-dir` 定位归档。测试评估使用验证选中的权重。两种评估协议的准确率分别报告。
4. `figures` 从相应运行目录导出图表。跨设备复制运行时一并保留配置、数据划分、检查点、日志和评估输出。

| 归档文件 | 内容 |
| --- | --- |
| `config.json`、`environment.json`、`split.json` | 实验设置、实际设备与训练精度、数据划分与指纹 |
| `checkpoint.pt`、`history.csv` | 续训状态与验证最优权重、逐轮指标与耗时 |
| `validation.json` | 支持该文件的任务在训练后记录最佳轮次及验证指标。任务 1 的验证记录见历史日志和检查点 |
| `metrics.json`、`predictions.json`、`figures/` | 正式测试汇总、逐样本预测、诊断图 |

训练数据和 `runs/` 由 Git 忽略。克隆后按[数据说明](data/omniglot-py/README.md)准备原图。评估、出图、续训和旧批次所需的已有运行可复制到对应的 `runs/` 路径。项目安装后可用 `python -m unittest discover -s tests -v` 检查数据、模型与配置。

### 批量复现

从仓库根目录在 Bash 中执行，也可从其他目录用脚本绝对路径启动。脚本优先使用 `OMNIGLOT_PYTHON`，再使用已激活环境、原 `omniglot` Conda 环境或 PATH 中的 Python。设置 `OMNIGLOT_DEVICE=mps` 可沿用课程大部分对照的设备，默认 `auto`。名称含 `cuda`、`paper` 的专项批次使用 CUDA。

| 参数 | 覆盖范围 |
| --- | --- |
| `report` | 任务 1–4 的五组报告代表运行 |
| `course` | 课程版任务 1 主组、任务 2–4 的完整对照与十组 ViT |
| `task1`、`task1-layouts` | 课程 90k 主组与早期布局、短训练、仿射配置 |
| `task1-cuda`、`task1-paper-grid` | 报告中的六组 CUDA 对照，以及论文三档配对预算 × 两档增强设置 |
| `task2`、`task2-paper` | 三种子 × 三配对池 × 三间隔、跨编号负对、固定 L2 复评和原尺寸对照，另可选原尺寸 AMP 网格 |
| `task3`、`task3-paper` | 三种子固定采样、A/B/C 两种子对照、补充间隔及原尺寸 AMP |
| `task4`、`task4-paper` | CNN 两种划分，两档衰减与三个种子，另可选原尺寸 AMP |
| `task-t` | ViT 十组入口、读出、训练配方、容量、延长训练与 81×81 优化对照 |
| `experiment` | 同字母表的三组扩展，按已锁定的四直角视图做正式测试，另存单视图诊断 |
| `task5` | 读取已有归档，生成综合图件与统计 |

```bash
bash script/run_experiments.sh --help
bash script/run_experiments.sh report
bash script/run_experiments.sh task3
```

默认将新批次存到 `runs/reproduction/course/`，也可设置 `OMNIGLOT_BATCH_DIR`。课程任务逐组训练、测试和出图，各阶段使用该次创建的同一归档。中断后用同一命令恢复已保存的检查点，换参数或做另一批独立实验时指定新目录。ViT 延长组需要平移基线实际跑满 200 轮。

要从新训练归档重新生成完整报告图，在同一批次目录分别执行 `course` 和 `task1-cuda`，再显式传入该批次目录。历史图仍可用原 `runs/` 下的归档复现。跨设备重新训练的准确率和耗时会随环境变化。

```bash
bash script/run_experiments.sh task5 --runs-dir runs/reproduction/course \
    --output-dir runs/reproduction/course-report
```

已有指定基线时，下面各任务保留了只补跑部分对照的脚本。

### Win11 任务 2–4 的 81×81 批量对照

在 Windows PowerShell 5.1 的项目目录运行。所有组合使用 seed 42、CUDA FP16 AMP，依次执行训练、正式评估和出图。默认执行前七组，100k 三元组可单独选择。[批跑脚本](script/run_task234_paper81_win11.ps1)

```powershell
Set-Location 'D:\remote_dev\machine-learning-course-design'
git switch codex/task1-rtx2050
git pull --ff-only origin codex/task1-rtx2050
$runner = '.\script\run_task234_paper81_win11.ps1'
& $runner -List
& $runner
# 单独运行可选的 100k 组
& $runner -Case task3-100k-affine
```

日志和归档写到 `runs/reproduction/task234-paper81-win11/seed-42/`。重跑同一命令会续训、补做缺失阶段，并跳过已完成阶段。`runs/` 由 Git 忽略，拉取本次更新保留已有归档。若 CUDA 环境的解释器不在默认位置，可用 `-Python` 指定。

| 组合 | 每轮训练记录 | RTX 2050 估计每轮 |
| --- | ---: | ---: |
| `task4-one-shot` | 11,568 张 | 8–15 秒 |
| `task4-one-shot-affine` | 104,112 张 | 55–90 秒 |
| `task4-closed-set` | 19,476 张 | 14–30 秒 |
| `task4-closed-set-affine` | 175,284 张 | 1.5–2.5 分钟 |
| `task2-150k` | 150,000 对 | 2.5–4 分钟 |
| `task2-150k-affine` | 1,350,000 对 | 20–27 分钟 |
| `task3-75k-affine` | 675,000 个三元组 | 17–23 分钟 |
| `task3-100k-affine`（可选） | 900,000 个三元组 | 23–30 分钟 |

估计以任务 1 的 81×81、150k 加八份仿射组实测中位 1,379 秒为参照，按每轮单图编码量换算，并考虑验证和逐轮重采样。各组若训练 50 轮，默认七组约需 35–50 小时。实际轮数由验证早停决定。

任务 2 的两组使用相同的共享锚图基础配对和间隔 `1.5`。任务 3 保留逐轮随机重采样及间隔 `0.5`。两种任务 4 配方各自固定，增强组只在训练集增加八份仿射副本。任务 2、3 及任务 4 方式 1 保留原 400 题 20-way 评估。任务 4 方式 2 在 6,492 张原测试图上报告 Top-1（`classification_accuracy`）和平均交叉熵（`cross_entropy`）。

### Win11 任务 2、3 验证优化对照

这组在已归档的 81×81 方案上继续对照，固定 seed 42、batch 128、CUDA AMP、训练划分、320 道验证题和 400 道正式测试题。保留任务 2 的对比损失与间隔 1.5，以及任务 3 的三元组损失、逐轮重采样与间隔 0.5。两者继续使用最近邻。课内 28×28 预设可照常运行。

| 组合 | 检验的问题 | 预计轮时 |
| --- | --- | ---: |
| `task2-150k-affine-batch-validation` | 原 150k＋8 训练配方，每 2,637 批及轮末验证，检查第一个整轮之前是否有更好的权重 | 约 24 分钟 |
| `task2-150k-affine-wd5e4` | 使用同样的验证节奏，只将 SGD 权重衰减从 1e-4 提到 5e-4，检验更强正则化能否改善验证 | 约 24 分钟 |
| `task3-135k-affine4` | 从 75k＋8 换成 135k＋4，两组均为 675,000 个有效三元组，检验同预算下增加基础组合的效果 | 约 18 分钟 |
| `task3-100k-affine`（可选） | 沿用八份仿射，每轮从 675,000 增至 900,000 个三元组，比较扩量及相应的额外更新 | 约 23–25 分钟 |

轮时按已归档的 Win11 高预算实验估算。任务 2 继续按整轮调整学习率、动量和检查早停，轮内验证也可以选出正式测试的权重。 `history.csv` 保留轮末曲线，`batch_validation.csv`、`metrics.json` 的 `best_batch` 及新增图件用于精确定位所选权重。续训从最近完成的整轮恢复。对照以验证集表现选优。任务 1 的 83.00% 可用于相同 Lake 测试题的参照，两任务的验证题抽样方式各自沿用原协议。

原 81×81 同预算对照中，任务 1 为 332/400，任务 2 为 326/400。任务 2 相对任务 1 转对 29 道、转错 35 道，按字母表配对置换 p=0.59375。现有结果支持继续检查训练设置，任务间排序仍有不确定性。

```powershell
$runner = '.\script\run_task23_optimization_win11.ps1'
& $runner -List
& $runner -Case task2-150k-affine-batch-validation
```

直接运行 `& $runner` 会依次完成前三组。用 `-Case task3-100k-affine` 运行可选扩量组。归档写入 `runs/reproduction/task23-optimization-win11/seed-42/`，各组依次训练、评估和出图。[批跑入口](script/run_task23_optimization_win11.ps1)

### Win11 任务 2、3 精修对照

2026-12-07 通过 SSH 检查正在运行的旧优化批次（`runs/reproduction/task23-optimization-win11/seed-42/task2-150k-affine-batch-validation`）：第 1 轮末（累计 10,547 批）验证恰为 75.00%，第 2–9 轮回落到 60–65%，2,637 批粒度的轮内验证也没有找到更高的更早权重。可见任务 2 的主要问题不是选模粒度，而是**同一批 1.35M 配对在整个运行中重复使用**：第一个整轮后即开始过拟合。任务 3 的每轮三元组本就重采样，但验证只在轮末进行，峰值可能落在轮内。

本批固定 seed 42、batch 128、CUDA AMP、训练划分、320 道验证题和 400 道正式测试题，保留任务 2 的对比损失与间隔 1.5、任务 3 的三元组损失与间隔 0.5 及逐轮重采样，只用最近邻测试。

| 组合 | 检验的问题 | 预计轮时 |
| --- | --- | ---: |
| `task2-150k-affine-epoch-random` | 每轮重新采样 150,000 个基础对并重建八份仿射（每轮 1.35M 对），每 1,319 批轮内验证；检验数据重采样能否延后过拟合并提高验证峰值 | 约 26 分钟 |
| `task2-150k-affine-epoch-random-wd5e4` | 同一配方上只把权重衰减从 1e-4 提到 5e-4，比较同样重采样下的正则化收益 | 约 26 分钟 |
| `task3-75k-affine-batch-validation` | 75k＋8 原配方，每 1,318 批及轮末验证，允许轮内权重入选；检查峰值是否落在轮内 | 约 18 分钟 |
| `task3-100k-affine-batch-validation`（可选） | 每轮从 675,000 增至 900,000 个三元组，并保留轮内验证，检验扩量收益 | 约 24 分钟 |
| `task3-margin075-batch-validation`（可选） | 间隔从 0.5 改为 0.75，其余同轮内验证组 | 约 18 分钟 |
| `task3-135k-affine4`（可选） | 与旧队列相同的 135k＋4 样本构成对照 | 约 18 分钟 |

任务 2 的精修组把训练上限设为 60 轮、早停耐心 12 轮；任务 3 各精修组同样 60 轮上限、耐心 12 轮。旧配置的归档字段和检查点签名保持不变：任务 2 仅在 `pair_sampling = "epoch_random"` 时记录该字段，任务 3 仅在 `validation_interval_batches` 非零时记录。任务 2 的 `history.csv` 增加 `pair_sampling_seconds`，任务 3 的 `history.csv` 增加 `intra_validation_seconds`；两任务都可用 `batch_validation.csv` 和 `metrics.json` 的 `best_batch` 定位所选权重，任务 3 新增轮内验证图。

**2026-12-08 回填结果。** 三个默认组都已完成训练、评估和出图。任务 2 的逐轮重采样组和第 2 组权重衰减分别为 317/400（79.25%）和 316/400（79.00%），均低于固定池的 326/400；两者的最佳权重仍在第 1 轮，第 2 轮起验证回落到 63–70%。逐题 McNemar p 分别为 0.2529 和 0.2203，差异不显著。任务 3 的轮内验证组为 352/400（88.00%）、验证 266/320（83.125%），比旧 75k 组的 349/400 多 3 题，逐题 p=0.7608；最佳权重首次落在第 24 轮内的累计 122,620 批。任务 2 仍低于任务 1 的 332/400（83.00%）。说明任务 2 的瓶颈不是配对复用或权重衰减，而是对比损失 + CNN 骨干的表征质量；任务 3 的轮内验证方向可复验。

对照表：

| 运行目录 | 配置 | 最佳验证 | 正式测试 | 训练状态 | 相对旧归档 |
| --- | --- | ---: | ---: | --- | --- |
| `task23-refinement-win11/seed-42/task2-150k-affine-epoch-random/run_20261207-060813` | 150k＋8、逐轮重采样、每 1,319 批验证 | 73.44%（235），第 1 轮最佳批次 9,233 | 79.25%（317） | 第 13 轮早停；19,157 秒 | 固定池 326/400；仅新组对 20、仅旧组对 29，p=0.2529 |
| `.../task2-150k-affine-epoch-random-wd5e4/run_20261207-215800` | 同上 + wd 5e-4 | 75.31%（241），最佳批次 5,276 | 79.00%（316） | 第 13 轮早停；19,535 秒 | 仅新组对 22、仅旧组对 32，p=0.2203 |
| `.../task3-75k-affine-batch-validation/run_20261207-112811` | 75k＋8、间隔 0.5、每 1,318 批验证 | 83.125%（266），第 24 轮内批次 122,620 | 88.00%（352） | 第 36 轮早停；37,756 秒 | 旧 75k 组 349/400；仅新组对 23、仅旧组对 20，p=0.7608 |
```powershell
Set-Location 'D:\remote_dev\machine-learning-course-design'
git switch codex/task1-rtx2050
git pull --ff-only origin codex/task1-rtx2050
$runner = '.\script\run_task23_refinement_win11.ps1'
& $runner -List
& $runner -Case task2-150k-affine-epoch-random   # 先跑单组验证队列
& $runner                                       # 默认三组：两个任务 2 重采样组和任务 3 轮内验证组
```

归档写入 `runs/reproduction/task23-refinement-win11/seed-42/`，重跑同一命令会续训并跳过已完成阶段。可选组用 `-Case task3-100k-affine-batch-validation`、`-Case task3-margin075-batch-validation`、`-Case task3-135k-affine4` 单独运行。旧优化批次仍在跑时，先在该 PowerShell 窗口按 Ctrl+C 停止队列（已完成的整轮检查点可续训），再运行新批次，避免两批同时占用 RTX 2050。默认三组约需 20–24 小时，实际轮数由早停决定。

Win11 不能直连 GitHub 时，用增量 bundle 快进：Mac 侧 `git bundle create /tmp/mlcd.bundle <旧提交>..codex/task1-rtx2050` 并 `scp` 到 Win11，Windows 侧 `git fetch D:\remote_dev\mlcd.bundle codex/task1-rtx2050` 后 `git merge --ff-only FETCH_HEAD`。2026-12-07 已用这种方式把 Win11 分支从 9c5e183 快进到 d7cb2c8，并在 Win11 上核对 `run_task23_refinement_win11.ps1 -List` 正常列出六个组合。


### Win11 任务 2、3 的 Transformer 骨干对照

2026-12-08 回填的精修结果说明，任务 2 的逐轮重采样和权重衰减没有超过固定池（317／316 对 326），任务 2 仍低于任务 1（81.50% 对 83.00%），而任务 3 的轮内验证已到 352/400（88.00%）。任务 4 方式 1 使用同一套 81×81 unshuffle ViT 编码器做分类训练＋特征最近邻达到 90.00%（另一协议）。因此本批为任务 2、3 增加可选的 Transformer 骨干：保持任务 2 的对比损失与 margin 1.5、任务 3 的三元组损失与 margin 0.5、320 道验证题、400 道 Lake 测试和最近邻测试不变，只更换共享编码器。

实现保持旧接口不变：`ContrastiveSiamese` 与 `TripletNetwork` 在 ViT 布局下使用 `VisionTransformerBackbone`，否则沿用原 CNN 骨干；任务 2／3 配置的 `architecture` 允许受支持的 ViT 布局，`image_size` 自动解析，ViT 的 `embedding_dim` 固定为 128；任务 2／3 的架构图在 ViT 时改用共享编码器图。旧 CNN 配置的快照和检查点签名不变，全量 115 项测试通过。[任务 2 ViT 配置](configs/task2/vit81_affine.toml) · [28×28 筛选配置](configs/task2/vit28_affine.toml) · [任务 3 ViT 配置](configs/task3/vit81_affine.toml)

| 组合 | 编码器与训练规模 | 目的 | 预计轮时／总时 |
| --- | --- | --- | ---: |
| `task2-vit28-affine` | 28×28 ViT，30k＋8 固定配对，60 轮上限、耐心 10，每 500 批轮内验证 | 低成本筛选 Transformer 对比学习是否值得扩展到 81×81 | 约 2–4 分钟／2–4 小时 |
| `task2-vit81-affine` | 81×81 unshuffle ViT，其余同上，目标超过任务 1 的 332/400 | 任务 2 主组 | 约 5–10 分钟／5–10 小时 |
| `task3-vit81-affine`（可选） | 81×81 unshuffle ViT，30k＋8 逐轮重采样三元组，margin 0.5，60 轮上限、耐心 10 | 任务 3 的 ViT 对照组 | 约 8–15 分钟／8–15 小时 |

三组共用 seed 42、batch 128、学习率 0.05、每轮 ×0.99、动量 0.5→0.9、权重衰减 5e-4。默认批次目录 `runs/reproduction/task23-vit-win11/seed-42/`，入口为 [script/run_task23_vit_win11.ps1](script/run_task23_vit_win11.ps1)，默认先跑 28×28 筛选组、再跑 81×81 主组。28×28 组先与任务 2 CNN 的验证 69.38%（222/320）比较：若明显更低，可只保留诊断记录并取消 81×81 主组；81×81 组以 320 道验证题选模，正式测试用于回填。

```powershell
$runner = '.\script\run_task23_vit_win11.ps1'
& $runner -List
& $runner                                    # 默认：task2-vit28-affine → task2-vit81-affine
& $runner -Case task2-vit28-affine           # 只跑 28×28 筛选
& $runner -Case task2-vit81-affine           # 直接跑 81×81 主组
& $runner -Case task3-vit81-affine           # 可选的任务 3 ViT 组
```

2026-12-08 已通过增量 bundle 把 Win11 同步到 `ff96755`，`run_task23_vit_win11.ps1 -List` 正常列出三个组合。28×28 筛选组先运行；若其验证明显低于任务 2 CNN 的 69.38%（222/320），可只保留诊断记录并取消 81×81 主组。
### 多种子复测与配对统计

在项目根目录运行批处理，按原配置补齐任务 2 的 30k／90k、任务 3 的固定随机间隔 0.2／0.5，以及任务 4 方式 1 的两档权重衰减。批处理在 Mac MPS 上依次执行训练、正式测试和制图，沿用历史 seed 42 及任务 3 的 seed 43 归档。十组新增运行和三阶段日志写入 `runs/course-seed-repeat/`。中断后可用相同命令续接已保存的检查点。

```zsh
bash script/run_course_seed_repeat.sh

omniglot task5 compare-predictions \
  runs/task2_course-margin-1.5_20261120-182519 \
  runs/task2_course_90k-margin-1.5_20261121-090927
```

第二条命令读取两个已有的正式测试归档，输出两组的 Wilson 95% 区间、逐题变化、精确 McNemar p 值及按字母表交换模型的配对 p 值。[统计口径与完整结果](course-audit.md#测试不确定性与配对复测)

### 课程报告采用的配置

以下四个显式预设用于复现报告主表，历史 course 入口仍用于基线和消融。表内归档是报告引用的 seed 42 运行。选择依据见实验记录。用相同 TOML 可继续执行 evaluate 和 figures，复跑会生成独立目录。[采用依据与任务 5 配对比较](AGENTS.md#课程报告采用的配置)

| 主表项 | 采用设置 | 复跑配置 | seed 42 最佳验证 | seed 42 正式测试 | 代表运行 |
| --- | --- | --- | --- | --- | --- |
| 任务 2 | 90k 无增强，原负对采样，间隔 1.5 | [TOML](configs/task2/report.toml) | 69.38%（222/320） | 76.00%（304/400） | [归档](runs/task2_course_90k-margin-1.5_20261121-090927/metrics.json) |
| 任务 3 | 逐轮重采样 B，30k 无增强，间隔 0.5 | [TOML](configs/task3/report.toml) | 85.00%（272/320） | 86.50%（346/400） | [归档](runs/task3_course_seed42_epoch_random-margin-0.5_20261122-215107/metrics.json) |
| 任务 4 方式 1 | 欧氏最近邻，权重衰减 5e-4 | [TOML](configs/task4/report_one_shot.toml) | 76.56%（245/320） | 71.25%（285/400） | [归档](runs/task4/course-wd-5e-4/one-shot_20261121-133119/metrics.json) |
| 任务 4 方式 2 | 闭集直接分类，权重衰减 5e-4 | [TOML](configs/task4/report_closed_set.toml) | 71.95%（4,671/6,492） | 71.03%（4,611/6,492） | [归档](runs/task4/course-wd-5e-4/closed-set_20261121-133337/metrics.json) |

```zsh
omniglot task2 --config configs/task2/report.toml train
omniglot task3 --config configs/task3/report.toml train
omniglot task4 --config configs/task4/report_one_shot.toml train
omniglot task4 --config configs/task4/report_closed_set.toml train
```

任务 5 的 20-way 比较使用任务 3 的 B 组。seed 42 同一套 400 题中，B 为 346/400，任务 2 为 304/400，McNemar p=1.97×10⁻⁶。方式 2 在独立的闭集表中报告。

## 任务 1 Koch 论文复现

### 选择运行入口

| 名称 | 怎么选 | 输入与网络 | 默认预算与目录 |
| --- | --- | --- | --- |
| **course** | `--profile course`，省略入口时也使用它 | 图像缩放到 28×28，使用 `spatial28`，末层特征图为 256×3×3 | 30k 无增强，最多 200 轮。目录前缀为 `runs/task1_course` |
| **course32** | `--profile course32` | 32×32 的课程尺寸对照，通道与卷积布局同 `course`，末层特征图为 256×4×4 | 30k 无增强，默认批量读取图像对。用 `--variant 150k` 启动 150k 无增强 |
| **paper81** | `--profile paper81` | 图像缩放到 81×81，沿用 Koch 图 4 的有效卷积和池化，末层特征图为 256×3×3 | 150k 无仿射，目录前缀为 `runs/task1_paper81/150k` |
| **paper** | `--profile paper` | 保留原生 105×105，按论文图 4 使用 10／7／4／4 的有效卷积，末层特征图为 256×6×6 | 30k 无增强，最多 200 轮。目录前缀为 `runs/task1_paper/30k` |
| **spatial** | `--config configs/task1/experiments/spatial.toml` | 与当前 `course` 使用同一个 `spatial28` 网络 | 历史 30k 空间布局对照，最多 30 轮。目录前缀为 `runs/task1_spatial` |

日常课程实验用 `course`，复现 Koch 等（2015）的原尺寸网络用 `paper`。需要复核旧 `spatial` 权重时，使用对应 TOML。更早的 28×28 初版 `valid28` 可通过 [baseline.toml](configs/task1/experiments/baseline.toml) 查阅。[课程配置](configs/task1/course.toml) · [论文配置](configs/task1/paper.toml) · [历史 spatial 配置](configs/task1/experiments/spatial.toml)

任务 1 各预设的新运行按 Koch 附录构造共享锚图的正负对，并对每组 one-shot 验证独立抽取字母表。训练使用逐层 SGD 参数组与参数更新量动量。逐层参数、验证题单和书写编号使用本地重建设置。[任务 1 核对](course-audit.md#2026-12-03--任务-1-与-koch-原流程逐项核对)

### 检查、训练、评估和出图

对同一次实验续训、评估或出图时，沿用训练时的配置及选项。

**课程作业 · 28×28，90k 无增强**

```text
omniglot task1 --profile course --variant 90k inspect
omniglot task1 --profile course --variant 90k train
omniglot task1 --profile course --variant 90k evaluate
omniglot task1 --profile course --variant 90k figures
```

**Windows CUDA · 论文版 105×105，90k 无增强，FP16 AMP**

```powershell
omniglot task1 --profile paper --variant 90k --amp inspect
omniglot task1 --profile paper --variant 90k --amp train
omniglot task1 --profile paper --variant 90k --amp evaluate
omniglot task1 --profile paper --variant 90k --amp figures
```

- `inspect` 检查数据、输入尺寸、每轮有效训练对数及输出目录前缀。默认有 320 次验证查询和 400 次测试查询。
- `train` 打印实际设备和运行目录。默认最多 200 轮，验证 one-shot 准确率连续 20 轮未提高即早停。第一行轮次指标在完成首轮训练和验证后打印。
- 训练结束后运行 `evaluate`。它读取验证最优权重，执行固定的 400 次 20-way 测试和默认 10,000 对同类／异类测试。有评估结果后运行 `figures` 生成 SVG 和 300 dpi PNG。

默认按 CUDA → MPS → CPU 选择设备。使用 `--amp` 训练时需要 CUDA，验证和测试使用 FP32 张量。在 Mac 上可直接评估已经训练完成的 AMP 权重，沿用 `--amp` 即可匹配原实验。

### 续训与指定实验目录

每次普通 `train` 创建带本地时间戳的目录。同一配置的 `train --resume`、`evaluate`、`predict` 和 `figures` 默认选择同一前缀下最新的运行。比如 `paper 90k --amp` 默认从 `runs/task1_paper/90k-amp_<时间戳>/` 选目录。需要明确选择某一次运行时，用 `--run-dir`。

```text
omniglot task1 --profile paper --variant 90k --amp train --resume
omniglot task1 --profile paper --variant 90k --amp --run-dir runs/task1_paper/90k-amp_20261118-171425 evaluate
```

续训从 `checkpoint.pt` 中最近的完整轮次恢复。若中断时还没有检查点，普通 `train` 会创建新运行。跨机器复制时，保留运行目录与相同的 Omniglot 数据。遇到检查点签名不匹配时，核对原始 TOML、`--variant`、`--amp`、`--score-l2` 和数据指纹。

打开旧检查点时，程序按其签名读取原协议。若要从头重跑旧规则，可传 `--legacy-protocol`，新目录前缀会追加 `-legacy-protocol`。自定义 TOML 可以在顶层设置 `legacy_protocol = true`。

如果只比较训练采样，保持选用的预设、预算、种子、验证和优化参数相同，给其中一组加 `--independent-train-pairs`。这会改用独立正负训练配对，并生成独立归档。[旧权重复评与重跑判断](course-audit.md#书写者身份的证据与旧实验重跑范围)

历史 `spatial` 运行若已归档到 `runs/task1_spatial/`，按原配置复核。其他归档位置可通过 `--run-dir` 指定。

```text
omniglot task1 --config configs/task1/experiments/spatial.toml --run-dir runs/task1_spatial evaluate
```

### 改训练规模、增强或评分层 L2

任务 1 的四个 `--profile` 都支持以下六个 `--variant`。`paper81` 默认 `150k`，其余预设默认 `30k`。仿射组合为每个基础图像对增加八份副本。

| 基础对数 | 无增强的选项／每轮对数 | 有增强的选项／每轮对数 |
| ---: | --- | --- |
| 30k | `30k`／30,000 | `30k-affine`／270,000 |
| 90k | `90k`／90,000 | `90k-affine`／810,000 |
| 150k | `150k`／150,000 | `150k-affine`／1,350,000 |

28×28 的 30k 仿射组可用 `omniglot task1 --profile course --variant 30k-affine inspect` 核对 270,000 对，再以相同选项运行 `train`、`evaluate` 和 `figures`。

Windows CUDA 可使用 `--batched-pairs`。该选项把固定配对索引和预计算的仿射矩阵放在训练设备上，采用同一批次顺序与随机种子；图像按批插值，网络在 CUDA 训练时采用 channels-last 格式。预设 `course32` 默认启用此路径。一次性矩阵准备时间在 `environment.json` 中记录，逐轮时间与显存峰值在 `history.csv` 中记录。

RTX 2050 4 GB 上可用 32×32、150k 无仿射做尺寸与基础配对预算对照。用具备 CUDA PyTorch 的 Python，在仓库根目录执行以下命令。[实测轮时与显存](course-audit.md#win11-rtx-2050-的批量加载和尺寸对照)

```powershell
omniglot task1 --profile course32 --variant 150k --device cuda --amp inspect
omniglot task1 --profile course32 --variant 150k --device cuda --amp train
omniglot task1 --profile course32 --variant 150k --device cuda --amp evaluate
omniglot task1 --profile course32 --variant 150k --device cuda --amp figures
```

课程要求的 28×28 使用 `--profile course --batched-pairs`。30k 和 90k 各加八份仿射分别用 `--variant 30k-affine` 和 `--variant 90k-affine`。在该 RTX 2050 上，32×32 的两组仿射训练分别实测 71.6 和 223.4 秒／轮，含验证。按固定验证结果选取配置后，再运行正式测试。

#### Win11 Windows PowerShell 5.1 批量跑任务 1

在 Windows PowerShell 5.1 中切到仓库根目录。默认批跑 28×28 和 32×32 各自的 `150k`、`30k-affine`、`90k-affine`，接着跑 28×28 的 `150k` 独立配对对照，最后跑 `paper81-150k`。八组均用 seed 42、CUDA AMP 和批量加载。每组依次执行 `train`、`evaluate`、`figures`。[批跑脚本](script/run_task1_win11.ps1)

```powershell
.\script\run_task1_win11.ps1 -List
.\script\run_task1_win11.ps1
```

先跑指定组合时，可用 `-Case course32-150k,course32-90k-affine`。脚本优先使用 `-Python` 或 `OMNIGLOT_PYTHON` 指定的解释器，其次使用这台 Win11 上的 `D:\anaconda_env\omniglot-py311\python.exe`，随后才查找已激活的环境和 `PATH`。因此在 Conda `(base)` 终端中也可直接运行，启动时会打印选中的解释器路径。

接续现有批次时，可以用 `-FromCase` 从指定组合开始。下面的命令从 28×28 的 30k 仿射组进入队列，使用原检查点续训，并自动运行后续组合。先退出原来的批跑进程，目录锁会在退出时释放。

```powershell
.\script\run_task1_win11.ps1 -FromCase course-30k-affine -List
.\script\run_task1_win11.ps1 -FromCase course-30k-affine
```

默认结果放在 `runs/reproduction/task1-win11/seed-42/`。每组有单独的参数记录、阶段日志和带时间戳的运行目录。终端中断或命令失败后，重新执行同一命令会从本组检查点续训，补做缺少的阶段，并跳过已完成的阶段。用 `-Seed` 另跑种子，或用 `-BatchDirectory` 建立一批全新的归档。

#### Win11 任务 1 补充对照

在 Windows PowerShell 5.1 的仓库根目录运行。补充脚本使用独立批次目录 `runs/reproduction/task1-win11-followup/seed-42/`，各组依次训练、评估和出图。重跑原命令会续训并补做缺少的阶段。

```powershell
.\script\run_task1_followup_win11.ps1 -List
.\script\run_task1_followup_win11.ps1
```

默认先跑 `course32-90k-affine-feature-l2`。它以首批的 `course32-90k-affine` 为对照，只把 `feature_layer` 的 L2 系数从 `5e-5` 提到 `2e-4`。接着跑 `course-150k-affine`，以 `course-90k-affine` 为对照，在同一 28×28 骨干和八副本规则下，将每轮有效对数由 810,000 增至 1,350,000。各组继续用相同的 320 道 20-way 验证题选权重。

要做同预算的有效卷积对照，可单独执行 `.\script\run_task1_followup_win11.ps1 -Case paper81-30k-affine`。这一组选用 81×81 和 30k 基础对加八份仿射，可从训练日志查看实际轮时。对照入口仍可用 `-Python`、`-Seed` 和 `-BatchDirectory`。

#### Win11 任务 1 高预算对照

在 Windows PowerShell 5.1 中运行。各组使用 150k 基础对加八份仿射副本，每轮共 1,350,000 对。默认按下表顺序运行前三组，完成每组的训练、正式评估和出图。

```powershell
.\script\run_task1_refinement_win11.ps1 -List
.\script\run_task1_refinement_win11.ps1
```

| 组合 | 改动 | 对照 |
| --- | --- | --- |
| `course32-150k-affine` | 32×32 课程骨干的基础对由 90k 增至 150k | `course32-90k-affine` |
| `course-150k-affine-before-resize` | 增强副本先在 105×105 上按原矩阵仿射，再抗混叠缩到 28×28 | `course-150k-affine` |
| `course-150k-affine-feature-lr` | 28×28 的 4096 维特征层初始学习率从 `0.01` 降至 `0.005`，该层仍每轮乘 `0.99` | `course-150k-affine` |
| `paper81-150k-affine` | 81×81 有效卷积骨干增加八份仿射副本，显式使用 `-Case paper81-150k-affine` 执行 | `paper81-150k` |

批次目录为 `runs/reproduction/task1-win11-refinement/seed-42/`。中断后用同一命令续训，也可用 `-Case` 选择指定组合。按固定的 320 道验证题选取权重，保留 20 轮早停及同一套 400 道正式测试题。

仿射顺序通过批量配对配置中的 `affine_before_resize = true` 开启。基础对、验证和测试继续读取原预处理图像。逐层设置可在自定义 TOML 的 `[layers.feature_layer]` 等段落里调整，每个新对照保存在独立的运行目录。

#### 105×105 论文尺寸的历史对照

下面两条命令分别启动评分层 L2 对照和有限预算的仿射对照。

```powershell
omniglot task1 --profile paper --variant 30k --amp --score-l2 5e-4 train
omniglot task1 --config configs/task1/experiments/paper_30k_affine2.toml --amp train
```

- **评分层 L2**的基线用第一条去掉 `--score-l2 5e-4` 后运行。默认 SGD `weight_decay=1e-4` 对应正则项 `λ‖W‖²` 的 λ 为 `5e-5`。该选项只覆盖评分层，`inspect` 显示实际的 `score_l2_penalty`。按固定验证集的 `validation_one_shot_accuracy` 筛选，再进行正式测试。
- **小预算仿射增强**沿用论文的变换范围，30k 基础对加两份副本后每轮共 90k 对。可与 30k 无增强比较相同基础配对池，也可与 90k 无增强比较相同的每轮有效配对量。[两份仿射副本配置](configs/task1/experiments/paper_30k_affine2.toml)

本地 90k 无增强归档中，28×28 课程版的 20-way 测试为 62.50%，105×105 论文版 AMP 为 61.00%。两组的输入、卷积布局、设备、精度及动量设置有差异。Win11 课程版 90k 加八份仿射副本在第 96 轮早停，最佳验证为 70.31%（225/320），正式 20-way 测试为 76.00%（304/400），成对测试为 89.95%。该运行使用旧版 SGD 动量与仿射设置，每轮中位耗时 1,284.9 秒。[结果与历史配置](AGENTS.md#本地归档结果)

需要自定义实验时，复制已有 TOML 并通过 `--config` 选定。`device` 和 `run_dir` 写在顶层，`max_epochs`、`train_pairs` 和 `affine_copies` 写在 `[training]`，逐层优化参数写在对应的 `[layers.层名]`。`--config` 与 `--profile`、`--variant` 分别互斥。

### 手动预测一张图

准备一张原始 105×105 PNG，以及同一字母表中 20 个不同字符的候选 PNG，每个字符一张。课程版会自动缩放。以下示例将查询图放在项目根目录的 `query.png`，将 20 张候选放入 `support/`。沿用训练选项以加载该次实验的最佳权重。

**macOS · zsh**

```zsh
omniglot task1 --profile course --variant 90k predict --query query.png --support support/*.png
```

**Windows 11 · PowerShell**

```powershell
$support = @(Get-ChildItem -LiteralPath '.\support' -Filter '*.png' -File | Sort-Object Name | ForEach-Object { $_.FullName })
omniglot task1 --profile paper --variant 90k --amp predict --query query.png --support @support
```

`candidate` 是选中的图片，`candidates` 是全部候选及同类概率。想核对单次预测是否正确时，候选中放一张与查询同类的不同图像。

### 输出文件与评测口径

| 文件 | 内容 |
| --- | --- |
| `config.json`、`environment.json`、`split.json` | 完整配置、实际设备与训练精度、数据划分及指纹 |
| `checkpoint.pt`、`history.csv` | 最近一轮和最优权重、每轮准确率及耗时。CUDA 运行还记录训练吞吐和显存峰值 |
| `metrics.json`、`predictions.json` | 测试总体指标及 400 次逐查询预测 |
| `figures/` | 训练曲线、网络结构、卷积核和真实测试错例 |

成对测试使用验证集选定的同类概率阈值。

网络由共享 CNN 提取 4096 维 sigmoid 特征，用可学习的加权绝对差评分，并以二元交叉熵和 SGD 训练。论文版沿用论文结构和动量更新规则，公开数据用于重建配对和验证查询，逐层参数以本地配置为准。论文指标、历史布局对照与运行耗时见 [AGENTS.md](AGENTS.md)。[Koch 等（2015），§3–4](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf)

## 任务 2 对比损失孪生网络

### 选择运行入口

| 名称 | 怎么选 | 输入与网络 | 默认目录前缀 |
| --- | --- | --- | --- |
| **course** | `--profile course`，省略时默认 | 28×28，`spatial28`，末层特征图为 256×3×3 | `runs/task2_course` |
| **paper** | `--profile paper` | 原生 105×105，`paper105`，末层特征图为 256×6×6 | `runs/task2_paper/30k` |

课程版用于 28×28 作业实验。论文尺寸版沿用任务 1 的 10／7／4／4 有效卷积，可与课程版比较输入尺寸和卷积布局的共同变化。两版均使用同一数据划分、配对种子和 20-way 测试。[课程配置](configs/task2/course.toml) · [论文尺寸配置](configs/task2/paper.toml)

### 网络与损失

用一套从头训练的共享 CNN 编码图像对的两张灰度图。四层卷积的通道数为 64／128／128／256，每层之后使用 ReLU，前三层再做 2×2 最大池化。最后一层特征图展平后，经线性层得到默认 128 维向量，再做 L2 归一化。

训练在同一字母表内采样正负对，各占一半。正对取同一个字符的两张不同图，负对取两个不同字符。设 `y=1` 为同类，`y=0` 为异类。令 $d=\lVert h_1-h_2\rVert_2$ 表示两个嵌入的欧氏距离。训练损失取一批图像对的下式平均值。

$$
L = y d^2 + (1-y)\max(0, m-d)^2
$$

正对距离越小，损失越低。负对只在距离小于间隔 $m$ 时受到惩罚。归一化后的欧氏距离在 $[0,2]$ 内，间隔取 $0<m<2$。默认间隔为 1.0。两版均使用 SGD，种子为 42，每轮 30,000 对、无增强，批大小 128，最多 200 轮，早停耐心 20 轮。

### 验证集选参和正式测试

两种尺寸各自用验证集选择间隔和距离度量。在同一尺寸下固定种子、配对池和训练预算，比较间隔 0.5、1.0 和 1.5。用 `inspect` 核对实际配置、划分及查询数。

**课程版 · 28×28**

```text
omniglot task2 inspect
omniglot task2 --margin 0.5 train
omniglot task2 train
omniglot task2 --margin 1.5 train
```

**Windows CUDA · 论文尺寸版 105×105，FP16 AMP**

```powershell
omniglot task2 --profile paper --amp inspect
omniglot task2 --profile paper --amp --margin 0.5 train
omniglot task2 --profile paper --amp train
omniglot task2 --profile paper --amp --margin 1.5 train
```

- 每轮在相同的 320 次验证查询上比较欧氏距离 $\lVert h_q-h_s\rVert_2$ 和曼哈顿距离 $\lVert h_q-h_s\rVert_1$。欧氏距离与训练目标一致。对单位嵌入，欧氏距离和余弦距离的排序等价，因此选用曼哈顿距离作为另一项排序对照。
- 每个间隔保留验证答对数最高的轮次及距离度量。并列优先保留较早轮次，同一轮次则优先欧氏距离。当最佳答对数连续 20 轮未提高时触发早停。
- 各训练完成后，按各自 `validation.json` 的 `one_shot_accuracy` 比较间隔。若并列，可优先默认间隔 1.0。选定后沿用对应选项运行 `evaluate`。下面以两版都选中 0.5 为例。测试读取已选定的权重和距离度量，将每次查询最近候选的类别作为预测。

```text
omniglot task2 --margin 0.5 evaluate
omniglot task2 --profile paper --amp --margin 0.5 evaluate
```

每次新训练都会创建带时间戳的运行目录，使用配置中的 `run_dir` 作前缀。命令行指定 `--margin` 时，前缀增加 `-margin-<数值>`。指定 `--amp` 时再增加 `-amp`，CUDA 混合精度仅作用于网络训练，归一化、距离、损失和评估均用 FP32。续训和评估默认使用同一前缀下最新的运行，也可用 `--run-dir` 指明某次运行目录。更换对数、增强或训练预算时，复制对应的 TOML 并用 `--config` 指定，省略 `--profile`。

```text
omniglot task2 --margin 0.5 train --resume
```

### 课程版配对规模与间隔网格

补充实验固定种子 42 和批大小 128，比较 30k 无增强、90k 无增强、30k 加两份仿射副本。后两组每轮均为 90k 对。每种配置比较间隔 0.5、1.0、1.5。macOS 批量脚本复用三个已有的 30k 无增强基线，依次训练、测试和制图另外六组。

```zsh
bash script/run_task2_course_grid.sh
omniglot task2 --config script/script-cfg/task2_course_90k.toml --margin 1.5 train
```

第二条命令可单独复跑一组。90k 无增强的间隔 1.0 和 1.5 都在验证集答对 222/320，按脚本的并列顺序选中 1.0。两组的 400 次正式测试分别为 71.00% 和 76.00%。另有原尺寸 105×105、30k、间隔 0.5 的归档，测试为 72.50%。尺寸对照同时改变输入和卷积布局。[九组网格结果](AGENTS.md#任务-2--课程版配对规模与间隔网格) · [尺寸对照](AGENTS.md#任务-2--论文尺寸版与课程版对照)

固定间隔 1.5 时，90k 在 seed 42、43、44 的测试分别多答对 13、7、13 题，平均高 2.75 个百分点。逐种子的配对 p 值均大于 0.05，新增两种子的 90k 总耗时约为 30k 的 3.2–3.3 倍。[复测命令](#多种子复测与配对统计) · [统计结果](course-audit.md#测试不确定性与配对复测)

### 课程版三种子间隔完整网格

历史网格已有 seed 42 的九组和 seed 43、44 的四组无增强 1.5。以下命令补跑其余 14 组，依次执行训练、正式测试和制图。已完成结果保留在各自原目录，新增结果归档到 `runs/task2-margin-grid-repeat/`。中断后用同一命令继续。

```zsh
bash script/run_course_seed_repeat.sh task2-margin-grid
```

表中每格为三个种子的最佳验证准确率均值／正式测试准确率均值。每个种子内先在同一批验证题上选权重和距离，再按三个种子的等权验证均值比较间隔。

| 配对方案 | 0.5 | 1.0 | 1.5 | seed 42／43／44 验证最高 | 按验证均值选择 |
| --- | --- | --- | --- | --- | --- |
| 30k 无增强 | 63.23%／66.50% | 65.31%／71.50% | 67.50%／72.33% | 1.5 / 1.5 / 1.5 | 1.5 |
| 30k-affine | 64.58%／70.17% | 65.21%／71.42% | 68.65%／72.92% | 1.5 / 1.5 / 1.5 | 1.5 |
| 90k 无增强 | 64.48%／69.50% | 67.40%／73.58% | 68.33%／75.08% | 1.0＝1.5 / 1.5 / 1.5 | 1.5 |

1.5 在八个方案与种子组合中单独获得最高验证结果，在 seed 42 的 90k 组与 1.0 并列。三种方案的验证均值均以 1.5 最高，原 seed 42 的单次并列决策仍保留。1.5 比 1.0 的测试均值略高，每种方案都出现一个种子反向。结论适用于这三档间隔、这套数据划分和复测种子。[27 组结果](AGENTS.md#任务-2--三种子间隔完整网格) · [完整逐题统计](runs/task2-margin-grid-repeat/margin_grid_statistics.json)

### 课程版训练负对的书写编号对照

30k 无增强、间隔 1.5 的三种子对照只改变训练负对的书写编号。训练负对中的同编号记录保留两侧字符与第一张图，第二张图换取同字符的另一个编号。正对、原本跨编号的负对和样本顺序均保持一致。成对验证、成对测试及两个 one-shot 流程沿用原口径。

```zsh
bash script/run_course_seed_repeat.sh task2-cross-drawer
```

脚本依次训练、测试和制图三组跨编号运行。统计比较使用对应的历史基线。新增归档位于 `runs/task2-cross-drawer-repeat/`。运行单组时可在任务 2 命令的子命令前传 `--train-cross-drawer-negatives`，或在 TOML 的顶层设 `train_cross_drawer_negatives = true`。继续训练和定位评估目录时沿用同一选项。

跨编号组在三个种子的测试分别少 10 题、多 17 题和少 1 题，平均高 0.50 个百分点。跨种子的测试收益没有复现，默认保持独立抽取编号。[归档与结果](AGENTS.md#任务-2--训练负对书写编号复测) · [配对检验](course-audit.md#任务-2-训练负对的书写编号复测)

### 输出文件

| 文件 | 内容 |
| --- | --- |
| `config.json`、`environment.json`、`split.json` | 实验配置、设备与精度、划分及数据指纹 |
| `checkpoint.pt`、`history.csv` | 最近轮和验证最优权重，逐轮训练与验证损失、两种距离的验证准确率及耗时 |
| `validation.json` | 最佳轮次、选定距离、验证准确率及两种度量在该轮的结果 |
| `metrics.json`、`predictions.json` | 400 次测试查询的总体和分字母表准确率、成对对比损失，以及每次查询的候选距离、正确位置和预测位置 |

### 制图

```text
omniglot task2 figures
omniglot task2 figures --margin-run "runs/task2_course-margin-0.5_<时间戳>" --margin-run "runs/task2_course-margin-1.5_<时间戳>"
omniglot task2 --profile paper figures --architecture-only figures/task2/paper
```

普通 `figures` 从当前运行的 `config.json`、`history.csv` 和 `validation.json` 读取数据，导出 `contrastive_architecture` 和 `training_curves`。训练曲线标出选中的验证轮次和距离。沿用训练所用的选项定位运行，或用 `--run-dir` 指定归档。

将上例的时间戳替换为已完成的运行目录名。重复使用 `--margin-run` 可将这些运行和当前运行一起绘制为 `margin_selection`。每个间隔的两条准确率均取自**该间隔选出的同一检查点**。对照要求各运行的图像数据指纹、种子、网络、训练预算及数值精度一致，并为每个间隔选定一份运行。间隔图另需 `split.json`，选参用验证记录即可。

默认输出到当前运行的 `figures/`，每张图同时导出可编辑文字的 SVG 与 300 dpi PNG。`--architecture-only OUTPUT_DIR` 根据配置向指定目录单独导出结构图，可在训练开始前使用。

## 任务 3 三胞胎网络

### 运行入口

| 名称 | 怎么选 | 输入与网络 | 默认批大小与目录前缀 |
| --- | --- | --- | --- |
| **course** | `--profile course`，默认 | 28×28，`spatial28` | 128 个三元组，`runs/task3_course` |
| **paper** | `--profile paper` | 原生 105×105，`paper105` | 64 个三元组，`runs/task3_paper/30k` |

两版默认每轮 30,000 个基础训练三元组，10,000 个固定验证三元组，种子为 42。使用 SGD，最多 200 轮，验证准确率连续 20 轮未提高时早停。原尺寸版复用 Koch 的卷积布局，较小的批次用于控制三个分支同时反向传播的内存成本。[课程配置](configs/task3/course.toml) · [原尺寸配置](configs/task3/paper.toml)

### 三个分支与三元组损失

每个三元组由锚点 $x_a$、同类正样本 $x_p$ 和异类负样本 $x_n$ 组成。锚点与正样本是同一字符的两张不同图像。负样本取自同一字母表的另一个字符，并与正样本使用相同的书写编号，对应评测时在同一书写编号的候选图中作比较。采样限定在当前划分，按字母表均衡分配，允许重复抽中同一个三元组。默认在训练开始之前分别固定采样训练与验证三元组，每轮打乱训练访问顺序。训练配置还支持逐轮采样和半困难负例。配置 `affine_copies` 可为训练三元组增加可复现的仿射副本。

锚点、正样本和负样本经过同一个 CNN。图像依次通过四层卷积和 ReLU，前三层后做最大池化，末层展平，经线性层得到默认 128 维特征再做 L2 归一化。记三张图的归一化嵌入为 $h_a,h_p,h_n$。训练最小化批次平均三元组损失。

$$
d_{ap}=\lVert h_a-h_p\rVert_2^2,\qquad
d_{an}=\lVert h_a-h_n\rVert_2^2,\qquad
L=\max(0,d_{ap}-d_{an}+m).
$$

当负样本到锚点的平方距离比正样本至少大 $m$ 时，该三元组损失为零。默认间隔为 0.2，可在 $0<m<4$ 内配置。验证会记录正、负平方距离均值、损失及违反间隔的三元组比例。间隔会直接改变损失值，跨间隔时以验证 one-shot 准确率比较。

### 核查、选参和测试

**课程版 · 28×28**

```text
omniglot task3 inspect
omniglot task3 --margin 0.1 train
omniglot task3 train
omniglot task3 --margin 0.5 train
```

**Windows CUDA · 105×105，FP16 AMP**

```powershell
omniglot task3 --profile paper --amp inspect
omniglot task3 --profile paper --amp --margin 0.1 train
omniglot task3 --profile paper --amp train
omniglot task3 --profile paper --amp --margin 0.5 train
```

每轮对固定的 320 次验证查询计算欧氏 1-最近邻准确率，保留答对数最多的权重，并列时取较早轮次。每种输入尺寸分别比较间隔 0.1、0.2、0.5 在 `validation.json` 中的 `one_shot_accuracy`。间隔并列时可优先默认的 0.2。选定间隔后沿用原选项运行 `evaluate`。例如课程版选中默认间隔，运行 `omniglot task3 evaluate`。原尺寸 AMP 版选中 0.1，运行 `omniglot task3 --profile paper --amp --margin 0.1 evaluate`。

测试使用验证最优权重，在原有 400 次查询中从每次的 20 张候选选出欧氏距离最小的一张。欧氏距离和平方欧氏距离的排序相同，评估输出为欧氏距离。AMP 训练时归一化、平方距离和损失使用 FP32，验证和测试全程使用 FP32。

同一配置默认使用最新的带时间戳运行目录，也可用 `--run-dir` 选定某次运行。续训沿用原配置，例如 `omniglot task3 --margin 0.1 train --resume`。用 `--margin` 覆盖时目录前缀追加 `-margin-<数值>`，用 `--amp` 时追加 `-amp`。需要更换三元组数、仿射副本或训练预算时，复制对应 TOML 后使用 `--config`。

### 课程版间隔与种子对照

补充实验固定每轮 30k 三元组、批大小 128 和无增强。脚本复用 seed 42 的间隔 0.2、0.5 基线，补跑 0.75，并在 seed 43 下运行三个间隔。训练采样与验证查询随种子变化，同一种子内比较验证结果，全部运行共用 400 次正式测试。

```zsh
bash script/run_task3_course_grid.sh
omniglot task3 --config script/script-cfg/task3_course_seed43.toml --margin 0.75 train
```

第二条命令可单独复跑 seed 43 与间隔 0.75。两种子的验证优胜间隔分别为 0.5 与 0.75，相应测试为 78.75% 和 79.25%。[间隔与种子结果](AGENTS.md#任务-3--间隔与种子补充对照)

固定随机采样时，间隔 0.5 相比 0.2 在三个种子的最佳验证中均占优。正式测试净增 16、0、5 题，平均高 1.75 个百分点，各组配对 p 值均大于 0.05。[复测命令](#多种子复测与配对统计) · [统计结果](course-audit.md#测试不确定性与配对复测)

### 课程版困难样本挖掘

任务 3 的固定训练三元组损失可降至接近零，但每次正式查询要同时面对 19 个异类，最接近查询图的异类仍可能排在正确候选前面。扩展通过 `[training]` 的 `sampling` 选择训练采样方式，三组都使用 `omniglot task3` 和相同的三元组损失。已有 course、paper 预设默认使用 `fixed_random`。[既有实验](AGENTS.md#任务-3--课程版间隔对照) · [研究依据](reference.md#任务-3-扩展--困难样本挖掘)

| 组别 | `sampling` | 每轮训练三元组 |
| --- | --- | --- |
| A | `fixed_random` | 一次随机生成固定训练池，每轮重排。 |
| B | `epoch_random` | 每轮重新随机生成，种子可复现。 |
| C | `semi_hard` | 前 5 轮沿用 B。之后对其中一半三元组尝试更换负样本，锚点与正例仍用 B 当轮的配对。 |

C 组从第 6 轮起用当前网络批量编码训练图。对要尝试替换的三元组，在同字母表、异类且与正例同书写编号的训练图中，找满足 $d_{ap} < d_{an} < d_{ap}+m$ 的负例。这里的 $d_{ap}$ 和 $d_{an}$ 已是平方欧氏距离。合格负例中随机抽一个，候选为空时沿用原随机负例。嵌入缓存用于选图，选中的三张图仍通过训练前向与反向传播。示例配置用 `mining_warmup_epochs=5` 和 `mining_fraction=0.5`。每轮尝试挖掘的数量等于基础三元组数乘以该比例后向下取整。使用 `semi_hard` 时，`affine_copies` 须为 0，使筛选距离对应训练使用的原图。

对照共用 `spatial28`、128 维嵌入、每轮 30k 三元组、batch 128、间隔 0.5、无仿射、200 轮上限和早停耐心 20 轮。每个种子各自共用 320 次固定验证查询，全部组共用 400 次正式测试。先看 B 对 A 的变化，再看 C 对 B 的变化。按最佳验证正确数比较，另记达到同一验证分数的训练步数、实际耗时以及挖掘诊断。

可用已有 A 组归档进行验证准确率比较。seed 42 位于 `runs/task3_course-margin-0.5_20261120-191406`，seed 43 位于 `runs/task3_course_seed43-margin-0.5_20261121-112718`。要对比活跃比例和耗时，请用下列命令补齐 A 组的新日志，并让三组在相同设备和精度下运行。

```text
omniglot task3 --config script/script-cfg/task3_course_seed42.toml --margin 0.5 train
omniglot task3 --config script/script-cfg/task3_course_seed43.toml --margin 0.5 train
```

从项目根目录运行 B、C 两组，两种子各一份配置。

```text
omniglot task3 --config script/script-cfg/task3_course_seed42_epoch_random.toml --margin 0.5 train
omniglot task3 --config script/script-cfg/task3_course_seed42_semi_hard.toml --margin 0.5 train
omniglot task3 --config script/script-cfg/task3_course_seed43_epoch_random.toml --margin 0.5 train
omniglot task3 --config script/script-cfg/task3_course_seed43_semi_hard.toml --margin 0.5 train
```

用各次运行的 `validation.json` 比较验证结果。正式测试、出图与续训沿用训练时的配置和间隔，如下以 seed 42 的 C 组为例。一个配置跑过多次时，可在子命令前加 `--run-dir`，值取训练开始时打印的运行目录。

```text
omniglot task3 --config script/script-cfg/task3_course_seed42_semi_hard.toml --margin 0.5 evaluate
omniglot task3 --config script/script-cfg/task3_course_seed42_semi_hard.toml --margin 0.5 figures
omniglot task3 --config script/script-cfg/task3_course_seed42_semi_hard.toml --margin 0.5 train --resume
```

### 输出文件

| 文件 | 内容 |
| --- | --- |
| `config.json`、`environment.json`、`split.json` | 配置、设备与精度、数据划分与指纹 |
| `checkpoint.pt`、`history.csv` | 最近轮与验证最优权重、逐轮损失、验证准确率、距离统计和耗时 |
| `validation.json` | 最佳轮次的验证准确率、间隔和三元组诊断 |
| `metrics.json`、`predictions.json` | 400 次测试的总体与分字母表准确率、每次查询的候选距离和预测位置 |

新训练的 `history.csv` 另含下列采样诊断。

| 字段 | 怎么解读 |
| --- | --- |
| `train_probe_active_triplet_fraction` | 每轮更新后，在固定的 1,000 个无增强随机训练三元组上测量损失大于零的比例。用同一种子比较各组对随机训练组合的拟合程度。 |
| `mining_requested`、`mining_matched`、`mining_fallback` | 尝试挖掘、找到合格负例、回退到随机负例的数量。命中包含原负例符合条件且再次被抽中的情况。以尝试数为分母可计算命中率和回退率。A、B 组及 C 组热身轮次的尝试数量为 0。 |
| `sampling_seconds`、`seconds` | 当轮采样开销和总耗时。总耗时也包含训练、探针与验证。 |
| `cumulative_train_batches` | 到该轮为止处理过的训练批次数。全精度训练中等于优化器步数，AMP 遇到溢出时可能跳过更新。 |

### 制图

```text
omniglot task3 figures
omniglot task3 --profile paper --amp --margin 0.1 figures
omniglot task3 --profile course figures --architecture-only figures/task3/course
```

从实验的 `config.json`、`history.csv` 和 `validation.json` 导出 `triplet_architecture`、`training_curves` 和 `triplet_diagnostics`。诊断图上栏展示验证锚点到正、负样本的平方距离均值，下栏展示违反间隔的三元组比例。沿用训练的选项，或用 `--run-dir` 选定归档。每张图的 SVG 与 300 dpi PNG 保存到运行目录的 `figures/`。单独导出结构图时以所选配置为准。

## 任务 4 常规分类网络

### 网络与数据划分

两种方式分别从头训练分类器。单张灰度图经四层卷积、ReLU 和三次最大池化，展平后通过线性层得到默认 128 维 ReLU 特征，再用多类线性分类头输出 logits。卷积层和特征层使用 Kaiming 初始化。训练用真实字符标签和多类交叉熵。标签由字母表和字符目录共同确定。两种方式的选模及测试遵循各自的评估协议。课程讲义《期末大作业》第 7 页说明两种划分。

| 讲义方式 | 命令选项 | 训练及类别处理 | 验证与测试 |
| --- | --- | --- | --- |
| 方式 1 | `--protocol one-shot`，默认 | 沿用任务 1–3 的字母表划分，训练集 964 类、11,568 张图。分类头覆盖训练类 | 提取分类头前的特征，经 L2 归一化做欧氏 1-最近邻。以固定 320 次验证查询的准确率选权重，再测固定 400 次 20-way 1-shot 查询 |
| 方式 2 | `--protocol closed-set` | 50 个字母表的 1,623 类共享同一套类别编号。每类按书写编号 01–12／13–16／17–20 划入训练／验证／测试，共 19,476／6,492／6,492 张图 | 直接取 logits 最大的类别。在 6,492 张验证图上按准确率选权重，再对 6,492 张测试图报告端到端准确率 |

方式 1 的训练、验证和测试图像库分别纳入 11,568、1,108、1,528 张，共 **14,204／32,460 张（43.76%）**。每个字符只在所属划分取规定的 12 张或 4 张，其余 **18,256 张（56.24%）** 未进入划分。方式 2 对每个字符分配全部 20 张图，覆盖 32,460 张原图。[讲义任务 4 摘录](docs/mission-2.md) · [逐划分计数](course-audit.md)

方式 1 的测试类别由每轮的候选图提供，其准确率可与任务 1–3 做同清单对照。方式 2 的训练和测试共享类别，测试衡量对这些类别的新书写样本的分类能力。

### 核查、训练和测试

`course` 默认使用 28×28 输入和批大小 128。`paper` 使用原生 105×105 输入和批大小 64。两版均默认种子 42、SGD 初始学习率 0.05、最多 200 轮，验证准确率连续 20 轮未提高时早停。[课程配置](configs/task4/course.toml) · [原尺寸配置](configs/task4/paper.toml)

**课程版 · 两种方式分别训练**

```text
omniglot task4 --protocol one-shot inspect
omniglot task4 --protocol one-shot train
omniglot task4 --protocol one-shot evaluate

omniglot task4 --protocol closed-set inspect
omniglot task4 --protocol closed-set train
omniglot task4 --protocol closed-set evaluate
```

**Windows CUDA · 105×105，FP16 AMP**

```powershell
omniglot task4 --profile paper --amp --protocol one-shot train
omniglot task4 --profile paper --amp --protocol one-shot evaluate

omniglot task4 --profile paper --amp --protocol closed-set train
omniglot task4 --profile paper --amp --protocol closed-set evaluate
```

默认运行目录位于 `runs/task4/course/` 或 `runs/task4/paper/`，目录名为 `one-shot_<时间戳>` 或 `closed-set_<时间戳>`。AMP 运行的目录名示例为 `one-shot-amp_<时间戳>`。续训和评估复用原训练配置，并默认读取同一前缀的最新运行。可用 `--run-dir` 指定已有运行。例行续训使用 `omniglot task4 --protocol closed-set train --resume`。修改训练预算或设备时可复制对应 TOML 并用 `--config` 指定。验证和测试使用 FP32。

### 课程版权重衰减对照

两种方式各自在固定划分、种子 42、批大小 128、初始学习率 0.05 的条件下，比较 `weight_decay=1e-4` 和 `5e-4`。macOS 脚本复用两个默认衰减基线，依次训练、测试和制图两个 `5e-4` 运行。

```zsh
bash script/run_task4_course_weight_decay.sh
omniglot task4 --config script/script-cfg/task4_course_wd_5e-4.toml --protocol closed-set train
```

第二条命令可单独复跑方式 2。原始 seed 42 中，两种方式都按各自的验证准确率选中 `5e-4`。方式 1 的 20-way 测试为 71.25%（285/400），方式 2 的闭集测试为 71.03%（4,611/6,492）。后一组用作 ViT 对照的 CNN 基线。[权重衰减结果](AGENTS.md#任务-4--权重衰减补充对照)

方式 1 补齐三个种子后，5e-4 在测试分别净增 7、4、4 题，平均高 1.25 个百分点。seed 43 的验证方向反转，各组配对检验均未达到 5% 阈值。方式 2 的三种子结果见下节。[复测命令](#多种子复测与配对统计) · [统计结果](course-audit.md#测试不确定性与配对复测)

### 方式 2 的闭集三种子复测

同一闭集划分上保留 seed 42 的两档权重衰减结果，补跑 seed 43、44 每个种子的两档配置。批处理依次执行训练、正式测试和制图。

```zsh
bash script/run_course_seed_repeat.sh task4-closed-set
```

5e-4 的验证均值为 70.37%，1e-4 为 70.06%，报告据此采用 5e-4。三种子的验证及测试交叉熵都降低，测试均值分别为 69.54% 和 69.53%，seed 42 的准确率增益在另外两个种子中反向。[六组比较与新运行归档](AGENTS.md#任务-4--方式-2-权重衰减的三种子复测) · [配对统计归档](runs/task4-closed-set-repeat/report_statistics.json)

### 输出文件

| 文件 | 内容 |
| --- | --- |
| `config.json`、`environment.json`、`split.json`、`labels.json` | 配置、运行设备与精度、数据划分及指纹、分类头的类别编号 |
| `checkpoint.pt`、`history.csv` | 最近轮与验证最优权重、逐轮损失、准确率和耗时 |
| `validation.json` | 最佳轮次的验证准确率、答对数及样本数，以及对应的评估协议 |
| `metrics.json`、`predictions.json` | 测试汇总。方式 1 记录每次查询的最近邻预测，方式 2 记录每张测试图的类别预测 |

### 制图

```text
omniglot task4 --protocol one-shot figures
omniglot task4 --protocol closed-set evaluate
omniglot task4 --protocol closed-set figures
omniglot task4 --profile course figures --architecture-only figures/task4/course
```

两种方式各自从运行的 `config.json`、`history.csv` 和 `validation.json` 导出 `classifier_architecture` 和 `training_curves`。结构图展示共同的 CNN 和两条测试路径。方式 1 的曲线展示训练交叉熵和 20-way 验证准确率。方式 2 的曲线展示训练与验证交叉熵及分类准确率。

闭集运行完成 `evaluate` 后，`figures` 还会从 `predictions.json` 和本地 Omniglot 图像生成 `closed_set_confusions`。图中的代表性错例、预测类别参考图和错分次数来自同一次闭集测试，条形标注中的分母是该真实类别的测试样本数。跨机器作图时使用本机配置中的 `data_dir` 定位图像。

沿用训练的选项，或用 `--run-dir` 选定归档。结果保存为 SVG 和 300 dpi PNG，写入各自运行目录的 `figures/`。`--architecture-only` 向指定目录导出结构图。

### ViT 骨干对照

沿用方式 2 的 28×28 图像、每类 12／4／4 划分和 1,623 类分类头。训练初始配置为 seed 42、batch 128、SGD、学习率 0.05、权重衰减 5e-4、最多 200 轮、早停耐心 20 轮。在 6,492 张验证图上按准确率选权重，同时记录交叉熵和训练成本。[基线实验记录](AGENTS.md#任务-4--方式-2-的-transformer-骨干对照)

| 配置 | 图像 token 入口 | 分类特征读出 | 最佳验证／正式测试 |
| --- | --- | --- | --- |
| [CNN 基线](configs/task-t/cnn.toml) | 四层卷积 | 128 维特征 | 71.95%／71.03% |
| [原始 ViT（默认）](configs/task-t/transformer.toml) | 不重叠的 4×4 图块线性投影 | CLS | 65.62%／64.19% |
| [卷积入口 ViT](configs/task-t/transformer_conv_stem.toml) | 两层 3×3、步长 2 的卷积，中间用 GELU | CLS | 74.20%／73.07% |
| [平均读出 ViT](configs/task-t/transformer_mean_pool.toml) | 4×4 图块线性投影 | 图块等权平均 | 71.09%／71.27% |
| [卷积入口＋平均读出](configs/task-t/transformer_conv_mean_pool.toml) | 两层 3×3、步长 2 的卷积 | 图块等权平均 | 75.08%／73.64% |
| [卷积入口＋SeqPool](configs/task-t/transformer_conv_seq_pool.toml) | 两层 3×3、步长 2 的卷积 | 图块可学习加权平均 | 73.07%／72.46% |

ViT 各组都让 49 个图像 token 与一个 CLS token 通过四层自注意力编码器。两种图块汇总都只读取图像 token。SeqPool 用一个无偏置的共享线性层为每个 token 计算分数，在 49 个位置上做 softmax，最后加权求和。分数层从零初始化，初始权重与等权平均一致。卷积入口的等权平均组有 1,027,959 个参数，加权组只多 128 个打分参数。两组在编码时使用同一套 CLS 与图块序列，以比较分类前汇总方式的影响。各组读出 128 维后做 LayerNorm、ReLU，再送入相同规格的线性分类头。[CCT 原论文 §3.3](https://arxiv.org/pdf/2104.05704#page=5)

上轮保持同一数据和训练设置。卷积入口比原 ViT 多答对 557 张验证图，平均读出多答对 355 张。最新批量实验按验证准确率选中卷积入口＋等权平均。固定这个结构，平移增强组的验证／正式测试为 **81.85%／80.96%**，AdamW 组为 **45.44%／43.27%**。平移增强组从第 200 轮续训至第 296 轮后，验证／正式测试为 **82.98%／82.27%**，使用验证最优的第 276 轮权重。[结构对照记录](AGENTS.md#vit-结构补充对照) · [批量实验结果](AGENTS.md#vit-卷积读出与训练方案对照) · [续训与结构扩展](AGENTS.md#vit-容量轮次与网格对照)

#### 批量运行补充实验

在项目根目录运行 [ViT 批量脚本](script/run_vit_followups.sh)。解释器选择遵循[批量复现](#批量复现)的规则。

```zsh
bash script/run_vit_followups.sh
```

脚本复用已完成的「卷积入口＋CLS」归档，先训练卷积入口的等权平均组和 SeqPool 组，再从三种读出中按最佳验证正确数选结构。在同一个入选结构上分别训练平移增强组和 AdamW 组。两组共用该结构的无增强 SGD 归档作为基线。验证同分时优先已有基线或较早的方案。

默认运行四组训练与验证对照，并打印每组的实际归档目录。加 `--evaluate` 会对最终验证优选组运行正式测试并制图。可以用 `--baseline-run 目录` 指定另一份与卷积入口＋CLS 预设匹配的归档。每次启动新建四份归档，单组中断时可用训练时的 `--config`、`--recipe` 和打印的 `--run-dir` 执行 `train --resume`。

#### 复跑已有骨干对照

在项目根目录激活 Omniglot 环境后运行。省略 `--config` 时使用原始 ViT。下面以卷积入口为例，平均读出使用对应 TOML。

```zsh
omniglot task-t --config configs/task-t/transformer_conv_stem.toml inspect
omniglot task-t --config configs/task-t/transformer_conv_stem.toml train
omniglot task-t --config configs/task-t/transformer_conv_stem.toml compare-validation
```

`compare-validation` 核对划分指纹、种子、训练设置和精度，从归档比对最佳验证准确率、同轮交叉熵和耗时。默认对照原始 ViT 的 `closed-set_20261121-172323`。若换种子复验，在子命令后用 `--baseline-run` 指定相同种子的基线。也可查看 `history.csv` 第 20、40 轮的验证准确率，判断改动是否影响收敛速度。

#### 组合结构与 SeqPool

先将「卷积入口＋平均读出」与「卷积入口＋CLS」比较，再将「卷积入口＋SeqPool」与同入口的等权平均比较。三组使用相同数据、精度及 SGD 设置。下面的首组对照用已归档的卷积入口 CLS 运行作基线。

```zsh
cls_run=runs/task-t/transformer_conv_stem/closed-set_20261121-212134
mean_config=configs/task-t/transformer_conv_mean_pool.toml
seq_config=configs/task-t/transformer_conv_seq_pool.toml

omniglot task-t --config "$mean_config" train
omniglot task-t --config "$mean_config" compare-validation --baseline-run "$cls_run"
omniglot task-t --config "$seq_config" train
```

把 `mean_run` 改成平均读出组训练时打印的 `run_dir`，再运行 SeqPool 的验证对照。需要锁定比较组时，在子命令前加 `--run-dir`。

```zsh
mean_run=runs/task-t/transformer_conv_mean_pool/closed-set_实际时间戳
omniglot task-t --config "$seq_config" compare-validation --baseline-run "$mean_run"
```

#### 在同一结构上对照平移和 AdamW

按验证准确率选定一个 ViT 结构，保留该结构的无增强 SGD 归档作为共同基线。两个方案分别启动，使用同一个结构 TOML。方案配置位于 [recipes/](configs/task-t/recipes/)。

| 方案 | 改动 |
| --- | --- |
| `--recipe translation` | 仅训练图做零填充的整数平移，水平和竖直各从 −1、0、1 像素均匀抽样。沿用原划分与每轮样本数 |
| `--recipe adamw` | AdamW 目标学习率 `3e-4`，权重衰减 `0.01`，第 1 轮为 `6e-5`，第 5 轮达到峰值，随后按总轮次预算余弦衰减至 `3e-6`。这组比较优化器及其学习率方案 |

以下以已归档的「卷积入口＋CLS」为例。若验证选中其它结构，将 `winner_config` 和 `clean_run` 一起换成该结构的 TOML 和原始 SGD 运行目录。

```zsh
winner_config=configs/task-t/transformer_conv_stem.toml
clean_run=runs/task-t/transformer_conv_stem/closed-set_20261121-212134

omniglot task-t --config "$winner_config" --recipe translation train
omniglot task-t --config "$winner_config" --recipe translation \
    compare-validation --baseline-run "$clean_run" --change translation

omniglot task-t --config "$winner_config" --recipe adamw train
omniglot task-t --config "$winner_config" --recipe adamw \
    compare-validation --baseline-run "$clean_run" --change optimizer
```

每次新训练按时间戳单独归档。结构实验使用对应 TOML 的 `run_dir`，平移和 AdamW 在根目录名称上分别附加 `-translation` 和 `-adamw`。续训、评估和制图沿用训练时的 `--config` 与 `--recipe`。验证比较中，`--change` 默认是 `architecture`。平移和优化方案对照允许相应的训练设置变化，并核验其它条件。

#### 容量、轮次与网格对照

本轮复用验证准确率 **81.85%（5,314/6,492）** 的「卷积入口＋等权平均＋平移」归档作为共同基线。输入固定 28×28，沿用原闭集划分、seed 42、batch 128、SGD 和每轴最多 1 像素的训练平移。每组只改一个条件，按验证正确数选权重，并记录交叉熵和耗时。[基线结果](AGENTS.md#vit-卷积读出与训练方案对照)

| 对照 | 配置 | 层数 | 图像 token 网格 | 轮次上限 | 参数量 |
| --- | --- | ---: | ---: | ---: | ---: |
| 增加编码器深度 | [depth6](configs/task-t/transformer_conv_mean_pool_depth6.toml) | 6 | 7×7 | 200 | 1,424,503 |
| 延长训练 | [300epochs](configs/task-t/transformer_conv_mean_pool_300epochs.toml) | 4 | 7×7 | 300 | 1,027,959 |
| 加密图像 token | [grid14](configs/task-t/transformer_conv_mean_pool_grid14.toml) | 4 | 14×14 | 200 | 1,046,775 |

密网格组仅将第二层 3×3 卷积的步长从 2 改为 1。所有组保留 128 维特征、4 个注意力头和等权平均读出。可用 `inspect` 查看编码器层数和 token 网格。密网格的注意力遍历位置更多，实际单轮耗时与内存按运行记录比较。

在项目根目录用 [批量脚本](script/run_vit_scaling.sh) 依次运行三组。脚本使用项目的 Omniglot Python，也可由 `OMNIGLOT_PYTHON` 指定解释器。

```bash
bash script/run_vit_scaling.sh
```

脚本从原 SGD 归档的第 200 轮权重和优化器状态起接续延长组，为它创建独立运行目录并写入 `continuation.json`。早停耐心仍为 20 轮，继续沿用原绝对轮次的学习率和动量。延长组的 `history.csv` 包含来源的前 200 轮，累计训练耗时也包含这段历史。默认完成训练与验证对照，添加 `--evaluate` 可对最终验证优选组做正式测试和制图。

也可单独运行任一配置。下面的三条命令复用相同的平移方案。

```zsh
baseline=runs/task-t/transformer_conv_mean_pool-translation/closed-set_20261121-235025
long_config=configs/task-t/transformer_conv_mean_pool_300epochs.toml

omniglot task-t --config configs/task-t/transformer_conv_mean_pool_depth6.toml --recipe translation train
omniglot task-t --config "$long_config" --recipe translation train --extend-from "$baseline"
omniglot task-t --config configs/task-t/transformer_conv_mean_pool_grid14.toml --recipe translation train
```

延长组用下列命令同时比较最终验证结果和共同已完成轮次内的最佳成绩。结构候选使用各自的配置和 `--change architecture`。需要锁定某次候选运行时，在子命令前加 `--run-dir`。

```zsh
omniglot task-t --config "$long_config" --recipe translation \
    compare-validation --baseline-run "$baseline" --change training_budget
```

延长组还可用普通 `train` 从头跑同一份 300 轮配置。新归档生成后，如中途暂停，可使用原 `--config`、`--recipe` 和新目录的 `--run-dir` 执行 `train --resume`。

#### 正式测试与出图

ViT 的配置位于 `configs/task-t/`，运行归档位于 `runs/task-t/`。复制已有归档时保留其预设目录和时间戳子目录。

按验证结果选定配置后运行以下命令。例子使用卷积入口 SGD 组，若选中平移或 AdamW 组，同时加上该组的 `--recipe`。已有 `history.csv`、`metrics.json` 和 `predictions.json` 的归档可直接运行 `figures`，生成结构图、训练曲线和闭集混淆图的 SVG 与 PNG。用 `--run-dir` 可指定同一预设下的某次运行。

```zsh
omniglot task-t --config configs/task-t/transformer_conv_stem.toml evaluate
omniglot task-t --config configs/task-t/transformer_conv_stem.toml figures
```

`compare` 逐图比较已测试的 CNN 与 ViT，要求训练设置一致。用默认的 `5e-4` CNN 与上例的卷积入口 SGD 组比较，可运行下列命令。也可用 `--cnn-run` 和 `--transformer-run` 选定两个归档。

```zsh
omniglot task-t --config configs/task-t/transformer_conv_stem.toml compare
```

#### 81×81 ViT 在 Mac M5 上批量运行

历史优选是 28×28 的卷积入口、图块等权平均和训练平移组合。它在 300 轮预算下的最佳验证／正式测试分别为 **82.98%／82.27%**。两种 81×81 配置均从头训练，沿用 seed 42、批大小 128、SGD 和 300 轮上限。训练图每轴随机平移至多 3 像素，与 28×28 的 1 像素相对幅度接近。方式 2 仍按逐类 12／4／4 划分，以原图验证 Top-1 选模并报告原图测试 Top-1 和交叉熵。[28×28 历史归档](AGENTS.md#vit-容量轮次与网格对照)

| 组合 | 卷积入口与 token | 编码器 | 参数量（含分类头） |
| --- | --- | --- | ---: |
| `base` | 81 → 27 → 14 → 7，49 个图像 token | 4 层，128 维，4 头，前馈宽度 512 | 1,051,287 |
| `mlp768` | 同一卷积入口和 token 数 | 前馈宽度增至 768，其余同上 | 1,314,455 |

两组都保留 CLS 参与注意力，最终对图像 token 等权平均。与历史 28×28 归档比较时，输入尺寸、卷积入口和像素平移范围一起变化。两组 81×81 的对照固定这些条件，只改变前馈容量。本机实测 `base` 最佳验证／正式测试为 **76.06%／75.35%**（300 轮），`mlp768` 在第 21 轮早停、最佳验证只有 4/6,492。逐轮日志与后续优化见下节。

```bash
cd /Users/yhcbqc/Developer/machine-learning-course-design
bash script/run_vit81_mps.sh --list
bash script/run_vit81_mps.sh         # 两组依次训练、正式测试和出图
# 也可只运行其中一组
bash script/run_vit81_mps.sh base
bash script/run_vit81_mps.sh mlp768
```

默认使用 MPS FP32，产物写入 `runs/reproduction/vit81-mps/task-t/`，重跑相同命令可续训或跳过已完成的组合。两组齐全时，批次根目录还写出 `validation_comparison.json`。若当前终端的 Python 缺少依赖，可设置 `OMNIGLOT_PYTHON="$HOME/miniconda3/envs/omniglot/bin/python"` 后运行同一命令。单独核查数据和模型时，可在已安装项目的环境中用 `omniglot task-t --config configs/task-t/transformer81_conv_mean_pool.toml inspect`。[批跑脚本](script/run_vit81_mps.sh)

#### 81×81 ViT 优化对照（Mac M5）

2026-12-07 在 M5 上重做 81×81 ViT。上节的历史两组以 xavier 初始化从头训练，最佳验证／正式测试只有 76.06%／75.35%，远低于 28×28 的 82.98%／82.27%。逐轮日志显示历史 81×81 组到第 36 轮才离开随机水平，同结构 28×28 组第 8 轮起就开始下降训练损失；历史 81×81 组末轮训练准确率只有 93.4%，28×28 为 99.9%，更接近欠拟合而不是过拟合。两组使用同一个 4 层、128 维、49 个图像 token 的编码器，差异集中在卷积入口。

**诊断对照。** 固定 seed 42、批大小 128、SGD、训练图每轴平移至多 3 像素和 15 轮预算，只更换 81×81 入口。把同一入口的卷积层从 xavier 改成 Kaiming 初始化后，第 15 轮验证从 0.06% 升到 6.81%；改用先在 3×3 块内重排像素的三层卷积入口后升到 13.19%，同轮训练损失从 7.39 降到 4.04。三次步长 2 卷积的 121 token 入口在 M5 上每轮约 38 秒，是 49 token 组的约 3 倍，仅保留为接口和成本对照。

| 81×81 入口 | 第 15 轮验证 | 第 15 轮训练损失 | 单轮中位数 |
| --- | ---: | ---: | ---: |
| 历史三层卷积，xavier 初始化 | 0.06% | 7.393 | 8.5 秒 |
| 同一入口，Kaiming 初始化 | 6.81% | 5.089 | 11.4 秒 |
| 3×3 像素重排 + 三层卷积（49 token） | 13.19% | 4.041 | 13.0 秒 |
| 三次步长 2 卷积（121 token） | 0.23%（第 7 轮） | 6.970（第 7 轮） | 38.0 秒 |

**原因。** 在 xavier 初始化下，三层卷积把特征图逐级收缩，输入 128 张训练图时 token 标准差只有 0.010；28×28 组为 0.023，位置嵌入为 0.020。内容信号一开始弱于位置嵌入，编码器需要更长时间才能利用笔画信息。Kaiming 初始化把同一入口的 token 尺度回到 0.35，重排入口用保留全部输入像素的方式同时保留细节，两者都能让第 3 轮起开始拟合训练集；40 轮时重排入口配平移增强已达 74.74%，接近历史 300 轮组的最佳验证 76.06%。

**新增接口。** 三个 81×81 布局沿用 4 层、128 维、4 头、前馈宽度 512 的编码器和图块等权平均读出，并都改用 Kaiming 初始化补偿三层卷积的尺度收缩：`kaiming` 只更换初始化，`unshuffle` 与 `stride2` 同时更换入口。训练预算为 300 轮上限、早停耐心 40 轮（历史两组为 300 轮／耐心 20 轮，放宽耐心以避免延后起学被过早截断）。训练增强新增逐轮随机仿射。旧配置快照和检查点签名不含新字段，历史归档仍可复现和续训。

| 布局 | 入口 | token | 参数量（含分类头） |
| --- | --- | ---: | ---: |
| [kaiming](configs/task-t/transformer81_kaiming.toml) | 历史三层卷积，改用 Kaiming 初始化 | 49 | 1,051,287 |
| [unshuffle](configs/task-t/transformer81_unshuffle.toml) | 3×3 像素重排 + 三层卷积，81 → 27 → 14 → 7 | 49 | 1,104,215 |
| [stride2](configs/task-t/transformer81_stride2.toml) | 三次步长 2 卷积，81 → 41 → 21 → 11 | 121 | 1,111,127 |

仿射增强在每轮训练开始前为每张训练图重新采样一次 Koch 式仿射：旋转 ±10°、两轴剪切 ±0.3、缩放 0.8–1.2、平移至多输入边长的 3.6%，每个分量独立以 0.5 的概率启用。验证和测试仍读取原图。[仿射方案](configs/task-t/recipes/affine.toml) · [配置入口](src/omniglot_learning/task_t/config.py)

**40 轮对照。** 同为 seed 42、批大小 128、SGD 和 40 轮预算，最佳验证正确数如下。仿射组在 kaiming 入口上比平移组多 5.56 个百分点，说明更强的位置与形变扰动在 40 轮内已经回本；重排入口配平移增强 40 轮达到 74.74%，对照的 28×28 历史组第 40 轮为 54.53%。表中数据由各归档的 `validation.json` 手工汇总；`compare-validation` 的 `--change affine` 只接受除仿射外训练设置完全相同的两组归档。

| 入口 | 训练增强 | 第 40 轮最佳验证 | 单轮中位数 |
| --- | --- | ---: | ---: |
| kaiming | 平移 ±3 像素 | 68.15% | 11.5 秒 |
| kaiming | 逐轮随机仿射 | 73.71% | 12.1 秒 |
| unshuffle | 平移 ±3 像素 | 74.74% | 12.4 秒 |
| unshuffle | 逐轮随机仿射 | 74.25%（第 39 轮，取自正式运行前 40 轮）| 约 14 秒 |

**正式结果。** 推荐组合从第 1 轮训练到 300 轮上限，按 6,492 张原图验证 Top-1 选权重，再在同批 6,492 张原图测试集上报告 Top-1 与交叉熵。

| 组合 | 最佳验证 | 最佳／总轮次 | 正式测试 | 验证／测试交叉熵 | 轮时中位数／累计 |
| --- | ---: | ---: | ---: | ---: | --- |
| unshuffle-affine | 86.83%（5,637） | 289／300 | **85.77%（5,568）** | 0.51619／0.56448 | 14.39 秒／4,421.30 秒 |
| 历史 28×28 卷积入口 + 平移（参照） | 82.98%（5,387） | 276／296 | 82.27%（5,341） | 0.68593／0.74560 | 6.97 秒／2,190.60 秒 |
| 历史 81×81 xavier（对照） | 76.06%（4,938） | 285／300 | 75.35%（4,892） | 0.90399／0.95055 | 8.55 秒／2,560.83 秒 |

推荐组合在第 289 轮达到验证峰值，跑满 300 轮。同一批 6,492 张测试图上，相对历史 81×81 xavier 组净增 676 张（957 张由错变对、281 张由对变错，+10.41 个百分点），相对历史 28×28 卷积入口＋平移组净增 227 张（529 张由错变对、302 张由对变错，+3.50 个百分点），测试交叉熵从 0.95055／0.74560 降到 0.56448。第 40 轮时验证为 4,820/6,492（74.25%），说明主要收益来自修复起学后更充分的训练。

**运行。** 入口与训练配方都走既有的 `omniglot task-t`，新增内容只是三个布局、`[affine]` 表和一个批跑脚本。产物写入 `runs/reproduction/vit81-opt-mps/`，每组合保留 `run_dir.txt`、`train.log`、`evaluate.log`、`figures.log` 和完成标记；`metrics.json`、`predictions.json` 与 `figures/` 写在该组合的训练运行目录内。全部结束后批次根目录写出 `summary.json`。

```bash
cd /Users/yhcbqc/Developer/machine-learning-course-design
bash script/run_vit81_optimization_mps.sh --list
bash script/run_vit81_optimization_mps.sh unshuffle-affine   # 推荐组合，约 70 分钟
bash script/run_vit81_optimization_mps.sh                    # 默认三组对照
```

脚本默认使用 MPS FP32，重跑相同命令会续训未完成的组合并跳过已有完成标记的组合。也可单独运行 `kaiming`、`kaiming-affine`、`unshuffle`、`unshuffle-affine`、`stride2`、`stride2-affine`。单独核查一个布局时运行 `omniglot task-t --config configs/task-t/transformer81_unshuffle_affine.toml inspect`。批跑脚本见 [script/run_vit81_optimization_mps.sh](script/run_vit81_optimization_mps.sh)。

### 方式 1 的 Transformer 分类器（Mac M5）

任务 4 方式 1 按任务 1–3 的字符划分训练常规分类器，再用未见字符做 20-way 最近邻测试。这里把 81×81 ViT 的推荐布局（3×3 像素重排入口、Kaiming 初始化、逐轮随机仿射、图块平均读出）接到方式 1：分类头仍以 964 个训练字符做交叉熵训练，验证和测试改用分类头之前的 L2 归一化特征做欧氏 1-最近邻。原有 CNN 配置、快照和检查点签名保持不变，新入口独立成模块。

**结构与训练。** 分类器含分类头共 **1,019,204 个参数**。输入 81×81 先做 3×3 像素重排得 27×27×9，再经 32／64／128 通道、核 3 的三层卷积压到 7×7；4 层 Transformer 编码器为 128 维、4 头、前馈宽度 512、pre-norm，对 49 个图块做等权平均并 LayerNorm，最后接 964 类线性头。[布局定义](src/omniglot_learning/task_t/model.py)。训练用 SGD（初始学习率 0.05、每轮乘 0.99、动量 0.5→0.9 经 20 轮、权重衰减 5e-4）、批大小 128、300 轮上限、耐心 40；每轮对训练图重新采样 Koch 式仿射（旋转 ±10°、剪切 ±0.3、缩放 0.8–1.2、平移至多 3.6% 边长），验证和测试使用原图。训练 11,568 张、964 类，验证 320 题，正式测试为 Lake 400 题。

**特征读出。** 默认分类头前的 ReLU（与 CNN 方式 1 一致）；新增 `feature_activation = "identity"` 跳过 ReLU，直接归一化编码器输出。在同一份 ReLU 选模权重上，identity 的验证为 262/320，ReLU 为 259/320，故用 identity 重跑选模（权重轨迹相同，只有选模口径不同）。

| 组合 | 最佳验证（320） | 最佳／总轮次 | 正式测试（400） | 每轮中位数／累计 |
| --- | ---: | ---: | ---: | ---: |
| ViT unshuffle-affine，identity 读出的重新选模 | 87.19%（279） | 79／119 | **90.00%（360）** | 7.21 秒／940.02 秒 |
| 同结构，ReLU 读出选模 | 80.94%（259） | 38／78 | 85.75%（343） | 7.08 秒／528.10 秒 |
| 历史 81×81 CNN＋八份仿射副本 | 70.62%（226） | 8／28 | 71.75%（287） | 59.59 秒／1,737.03 秒 |
| 历史 28×28 CNN，权重衰减 5e-4（参照） | 76.56%（245） | 49／69 | 71.25%（285） | 1.84 秒／129.58 秒 |

同一套 Lake 400 题上，identity 组相对 81×81 CNN 组转对 86 题、转错 13 题（McNemar p=2.29e-14）；10 个测试字母表全部提高，差值 +2 至 +14 题。ReLU 读出组相对 CNN 转对 79 题、转错 23 题（p=2.28e-08）。identity 相对 ReLU 转对 28 题、转错 11 题（p=0.0095，三次比较经 Holm 调整后仍低于 0.05）。验证和测试均支持 identity 读出，但它与骨干、仿射和选模口径一起变化，单次运行不足以拆分各自贡献。

**运行与归档。** 新增 `omniglot-vit-one-shot` 入口与 [批跑脚本](script/run_task4_vit_mode1_mps.sh)，配置为 [one-shot_vit81_unshuffle_affine.toml](configs/task-t/one-shot_vit81_unshuffle_affine.toml)，产物写入 `runs/task4/vit81-one-shot-unshuffle-affine/one-shot_*/`。identity 主结果在 `one-shot_20261207-221300`，ReLU 对照在 `one-shot_20261207-220239`，两份归档均含 `config.json`、`history.csv`、`validation.json`、`metrics.json`、`predictions.json` 和 `figures/`。单卡 M5 上一次完整训练约 10–16 分钟。

```bash
cd /Users/yhcbqc/Developer/machine-learning-course-design
PYTHONPATH=src python -m omniglot_learning.task_t.one_shot_cli --config configs/task-t/one-shot_vit81_unshuffle_affine.toml --device mps inspect
bash script/run_task4_vit_mode1_mps.sh train    # 训练
bash script/run_task4_vit_mode1_mps.sh all      # 训练 → 测试 → 出图
```

CNN 入口、配置和检查点签名未变；`OmniglotClassifier` 只新增可选的 `encode_activation` 参数，默认行为与旧路径完全一致。`feature_activation` 不进入检查点签名，因此同一份训练权重可以分别用两种读出评估；身份读出只影响验证选模和最近邻编码。全部 109 项测试通过。未完成的无仿射消融因每轮约 26 秒、预算过高而停止；仿射增强在方式 2 的 28×28 CNN 上已有 68.90%→74.74% 的独立对照。

## 任务 5 分析与讨论

分析涵盖任务 1–4、困难样本挖掘与 Transformer 扩展。查看[分析正文](docs/analysis.md)、[图件与统计目录](docs/report/)和[所用运行清单](docs/report/run_inventory.csv)。

在项目根目录，从现有归档和解压后的 Omniglot PNG 批量复现图件。

```zsh
omniglot task5 figures
```

默认读取 `runs/` 的历史归档与 `data/omniglot-py/`，输出到 `docs/report/`。可用 `--runs-dir`、`--data-dir`、`--output-dir` 指定位置，用 `--font-path` 指定 Times New Roman 文件或目录。输出含 SVG、300 dpi PNG、归档清单 CSV 和数值摘要 JSON。逐题统计可用 `omniglot task5 compare-predictions <基线归档> <对照归档>`。

### CNN 配对规则与分类特征读出对照

Win11 PowerShell 在项目根目录等待当前批次结束后运行。两组共用 81×81 CNN、150k 对、八份仿射、128 维、间隔 1.5、seed 42、每 1,319 批验证、60 轮上限和早停耐心 12。实验组从第 2 轮起对半数负例尝试挖掘，只在原第二书写编号内选间隔内的异类，失败时保留原对。以固定 320 题验证选模，同时记录最佳权重是否出现在挖掘之前。

```powershell
.\script\run_task23_metric_win11.ps1 -Case task2-matched-control,task2-matched-active
```

任务 4 方式 1 可在同一归档权重上比较 ReLU 前后特征，均用 L2 归一化和欧氏最近邻。命令只输出固定验证题的正确数。

```powershell
$run = Get-ChildItem runs/reproduction/task234-paper81-win11/seed-42/task4-one-shot-affine -Directory -Filter 'run_*' | Sort-Object Name | Select-Object -Last 1
$env:PYTHONPATH = 'src'
& D:\anaconda_env\omniglot-py311\python.exe -m omniglot_learning task4 --config configs/task4/paper81_affine.toml --protocol one-shot --amp --device cpu --run-dir $run.FullName compare-validation-readouts
```

#### 任务 2 首轮峰值复核与学习率对照

Win11 PowerShell 在项目根目录运行。先用已完成的 CNN 权重复核原验证及等额字母表查询，指令只打印诊断结果。把下面的目录名换成 `task2-matched-active` 可复核挖掘组。

```powershell
$env:PYTHONPATH = 'src'
$run = Get-ChildItem runs/reproduction/task23-metric-win11/seed-42/task2-matched-control -Directory -Filter 'run_*' | Sort-Object Name | Select-Object -Last 1
& D:\anaconda_env\omniglot-py311\python.exe script/diagnose_task2_validation.py $run.FullName
```

新增训练复用上面的 0.01 随机配对基线，只将 SGD 初始学习率改为 0.005。按原 320 题选模，记录最佳轮、累计批次与同轮 L2／L1。最佳轮后移本身不足以说明准确率提高。脚本按新目录训练、评估和出图，重复相同命令可恢复。

```powershell
.\script\run_task23_metric_win11.ps1 -Case task2-matched-control-lr005
```
