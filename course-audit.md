# Omniglot 课程版核对与实验评估

核对时间为 2026-11-20。按课程讲义《期末大作业》第 1–8 页检查任务 1–4 的实现，重点核对本轮 macOS 的任务 2、3、4。选模和选参以验证结果为准，测试指标用于记录已完成的实验。逐次运行的配置、准确率和时间见 [实验记录](AGENTS.md)。文中的 `runs/` 路径指向本地归档。[Koch 等（2015）](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf)

## 讲义要求和代码清单

### 共用数据与评测 · 第 2–4 页

- [x] **预处理。** 原图为 105×105，`course` 使用 28×28 双线性缩放，统一为黑底亮笔画和 `[0,1]` 浮点像素。[`read_image`](src/omniglot_learning/common/data.py#L138) · [课程配置](configs/)
- [x] **任务 1–3 与任务 4 方式 1 的划分。** 50 个字母表、1,623 个字符，每个字符目录校验有 20 张图。训练、验证、测试分别为 30／10／10 个互斥字母表，每个字符分别使用 12／4／4 个书写编号，总计 11,568／1,108／1,528 张。测试使用讲义列出的 10 个字母表和 Lake 轮次中的四个书写编号。省下的图像不进入这套划分。[`load_data` 和 `_append_split`](src/omniglot_learning/common/data.py#L165)
- [x] **20-way 1-shot。** 每组从同一字母表取 20 个不同字符，查询和候选分属两个不同书写编号。验证用固定种子的 16 组、320 次查询。测试依照 Lake 清单，每个字母表两组、40 次查询，共 400 次。逐项核对了归档的任务 1 课程／论文 90k、任务 2 三组、任务 3 三组和任务 4 方式 1，查询顺序、候选顺序及正确位置一致。[`build_episodes`](src/omniglot_learning/common/data.py#L346) · [`_test_episodes`](src/omniglot_learning/common/data.py#L298) · [固定测试清单](src/omniglot_learning/common/lake_test_episodes.json)

### 任务 1 · 复现 Koch 孪生网络 · 第 1–4 页

- [x] 共享 CNN 输出两个 4096 维特征，以可学习的权重汇总逐元素绝对差，训练用图像对的二元交叉熵。[`KochSiamese.score_embeddings`、`forward`](src/omniglot_learning/task1/model.py#L35) · [`train_epoch`](src/omniglot_learning/task1/experiment.py#L87) · [课程配置](configs/task1/course.toml)
- [x] 同时记录验证对损失和 20-way 验证准确率，以后者选最佳权重并早停。测试比较 20 个候选的同类分数，取最高分。[`Experiment.train`](src/omniglot_learning/task1/experiment.py#L221) · [`evaluate_episodes`](src/omniglot_learning/task1/evaluation.py#L157)
- [x] 已完成的课程 90k 无增强组可用作比较。进行中的 Win11 90k 仿射增强实验没有纳入本轮结果，现有本地历史归档照原样保留。课程 90k 结果（`runs/task1_course_90k_20261119-000245/metrics.json`）

### 任务 2 · 对比损失孪生网络 · 第 5 页

- [x] 两张图经过同一个 CNN，输出 128 维 L2 归一化嵌入。训练使用欧氏距离 $d$，同类损失为 $d^2$，异类损失为 $\max(0,\alpha-d)^2$。`--margin` 覆盖间隔。[`ContrastiveSiamese.encode`、`forward` 和 `contrastive_loss`](src/omniglot_learning/task2/model.py#L23) · [`validate_margin`](src/omniglot_learning/task2/config.py#L12) · [课程配置](configs/task2/course.toml)
- [x] 在同一验证查询上比较欧氏与曼哈顿距离，选正确数最高的轮次及距离。距离并列时优先欧氏，轮次并列时保留较早轮次。测试读取最优权重，按选定距离执行 1-最近邻。[`select_validation_result`、`ContrastiveExperiment.train`、`evaluate`](src/omniglot_learning/task2/experiment.py#L149) · [`evaluate_nearest_neighbors`](src/omniglot_learning/common/nearest_neighbor.py#L40)

### 任务 3 · 三胞胎网络 · 第 6 页

- [x] 锚点、正样本、负样本经过同一个 CNN。以 L2 归一化嵌入的平方欧氏距离计算 $\max(0,d_{ap}^2-d_{an}^2+\alpha)$。`--margin` 覆盖间隔。验证同时记录正、负平方距离均值和违反间隔的三元组比例。[`TripletNetwork.forward`、`triplet_squared_distances` 和 `triplet_losses`](src/omniglot_learning/task3/model.py#L31) · [`describe_validation_triplets`](src/omniglot_learning/task3/experiment.py#L73) · [课程配置](configs/task3/course.toml)
- [x] 根据 320 次验证查询的欧氏 1-最近邻准确率选最佳权重，再对固定 400 次查询做同样的判定。欧氏距离和平方欧氏距离排序相同。[`TripletExperiment.train`、`evaluate`](src/omniglot_learning/task3/experiment.py#L183) · [`evaluate_nearest_neighbors`](src/omniglot_learning/common/nearest_neighbor.py#L40)

### 任务 4 · 常规分类网络 · 第 7 页

- [x] 单张图经 CNN、128 维特征层和线性分类头得到 logits，以真实字符标签训练多类交叉熵。字符由字母表与字符目录共同标识。[`OmniglotClassifier`（`forward_features`、`encode`、`forward`）](src/omniglot_learning/task4/model.py#L10) · [`train_epoch`](src/omniglot_learning/task4/experiment.py#L30) · [`build_class_names`](src/omniglot_learning/task4/data.py#L68) · [课程配置](configs/task4/course.toml)
- [x] **方式 1。** 与任务 1–3 共用划分，训练分类头覆盖 964 个训练字符，测试提取分类头前的特征并归一化，执行欧氏 1-最近邻。以 320 次 20-way 验证查询选模，测试 400 次。[`load_classification_data`](src/omniglot_learning/task4/data.py#L27) · [`ClassificationExperiment._evaluate_split`](src/omniglot_learning/task4/experiment.py#L180)
- [x] **方式 2。** 每类按书写编号 01–12／13–16／17–20 划分训练／验证／测试，分别为 19,476／6,492／6,492 张。三份共享 1,623 类，全部 32,460 张各使用一次。验证与测试直接取最大 logit 的类别。归档也核对了测试集每个类恰有四张。[`load_classification_data`](src/omniglot_learning/task4/data.py#L27) · [`evaluate_classification`](src/omniglot_learning/task4/experiment.py#L70)

现有实现覆盖上述必做流程，保留本轮运行所用的采样与训练逻辑。现有 28 个 `unittest` 均通过。任务 3 与任务 4 从归档最优权重在 CPU 上复算了验证和测试，逐项测试预测与原 MPS 归档一致。任务 2 的 CPU 复算已有[实验记录](AGENTS.md#任务-2--课程版间隔对照)。[现有测试](tests/)

## 运行结果和下一轮参数

- **任务 2。** 间隔 0.5／1.0／1.5 的最佳验证为 209／212／219 答对（共 320），测试为 263／283／291 答对（共 400）。暂选 `α=1.5`，第 11 轮，验证 68.44%，测试 72.75%。该轮曼哈顿只比欧氏多答对 1 次，暂视为这一运行的选参结果。由最佳轮到末轮，训练损失 0.19085→0.07504，验证损失 0.29542→0.32475，验证准确率 68.44%→56.88%。优先保留 batch 128 和无增强，用相同间隔、其他设置不变比较 30k 与 90k 配对。若预算只够再探一次间隔，可先用 30k 试 `1.25` 或 `1.65`，与 `1.5` 比较。配对数和仿射副本用自定义 TOML 的 `training.train_pairs` 和 `training.affine_copies` 设置。训练日志（`runs/task2_course-margin-1.5_20261120-182519/history.csv`） · [课程配置](configs/task2/course.toml)
- **任务 3。** 间隔 0.1／0.2／0.5 的最佳验证为 241／247／253 答对（共 320），测试为 288／299／315 答对（共 400）。暂选 `α=0.5`，第 41 轮，验证 79.06%，测试 78.75%。由最佳轮到末轮，训练损失从 `7.60e-5` 降至 `3.51e-6`，验证三元组损失也略降，但验证准确率从 79.06% 降至 75.31%。在现有 30k、batch 128、无增强下，先比较 `0.5` 和 `0.75`，并用第二个种子成组复验。随后可用 `0.5` 测试更大三元组池或逐轮重采样，增加仍有训练价值的组合。训练日志（`runs/task3_course-margin-0.5_20261120-191406/history.csv`） · [课程配置](configs/task3/course.toml)
- **任务 4 方式 1。** 第 14/34 轮最佳，验证 74.06%（237/320），测试 69.50%（278/400）。从第 14 轮到末轮，训练分类准确率 83.20%→99.52%，新类验证准确率 74.06%→70.00%。优先在当前学习率 `0.05` 和 batch 128 下，把 `weight_decay` 从 `1e-4` 改为 `5e-4` 做单变量对照。按 20-way 验证结果判断特征是否改善。回放历史可见，耐心 10 轮在该次运行能保留第 14 轮并提前结束，其他配置应重新核对。训练日志（`runs/task4/course/one-shot_20261120-194249/history.csv`） · [课程配置](configs/task4/course.toml)
- **任务 4 方式 2。** 第 91/111 轮最佳，验证 69.90%（4,538/6,492），测试 68.90%（4,473/6,492）。最佳轮训练准确率已达 100%，训练交叉熵约 0.00056，验证交叉熵仍为 2.11165。优先检验 `weight_decay=5e-4`，同时观察验证准确率和交叉熵。训练预算紧时可单独研究轮次上限，原日志的第 60、80 轮验证分别为 69.33%、69.78%。两种划分各用其验证指标决定参数。训练集轻量仿射可作为独立附加实验，当前任务 4 配置未提供增强入口。训练日志（`runs/task4/course/closed-set_20261120-194248/history.csv`） · [课程配置](configs/task4/course.toml)

## 第 8 页提示与扩展

### 间隔怎么确定

1. 先看损失里的距离定义。单位向量的欧氏距离上界为 2，所以任务 2 的 `α` 表示**异类距离阈值**，配置范围 `(0,2)`。任务 3 的 `α` 表示**负样本距离平方相对正样本距离平方至少大多少**，配置范围 `(0,4)`。任务 2 的 `1.5` 对应同类之外的对要达到余弦相似度不大于 `−0.125` 才无惩罚。间隔越大，越多负样本可能产生梯度，具体比例也会随模型学到的距离分布变化。[任务 2 间隔检查](src/omniglot_learning/task2/config.py#L12) · [任务 3 间隔检查](src/omniglot_learning/task3/config.py#L12)
2. 同一个种子块内固定训练采样、划分、验证查询、架构、批大小和训练预算，只改 `α`。每组先按固定 320 次验证查询选权重，再按验证正确数比较间隔。任务 2 同时记录两个距离的表现，先用验证选距离。若复验时更换 `config.seed`，当前实现会同步改变模型初始化、采样和验证查询，因此用同一个新种子重跑两组做成对比较。
3. 用距离分布诊断间隔的作用。任务 2 `α=1.5` 的最佳轮与末轮，在固定验证负对上满足 `d<α` 的比例为 84.90%→75.46%，但验证同类的平均距离也从约 0.520 增至 0.610，20-way 表现回落。任务 3 的 `0.1／0.2／0.5` 最佳轮分别有 11.15%／13.57%／25.84% 的验证三元组违反间隔。把活跃比例、正负距离和准确率一起看。间隔会改变损失的尺度，组选优用准确率，损失用于观察各组训练走势。[对比损失验证实现](src/omniglot_learning/task2/experiment.py#L76) · [三元组诊断实现](src/omniglot_learning/task3/experiment.py#L73)

### 图像对和三元组怎么检查

- **先分割，再采样。** 复核了本地 30k 训练和 10k 验证的索引。配对和三元组均在各自划分、同一字母表内拼接，正例同一字符不同图，负例是不同字符。配对全池正负各一半。增强只在训练使用，分支按各自随机种子生成可复现的仿射变换。文件名后缀按字母表内书写编号解释。[`_sample_pairs`、`PairDataset`](src/omniglot_learning/common/pairs.py#L28) · [`sample_triplets`、`TripletDataset`](src/omniglot_learning/task3/data.py#L22) · [`distort_image`](src/omniglot_learning/common/augmentation.py#L28)
- **任务 2 优先检查书写编号。** 正对总是跨编号，负对两个编号独立抽取。本轮 15,000 个训练负对中 1,308 个同编号（8.72%），5,000 个验证负对中 1,253 个（25.06%）。正式 one-shot 每组查询和候选总是跨编号。书写编号是否相同因此与训练标签相关。模型是否会通过相近笔迹利用这条线索，仍需实验。可以在下一次任务 2 对照中只改变训练负对，要求两图不同编号，并保留原来一组和共同的验证／测试清单。这样可以检查采样改善是否来自更贴近测试条件，也能保留任务 1 当前基线。
- **检查组合覆盖。** 任务 2 的 30k 训练池按图像无序去重后，15,000 个正对有 13,162 个不同组合，15,000 个负对有 14,919 个；验证 5,000 个正对仅有 1,558 个不同组合。因此配对损失按有放回抽样的记录解释。任务 3 的 `a/p` 跨编号，`p/n` 同编号，两个距离使用同一组书写编号。30k 训练池有 29,818 个不同有序三元组，三个角色合计出现 11,540/11,568 张图。锚点与正样本的无序组合只覆盖 23,126/63,624（36.35%）。90k 模拟采样可覆盖 46,140/63,624（72.52%）。图像基本都出现过，继续扩大池子主要改变的是实际见到的训练组合。
- **先把随机采样作为对照，再做困难挖掘。** 任务 3 可在训练集同字母表、且与正例书写编号相同的负候选里尝试半困难样本，即 $d_{ap}^2 < d_{an}^2 < d_{ap}^2+\alpha$；候选不足时沿用随机负样本。任务 2 可按负对距离识别仍在间隔内的负对。当前两项采用固定索引并每轮重排，困难挖掘和逐轮重采样均是独立扩展。固定验证与测试，以同预算比较。[当前任务 2 训练采样](src/omniglot_learning/task2/experiment.py#L269) · [当前任务 3 训练采样](src/omniglot_learning/task3/experiment.py#L246)

### 仿射、训练时间和其它扩展

- 任务 2、3 已支持训练集仿射，本轮均为无增强。要比较仿射效应，可试 90k 无增强对照 30k 基础样本加两份仿射副本，两者每轮都是 90k 个有效样本。还应说明训练步数、总时间、验证走势，检查缩放和剪切是否把窄笔画变淡或裁断。
- 已有运行记录可着手比较四种网络的训练时间。代表性的 28×28 Mac MPS 组每轮中位数为任务 1 的 90k 无增强 40.4 秒、任务 2 `α=1.5` 11.62 秒、任务 3 `α=0.5` 18.37 秒、任务 4 方式 1／方式 2 为 3.36／4.18 秒。统计口径均为每轮训练加验证。两张图、三张图和单张图的输入量、每轮样本预算、验证开销、并行负载不同，这些数字反映各自这次运行的成本。结构图、训练曲线、任务 3 的距离诊断图和任务 4 方式 2 的错例图已归档在相应运行的 `figures/` 目录。[运行记录](AGENTS.md)
- Transformer 属于讲义扩展，现有实验使用 CNN。任务 5 的讨论成稿按讲义要求汇总同协议 one-shot 结果，单列闭集结果，保留各自的训练时间和错误分析。

## 28×28 与 105×105 的证据

| 对照 | 已归档结果 | 能支持的判断 |
| --- | --- | --- |
| 任务 1 · 90k 无增强 | Mac MPS 28×28 FP32：62.50%（250/400），40.4 秒/轮。Win11 CUDA 105×105 AMP：61.00%（244/400），183.7 秒/轮。同 400 题上，28×28 独对 79 题，105×105 独对 73 题。 | 这对配置的总体准确率接近，逐题表现差别仍大。设备、精度、卷积布局和动量规则一起变动，总耗时差反映整套运行配置。28×28 日志（`runs/task1_course_90k_20261119-000245/history.csv`） · 105×105 日志（`runs/task1_paper/90k-amp_20261118-171425/history.csv`） |
| 任务 2 · 30k、`α=0.5`、无增强 | 两组同为 Mac MPS FP32、batch 128、seed 42。按相同的前 15 轮比较，28×28／105×105 的最佳验证为 206／200 答对（共 320），每轮中位耗时 9.33／703.15 秒。28×28 完成 38 轮，最佳验证 209/320，最终测试 263/400。105×105 本地只归档了前 15 轮，测试结果待补。 | 当前验证和耗时支持优先用课程版迭代。约 75 倍是两组已归档前 15 轮的观测值，卷积核、填充、特征图大小和可能的运行负载都影响比较。28×28 日志（`runs/task2_course-margin-0.5_20261120-181014/history.csv`） · 105×105 日志（`runs/task2_paper/30k-margin-0.5_20261120-195407/history.csv`） |
| 任务 3、4 | 本地有完成测试的 28×28 课程版，缺少两尺寸成对完成的测试记录。 | 先在 28×28 确定配置，再用一致的采样、验证、设备、精度和 batch 复验原尺寸。 |

同一批共用划分的 14,204 张灰度图仅计算 FP32 像素张量，28×28 约 42.48 MiB，105×105 约 597.38 MiB，像素量相差 14.06 倍。它们是 `load_data` 的 CPU 图像库缓冲区。任务 1 参数量为 996 万／3,895 万，任务 2 为 81.3 万／237.5 万，而且 28×28 的中间特征图较小。这支持课程版有更低的存储与计算需求。实际训练显存还包括激活、梯度、优化器状态及运行时缓冲。本地缺少成对的训练显存峰值记录，Windows 105×105 AMP 单组的约 1.48 GiB CUDA 峰值也无法给出跨设备节省量。[`load_data`](src/omniglot_learning/common/data.py#L216) · [共享 CNN 布局](src/omniglot_learning/common/backbone.py#L32) · [历史显存记录](AGENTS.md#本地归档结果)

目前可把 **28×28 作为主实验配置**。准确率方面，任务 1 的两个已测配置接近，任务 2 只有阶段性验证证据，任务 3、4 尚待尺寸对照。若要估计分辨率本身的影响，需要另外固定卷积布局和分类头的容量，再改变输入尺寸。
