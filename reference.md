# Omniglot 实验报告参考资料

核对日期 2026-11-22。收录项目讨论中用到的论文、补充材料、课程报告、作者仓库和实现文档。实验的实际配置与数值以本地归档为准。[实验记录](AGENTS.md) · [运行与配置](README.md) · [课程要求核对](course-audit.md)

| 报告位置 | 优先查阅 |
| --- | --- |
| 数据集与评测协议 | [Lake 数据集与评测清单](#数据集与评测协议) |
| 任务 1 · 共享 CNN、加权绝对差与仿射增强 | [Koch 原文图 4、§3–4 与表 1–2](#任务-1--孪生网络复现) |
| 任务 2、3 · 间隔、距离与样本构造 | [DrLIM、FaceNet 与 Omniglot 相关实验](#任务-2-与任务-3--对比损失与三元组损失) |
| 任务 3 扩展 · 困难样本挖掘 | [半困难负例、易混类别与难度分布](#任务-3-扩展--困难样本挖掘) |
| 任务 4 · 特征最近邻、闭集直接分类 | [Matching Networks 的分类基线与 Boutin 补充材料](#任务-4--两种常规分类基线) |
| Transformer 扩展 · 结构设计与训练比较 | [ViT、卷积入口、平均读出、SeqPool 与架构备选](#transformer-骨干与训练) |
| 任务 5 · 结果比较、训练诊断 | [各类结果的引用口径](#讨论与引用口径) |

## 数据集与评测协议

- **Lake, Salakhutdinov 和 Tenenbaum（2015）。** *Human-level concept learning through probabilistic program induction*. **Science**, 350(6266), 1332–1338。用于引用 Omniglot 与人类单样本概念学习研究的背景。本文的概率程序归纳模型可作为相关工作介绍。[论文 DOI 10.1126/science.aab3050](https://doi.org/10.1126/science.aab3050) · [作者公开稿](https://www.cs.princeton.edu/~bl8144/papers/LakeEtAl2015Science.pdf)
- **Omniglot 作者仓库。** 提供 50 个字母表、1,623 个字符、每字符 20 张图的发布数据，官方数据包按 30 个背景字母表与 20 个评估字母表组织。仓库另有作者的一次学习评测包。本项目任务 1–3 与任务 4 方式 1 按讲义划出训练、验证、测试，并用本地清单对齐官方测试的查询和候选。报告宜同时给出课程划分和测试清单的来源。[作者仓库](https://github.com/brendenlake/omniglot) · [官方评测包](https://github.com/brendenlake/omniglot/blob/master/python/one-shot-classification/all_runs.zip) · [项目固定测试清单](src/omniglot_learning/common/lake_test_episodes.json)
- **Lake、Salakhutdinov 和 Tenenbaum（2019）。** *The Omniglot challenge: a 3-year progress report*. **Current Opinion in Behavioral Sciences**。作者回顾了后续研究如何变更类别划分和测试抽样。用于解释外部 Omniglot 成绩为何需要按协议解读，尤其要检查候选是否来自同一字母表、训练时见过哪些字符、测试使用几路几样本。[作者稿及版本信息](https://arxiv.org/abs/1902.03477)
- **课程材料。** 写实验设置时引用课程讲义《期末大作业》第 4–8 页及项目对应的配置。任务 1–3 与任务 4 方式 1 各用 320 次验证查询，并共享 400 次同字母表 20-way 1-shot 正式查询。任务 4 方式 2 与 ViT 使用 1,623 类的每类 12／4／4 样本划分。[项目协议核对](course-audit.md)

## 任务 1 · 孪生网络复现

- **Koch、Zemel 和 Salakhutdinov（2015）。** *Siamese Neural Networks for One-shot Image Recognition*. **ICML Deep Learning Workshop**。图 4 与 §3–4 用于引用共享卷积编码器、可学习加权绝对差、sigmoid、二元交叉熵、训练配对和仿射副本。报告应说明本地 28×28 课程适配与 105×105 论文尺寸版的区别，以及实际采用的逐层参数。[作者稿](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf)
- **Koch（2015）学位论文。** §3.4 和附录 A.2 说明正负训练对共享锚图和书写编号。附录 A.1 给出 one-shot 出题流程。§3.4 给出成对测试规模，§5.1 说明概率阈值由验证集选择。[学位论文原文镜像](https://paperzz.com/doc/6990775/siamese-neural-networks-for-one)
- **论文基准查表。** 表 1 是同类／异类成对分类的测试准确率，随配对数量和增强条件变化。表 2 的 **92.0%** 是作者最佳卷积孪生网络的 one-shot 分类测试准确率，表中未展开该结果对应的完整训练组合。引用时应分别标注指标，并注明为原文结果。[Koch 原文，表 1–2](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf) · [本地基准记录](AGENTS.md#论文基准)

## 任务 2 与任务 3 · 对比损失与三元组损失

### 任务 2 · 对比损失

- **Hadsell、Chopra 和 LeCun（2006）。** *Dimensionality Reduction by Learning an Invariant Mapping*. **CVPR**。DrLIM 给出带间隔的经典对比损失，相似对在嵌入空间被拉近，非相似对在距离小于间隔时受到惩罚。论文实验使用 MNIST、NORB 等数据。报告可引用损失公式、边界与近邻思想，同时说明本项目的间隔按固定 Omniglot one-shot 验证查询选择，欧氏和曼哈顿距离是本项目的推理对照。[DrLIM 原文](https://www.cs.toronto.edu/~hinton/csc2535/readings/hadsell-chopra-lecun-06-1.pdf)
- **park31821/siamese-network。** 相关的 Omniglot 公共实现，使用对比损失与三元组损失做相似性判断。适合了解实现思路。其结果使用图像相似性评测口径，与本项目固定 400 次 20-way 查询的集成结果分别解读。[GitHub 仓库](https://github.com/park31821/siamese-network)

### 任务 3 · 三元组损失

- **Schroff、Kalenichenko 和 Philbin（2015）。** *FaceNet: A Unified Embedding for Face Recognition and Clustering*. **CVPR**。§3.1–3.2 说明单位嵌入上的平方欧氏三元组损失和在线三元组挖掘。用于引用锚点、同类正样本、异类负样本及间隔公式。FaceNet 实验是人脸识别，本项目按课程规则生成 Omniglot 三元组并验证间隔设置。[FaceNet 原文 §3](https://arxiv.org/pdf/1503.03832#page=3)
- **爱丁堡大学 MLP 课程 G81（2018）。** *MLP Coursework 4: One-shot learning with Omniglot*. 公开课程报告，在 Omniglot 同字母表 20-way 1-shot 任务对比孪生与三元组 CNN。其采样及训练设置见方法章节。文中 **89.25%** 对应使用 *global loss* 的最终模型，标准三元组损失的结果可查 §4.4 表 1。引用时标明课程报告与具体损失变体。[课程报告 §4.4](https://www.inf.ed.ac.uk/teaching/courses/mlp/IBMPrize2018/G081.pdf#page=7)
- **Liu 等（2025）。** *Towards few-shot learning with triplet metric learning and Kullback–Leibler optimization*. **Complex & Intelligent Systems**, 11, 313。把三元组度量与 KL 优化结合，用 episodic 实验评估 Omniglot 等数据集。适合说明三元组度量研究的后续方向。文中表 3 的半监督设定与本项目课程训练口径有差异。[期刊论文 DOI 10.1007/s40747-025-01935-4](https://link.springer.com/article/10.1007/s40747-025-01935-4)

### 任务 3 扩展 · 困难样本挖掘

- **Schroff、Kalenichenko 和 Philbin（2015），FaceNet §3.2。** 半困难负例的平方距离大于锚点到正例的平方距离，且仍处在三元组间隔内。作者在人脸识别中观察到，训练早期总选最难的负例可能导致嵌入退化。项目借用半困难区间，在每轮编码得到的训练嵌入中筛选候选。随机热身、混采比例和同字母表同编号约束是本项目的实验设置。[FaceNet §3.2](https://arxiv.org/pdf/1503.03832#page=4)
- **Triantafillou 等（ICLR 2020）。** *Meta-Dataset: A Dataset of Datasets for Learning to Learn from Few Examples*。Omniglot 的每轮候选字符取自同一个字母表，使识别发生在表内。项目沿用同字母表约束，并按课程评测中的查询与候选书写编号组织三元组。[Meta-Dataset §3.2](https://arxiv.org/html/1903.03096v4#S3.SS2)
- **Li、Han、Wang、Jiang 和 Long（ECML PKDD 2020）。** *Confusable Learning for Large-class Few-Shot Classification*。作者以动态混淆矩阵提高易混候选类别进入训练任务的概率。在 Omniglot 2,636-way 5-shot 试验中，表 2 的 ProtoNet 测试准确率从 69.90% 升至 73.21%。这里引用的是根据模型当前混淆程度选择候选的研究思路，项目用自身的 20-way 1-shot 对照估计收益。[方法与表 2](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2020/lncs12458/lncs12458697.pdf)
- **Arnold、Dhillon、Ravichandran 和 Soatto（NeurIPS 2021）。** *Uniform Sampling over Episode Difficulty*。在 Mini-ImageNet 和 Tiered-ImageNet 上比较整组任务的难度采样，难度均匀采样在多数比较中表现居前。这支持保留难度多样性的实验设计。项目比较的是单个三元组的采样策略，实际收益用训练预算相同的逐轮随机组来衡量。[原论文 §5.3](https://proceedings.neurips.cc/paper_files/paper/2021/file/0b3f44d9054402de39441e165a4bdfe0-Paper.pdf)
- **爱丁堡大学 MLP 课程 G81（2018），§4.3。** 这份公开课程报告中的 Omniglot 20-way 1-shot 验证准确率，随机采样为 74.38%，困难正样本为 77.18%，报告所用的困难负样本策略为 73.75%。其负例策略先随机选一个异类，再在该类中取最近的图像，属于另一种候选选择规则。报告可作为困难正例后续对照的参考。[采样对照](https://www.inf.ed.ac.uk/teaching/courses/mlp/IBMPrize2018/G081.pdf#page=6)

## 任务 4 · 两种常规分类基线

- **方式 1，Vinyals 等（2016）。** *Matching Networks for One Shot Learning*. **NeurIPS**。§4.1.1 与表 1 的 **Baseline Classifier** 先训练已知字符分类器，再用预分类特征在新字符上做最近邻。对应本项目的“分类器学特征，处理新字符时用距离匹配”。单位归一化后，欧氏距离排序与余弦相似度排序等价，因为平方欧氏距离为 $2-2\cos\theta$。原文从 1,200 个字符训练，测试抽样可跨字母表。报告应将本文真正参考的分类基线与 Matching Networks 主模型分别说明。[原论文 §4.1.1](https://proceedings.neurips.cc/paper/2016/file/90e1357833654983612fb05e3ec9148c-Paper.pdf#page=5) · [表 1](https://proceedings.neurips.cc/paper/2016/file/90e1357833654983612fb05e3ec9148c-Paper.pdf#page=6)
- **方式 2，Boutin、Singhal、Thomas 和 Serre（2022）。** *Diversity vs. Recognizability: Human-like generalization in one-shot generative models*. **NeurIPS**。补充材料 **§S17 与图 S21** 给出交叉熵训练的 1,623 类常规 CNN，训练与测试共享类表，每类取 18 张训练、2 张测试。可引用作闭集分类和过拟合曲线分析的先例。本项目用 12／4／4，并通过独立验证集选权重。§S17 在补充 PDF 的阅读器第 24 页，论文印刷页码为 38。[论文与材料入口](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8402cf3031d649066ada24514739f0dd-Abstract-Conference.html) · [补充材料 §S17](https://proceedings.neurips.cc/paper_files/paper/2022/file/8402cf3031d649066ada24514739f0dd-Supplemental-Conference.pdf#page=24) · [作者代码](https://github.com/serre-lab/diversity_vs_recognizability)

## Transformer 骨干与训练

### 已用于设计或解释本项目的对照

| 来源及查阅位置 | 在本项目中的用途 |
| --- | --- |
| **Dosovitskiy 等（ICLR 2021）**，*An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale*。§3.1 与图 1，附录 D.2、D.3。 | 引用图块投影、位置嵌入、CLS、编码器和分类读出。D.2 支持把深度、宽度和图块粒度作为不同的研究轴。D.3 对照 CLS 与全局平均池化，提醒学习率可影响比较。28×28、4×4 图块及约 100 万参数是本项目的适配设定。[模型原文](https://arxiv.org/pdf/2010.11929#page=3) · [附录 D.2–D.3](https://arxiv.org/pdf/2010.11929#page=16) |
| **Xiao 等（NeurIPS 2021）**，*Early Convolutions Help Transformers See Better*。图 1，§5.1–5.3。 | 支持以重叠的小卷积替代单次图块投影，再观察早期学习速度及优化敏感性。论文证据来自 ImageNet。本项目只用两层 3×3 卷积，并通过同一 Omniglot 划分的对照量化其效果。[会议论文及材料](https://papers.neurips.cc/paper_files/paper/2021/hash/ff1418e8cc993fe8abcfe3ce2003e5c5-Abstract.html) |
| **Beyer、Zhai 和 Kolesnikov（2022，预印本）**，*Better plain ViT baselines for ImageNet-1k*。表 1。 | 作为等权平均读出和训练配方的对照先例。文中用 ImageNet-1k，并在特定增强、位置嵌入与学习率设置下做消融。项目保留 CLS 参与编码，平均时只读取图像 token。[消融表](https://arxiv.org/pdf/2205.01580#page=2) |
| **Hassani 等（2021，arXiv v4 修订于 2022）**，*Escaping the Big Data Paradigm with Compact Transformers*。§3.3、图 2、表 1 与附录 F。 | CCT 启发了卷积入口和 SeqPool。SeqPool 为各位置打分，经 softmax 后加权求和。本项目在等权平均和 SeqPool 两组编码中都保留 CLS，SeqPool 打分从等权初始化。原文表 1 在 CIFAR-10 上报告 CCT-7/3×2、ViT-Lite-7/4、ResNet110 分别为 95.04%、93.57%、95.08%，可作小图分类的外部例子。引用时注明模型规模与训练配方。[方法原文](https://arxiv.org/pdf/2104.05704#page=5) · [表 1](https://arxiv.org/pdf/2104.05704#page=7) · [作者仓库](https://github.com/SHI-Labs/Compact-Transformers) |
| **Steiner 等（TMLR 2022）**，*How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers*。 | 可引用为训练预算、数据增强、正则化与模型规模存在相互作用的外部证据。本项目 ±1 像素训练平移和 SGD／AdamW 的实际得分，以同数据划分的本地对照为准。[正式发表版本的作者稿](https://arxiv.org/abs/2106.10270) |

### 讨论过的架构备选与相关成果

- **ConViT，d’Ascoli 等（ICML 2021）。** *ConViT: Improving Vision Transformers with Soft Convolutional Inductive Biases*。通过门控位置自注意力让早期层从偏重局部位置开始，再学习更远位置的关系。可用于说明在注意力内部引入局部性的另一种途径。[论文](https://proceedings.mlr.press/v139/d-ascoli21a.html) · [作者代码](https://github.com/facebookresearch/convit)
- **Swin，Liu 等（ICCV 2021）。** *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*。用窗口内注意力、移窗及图块合并组织多尺度特征。原始配置的窗口为 7×7。当前项目经卷积得到 7×7 token 网格，直接使用该窗口会覆盖整个首层网格，采用 Swin 做对照需相应设计窗口和层级。[论文及附录 A1](https://arxiv.org/pdf/2103.14030#page=10)
- **DeiT，Touvron 等（ICML 2021）。** *Training data-efficient image transformers & distillation through attention*。涵盖面向数据效率的训练策略和蒸馏 token。适合讨论训练配方如何改变 ViT 表现，并明确是否使用教师模型。[会议论文](https://proceedings.mlr.press/v139/touvron21a.html)
- **Money 等（2026，预印本）。** *Where to Bind Matters: Hebbian Fast Weights in Vision Transformers for Few-Shot Character Recognition*。在 Omniglot 用 84×84 图和原型网络比较 ViT、DeiT、Swin。表 II 的基础 Swin、ViT 在 5-way 1-shot 分别为 **95.9%**、**94.1%**。这些数字用于说明已有 Transformer 字符识别对照，属于类别不交叠的 5-way 少样本评测，与本项目 28×28、1,623 类闭集准确率口径不同。[预印本 §IV–V 与表 II](https://arxiv.org/html/2605.02920v1#S5)

## 讨论与引用口径

| 需要讨论的问题 | 报告中对应的证据 |
| --- | --- |
| **任务 1–4 的成绩如何横向比较** | 任务 1–3 与任务 4 方式 1 用同一批 400 次 20-way 查询，可以比较正确数和错题分布。任务 1 的成对测试衡量同类／异类二分类。任务 4 方式 2 和 ViT 衡量已知类别的新书写样本，单列闭集表。外部结果应注明划分、输入尺寸、way／shot 和候选抽样。 |
| **间隔、距离和样本构造** | 损失定义分别引用 DrLIM 和 FaceNet。具体间隔、正负样本规则、样本数、距离选优和仿射副本由自己的配置、代码及验证结果支撑。测试结果记录验证选中的配置，并保留候选对照的各次独立运行。 |
| **ViT 前期 Top-1 低，随后抬升** | 用同一运行的损失和准确率解释。交叉熵随真实类别概率变化，Top-1 随第一名变化；加引用时可用框架的定义。轮次、动量和学习率以本项目日志及调度代码为准。论文关于 ViT 优化敏感性的结果可放在相关工作，具体拐点原因需要受控实验确认。 |
| **结构、增强、优化器与耗时** | 引用 ViT、CCT 等资料交代设计动机。卷积入口、等权平均、SeqPool、±1 像素平移与 AdamW 的实际收益用本地同口径对照。区分最佳验证与独立测试，并记录种子、输入、设备、精度、轮次与选模规则。源码支持的位置敏感性诊断注明使用哪份数据。 |

实现定义与代码核对入口。[PyTorch 交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html) · [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [本地 SGD 调度](src/omniglot_learning/common/runtime.py) · [本地 ViT 结构](src/omniglot_learning/task_t/model.py) · [训练与实验记录](AGENTS.md)
