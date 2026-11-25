# Omniglot 同字母表 20-way 1-shot 实验

这个实验沿用任务 1 的公开版 Omniglot 划分。训练集为 30 个背景字母表、964 类、每类 12 个书写编号，共 11,568 张。验证和测试各保留 10 个字母表及每类 4 个书写编号。正式测试沿用 Lake 的 `all_runs.zip` 清单，共 20 组，每组独立分类 20 张查询图，所有候选与查询属于同一字母表。每个候选类别只提供一张真实支持图。Koch 等（2015）表 2 的对照是 92.0%。Koch 给出了划分规模与出题规则，当前项目使用公开数据目录和 Lake 固定清单，论文训练清单和逐题预测不可得。[Koch 原文](https://www.cs.toronto.edu/~zemel/documents/oneshot1.pdf) · [Lake 官方项目](https://github.com/brendenlake/omniglot)

## 选模与结题条件

- 2026-11-24 在首次正式测试前设定验收标准。测试至少 380/400（95.00%，比论文高至少 3.00 个百分点），且逐题 Wilson 95% 区间下限超过 92.0%。该区间把查询作为观测单位，同组查询共享支持图，应作为描述性区间理解。
- 用验证字母表生成固定的 120 组同字母表任务，共 2,400 次查询。所有设置和训练种子共用种子 1729 的验证题，按正确数选检查点，并列时取验证交叉熵更低者。验证样本会跨组复用。换模型、调增强和选推理视图均只依据验证结果。
- 测试按查询单独打分并取最高分。各查询可独立得到相同结果，无测试集微调、批次统计更新、查询间联合分配或附加外部训练数据。
- 每轮计时含训练和验证。按实测检查 300 秒预算，保存最佳权重和末轮状态。归档保留每轮更新数及输入张数，便于比较不同训练批量。

## 结构与研究依据

任务 1 的共享编码思想保留到两条分支。以原始 105×105 图像的墨迹边界为中心，保持长宽比缩放到边长最多 34，再填到 40×40。共享残差 CNN 从 10×10 和 5×5 两层读出，把特征对齐到 5×5，展平投影到单位长度的 256 维全局向量。以余弦相似度区分该组 20 个候选。训练每类有一张支持图和若干不同书写编号的查询，附加训练字符的余弦分类损失。小字母表用其他训练类补齐到 20-way。离线验证仅使用同字母表任务。[残差网络](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Prototypical Networks](https://arxiv.org/abs/1703.05175) · [辅助表征学习](https://arxiv.org/abs/2003.11539)

局部分支为 25 个栅格位置各生成一个 48 维单位向量。对每个查询和候选的栅格向量计算两两余弦，扣除随位置平方距离增加的代价。在两个方向上各取最佳局部对应并平均，以兼顾候选里的多余笔画和遗漏笔画。最终按权重融合全局与局部分数，训练目标和推理使用同一评分。达标模型使用的 5×5 对称匹配借鉴了局部描述子和成对关系匹配的思想。Snell 等报告的 96.0% 使用不同的字符划分与测试出题方式。Polis 与 Ilin 在 Lake 题库上报告了背景集训练的成对注意力结果，并单独列出了使用查询间联合分配的设置。[DN4](https://arxiv.org/abs/1903.12290) · [AttentiveMatcher](https://arxiv.org/abs/2111.04313)

达标的第 02 组使用训练时的小仿射增强，并把 0°、90°、180°、270° 方向标记为不同训练类别。正式评分时，对每张查询图和每张候选图独立施加同一组直角旋转，分别计算四次成对相似度并取平均。每类仍只提供一张真实支持图。第 03 组另用 56×56 输入、7×7 网格和平滑弹性增强，在局部分数上叠加读取双向匹配值的对称关系头。

## 复现

在仓库根目录用安装了项目依赖的 Python 执行。已有运行直接评估可以逐题复核归档。需要断点续跑时使用原运行路径和 `train --resume`，命令从该目录的配置和 `last.pt` 恢复。

批量复跑三组训练及已锁定的评估协议使用 `bash script/run_experiments.sh experiment`。归档位置和设备设置见[批量复现](../../../README.md#批量复现)。

```bash
# 复核已经归档的正式试验
omniglot experiment evaluate --device cpu --split test \
  --views quarter --run-dir runs/experiment/02-local-rotations-seed42

# 用同一配方训练到新目录
omniglot experiment train --device mps \
  --run-dir runs/experiment/02-local-rotations-seed42-repeat --seed 42 \
  --image-size 40 --local-weight 0.55 --quarter-turns \
  --queries 2 --steps 100 --epochs 40 --patience 12
```

最佳权重是 `best.pt`，末轮恢复状态是 `last.pt`。正式测试通过 `metrics.json` 和 `predictions.json` 归档。再次以锁定的四直角设置运行测试时，程序会核对 400 道题的预测位置。正式结果归档后，可用 `evaluate --split test --views single --diagnostic-dir 目录` 单独保存诊断。

具体运行及结果见 [实验记录](EXPERIMENTS.md)。
