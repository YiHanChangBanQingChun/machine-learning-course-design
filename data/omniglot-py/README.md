# Omniglot 图像数据集

本目录包含作者发布的标准 Omniglot 图像划分。共有 50 套字母系统、1,623 个手写字符类别和 32,460 张 105 × 105 的 PNG。每个字符由 20 位不同的人各书写一次。[作者的数据集说明](https://github.com/brendenlake/omniglot#contents)

## 本地数据与完整性

| 划分 | 原始 ZIP | 字母系统 | 字符类别 | PNG 数量 |
| --- | --- | ---: | ---: | ---: |
| 背景集 | `images_background.zip` | 30 | 964 | 19,280 |
| 评估集 | `images_evaluation.zip` | 20 | 659 | 13,180 |
| 合计 | | 50 | 1,623 | 32,460 |

两个 ZIP 的 MD5 均与 torchvision 的预期值一致，解压后的 32,460 张 PNG 已逐文件与对应 ZIP 条目比对，路径和内容均一致。两套数据也通过了 `download=False` 的加载检查。[torchvision 源码](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/omniglot.html)

```text
omniglot-py/
├── README.md
├── images_background.zip
├── images_background/<字母系统>/<字符目录>/*.png
├── images_evaluation.zip
└── images_evaluation/<字母系统>/<字符目录>/*.png
```

## 作者仓库中的其他压缩包

- `images_background_small1.zip` 和 `images_background_small2.zip` 是两套用于更严格实验的精简背景集，每套只有 5 套字母系统，沿用同一个标准评估集。
- `strokes_background.zip`、`strokes_evaluation.zip` 和 `strokes_background_small{1,2}.zip` 提供对应划分的原始笔画轨迹，每条轨迹记录位置和时间 `(x, y, t)`。使用 PNG 做图像分类只需要本地已有的两个图像 ZIP。
- 若要复现作者论文定义的 one-shot 分类任务，作者在 `python/one-shot-classification/` 下提供了 `all_runs.zip`，其中包含预设评估任务。[作者的 Python 数据说明](https://github.com/brendenlake/omniglot#python)

## 用 torchvision 离线加载

从 `machine-learning-course-design` 项目根目录运行以下代码。保留两个原始 ZIP，torchvision 会用它们做完整性检查。[torchvision 文档](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.Omniglot.html)

```python
from torchvision.datasets import Omniglot

background = Omniglot(root="./data", background=True, download=False)
evaluation = Omniglot(root="./data", background=False, download=False)

print(len(background), len(evaluation))  # 19280 13180
```

沿用作者的划分时，用背景集学习特征或进行元学习，把评估集用于最终的一样本分类评估。复现其他论文时，以该论文使用的划分和任务采样方式为准。[作者的数据划分说明](https://github.com/brendenlake/omniglot#contents)

数据集引用：Lake, B. M., Salakhutdinov, R., & Tenenbaum, J. B. (2015). *Human-level concept learning through probabilistic program induction*. Science, 350(6266), 1332–1338. [论文](https://doi.org/10.1126/science.aab3050)
