# Omniglot 学习实验室

使用 Vue 3 和 Vite 构建交互界面，Python 后端复用课程项目中的数据读取、PyTorch 模型、预训练检查点和实验统计。模型计算在 CPU 上完成。

## 本地启动

准备 Python 3.11 或更新版本，以及 Node.js 20.19+（20.x）或 22.12+。

本地文件按下列结构放置。

| 路径 | 内容 |
| --- | --- |
| `data/omniglot-py/` | 解压后的 `images_background/` 和 `images_evaluation/`。数据来源见根目录 [README](../README.md)。 |
| `runs/` | 原实验运行目录及 `config.json`、`checkpoint.pt` 或 `best.pt`。同时保留 `validation.json` 和 `metrics.json`，网页用其展示验证选模信息与归档测试成绩。 |
| `docs/report/` | 任务 5 的 PNG 图件、`analysis_summary.json` 和 `run_inventory.csv`。 |

### 终端 1 启动 Python 后端

在仓库内任一目录（包括 `web/backend/`），先切换到包含 `pyproject.toml` 的仓库根目录。已有课程 `omniglot` 环境时，激活后直接用源码启动。

```bash
cd "$(git rev-parse --show-toplevel)"
conda activate omniglot
PYTHONPATH=src python -m web.backend.server
```

新建 Python 环境时，先在同一个仓库根目录运行 `python -m pip install -e .` 安装课程包与依赖，再启动后端。

### 终端 2 启动 Vue 前端

从仓库内任一目录切换到包含 `package.json` 和 `package-lock.json` 的 `web/frontend/`，直接运行 npm 命令。已经安装过依赖时，可以跳过 `npm ci`。

```bash
cd "$(git rev-parse --show-toplevel)/web/frontend"
npm ci
npm run dev
```

打开 [http://127.0.0.1:5173](http://127.0.0.1:5173)。Vite 将 `/api` 转发到本机的 8765 端口。

也可以在 `web/frontend/` 执行 `npm run build`，再只启动 Python 服务，打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。更换数据、归档或图件位置时，后端接受 `--data-dir`、`--runs-dir` 和 `--report-dir`。更改后端端口后，开发模式启动 Vite 时传入相应的 `OMNIGLOT_API`。

## 浏览实验

| 页面 | 可查看的实际计算 |
| --- | --- |
| 任务 1 · Koch 孪生网络 | 共享 CNN、加权绝对差、Sigmoid 同类分数和二元交叉熵。 |
| 任务 2 · 对比损失 | 单位长度嵌入、归档指定的 L1/L2 最近邻、正负样本对与间隔。 |
| 任务 3 · 三元组网络 | 锚点、正例、负例的平方距离。选择半困难归档时可查看负例筛选。 |
| 任务 4 · 方式 1 | 用 CNN 分类训练学到的特征做未见字符检索，比较分类训练与度量推理。 |
| 任务 4 · 方式 2 | 用闭集 CNN 的 logits 和 Softmax 在 1,623 个已知字符类中预测。 |
| ViT 扩展 | 图块或卷积入口、位置向量、注意力、编码器和不同的 token 读出。 |
| 同字母表扩展 | 骨干特征、全局与局部匹配、视图汇总，以及训练情景与辅助损失。 |
| 任务 5 · 结果分析 | 分类浏览实验图，筛选运行归档，对照代表实验的准确率与成本。 |

- **换图。** 相同任务协议、字母表和抽样种子会复现同一道题。20-way 使用 Lake 固定题库中的查询与候选，闭集使用课程设定的留出书写图。点击候选可查看它的字形、排名和得分。
- **前向传播。** 运算步骤含张量形状、色彩图、数字窗口及对应公式。较大的张量以通道和空间窗口展示。首层卷积可展开真实像素、核权重、逐项乘积和模型输出。ViT 的注意力可切换头。
- **反向传播。** 页面从训练划分抽取样本，用同一检查点计算任务损失、代表层输出梯度和输入梯度。批归一化使用检查点中的运行统计量。带增强的归档可预览增强，任务 2、3 可临时调整损失间隔。学习率控件只计算 SGD 单步预览，实际的训练状态和磁盘权重不参与写入。
- **成绩。** 归档测试准确率来自完整测试集。本次抽样的对错显示在样本面板中。任务 5 的图件和统计表使用课程报告原数据。

首次加载较大的 105×105 Koch 权重时，预测响应可能需要数秒。新增训练归档后，重启后端以刷新可选列表。只有本地存在且格式匹配的预训练检查点可以运行真实模型演示。

## 文件组织

- `frontend/src/App.vue` 组织课程导航、模型选择和请求。
- `frontend/src/SampleStage.vue`、`Explorer.vue`、`TensorMap.vue`、`AnalysisView.vue` 分别负责候选、运算、张量和报告交互。
- `backend/server.py` 提供 HTTP API 和编译后的页面。模型、数据索引和张量捕获分别在 `lab.py`、`samples.py` 和 `trace.py` 中。
