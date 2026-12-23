"""用 PyTorch hooks 捕获真实张量，并为浏览器准备可观察的数值窗口。"""

from collections import Counter
import math

import torch
from torch import nn
from torch.nn import functional as F

from omniglot_learning.experiment.model import ResidualBlock

MATRIX_EDGE = 24
PREVIEW_CHANNELS = 10


def _matrix(values: torch.Tensor, sample_grid: bool = False) -> dict:
    """将矩阵裁为可阅读窗口，空间图过大时按等距离索引选取原始格点。
    Args:
        values (torch.Tensor): 二维张量。
        sample_grid (bool): 是否对较大的空间特征图等距抽样。
    Returns:
        dict: 行数列数与数值窗口，等距抽样时附原始行列索引。
    """
    height, width = values.shape
    sampled = sample_grid and (height > MATRIX_EDGE or width > MATRIX_EDGE)
    if sampled:
        rows = torch.linspace(0, height - 1, min(height, MATRIX_EDGE)).round().long()
        cols = torch.linspace(0, width - 1, min(width, MATRIX_EDGE)).round().long()
        values = values.index_select(0, rows).index_select(1, cols)
    else:
        values = values[:MATRIX_EDGE, :MATRIX_EDGE]
    result = {"rows": values.shape[0], "cols": values.shape[1], "values": values.flatten().tolist()}
    if sampled:
        result["rowIndices"] = rows.tolist()
        result["colIndices"] = cols.tolist()
    return result


def tensor_preview(tensor: torch.Tensor, rows: tuple[int, ...] = (0,)) -> list:
    """截取当前步骤的显示通道、token 矩阵或向量，不改动参加运算的张量。
    Args:
        tensor (torch.Tensor): 需要渲染的张量。
        rows (tuple[int, ...]): 需要显示的行索引。
    Returns:
        list: 每个指定行对应的二维数值窗口列表。
    """
    value = tensor.detach().float().cpu()
    if value.ndim == 0:
        scalar = _matrix(value.reshape(1, 1))
        preview = [[scalar]]
        return preview
    if value.ndim == 1:
        value = value.unsqueeze(0)
    previews = []
    for index in rows:
        if index >= value.shape[0]:
            continue
        sample = value[index]
        if sample.ndim == 3:
            planes = []
            for feature in sample[:PREVIEW_CHANNELS]:
                planes.append(_matrix(feature, sample_grid=True))
            previews.append(planes)
        elif sample.ndim == 2:
            previews.append([_matrix(sample)])
        else:
            vector = sample[:128].flatten()
            columns = min(16, max(1, vector.numel()))
            padding = (-vector.numel()) % columns
            matrix = F.pad(vector, (0, padding)).reshape(-1, columns)
            preview = _matrix(matrix)
            preview["count"] = vector.numel()
            previews.append([preview])
    return previews


def step(
    title, note, tensor=None, *, rows=(0,), formula=None, values=None, detail=None, map_labels=None, gradient=False,
) -> dict:
    """包装一个运算节点，完整形状与采样渲染窗口分开。
    Args:
        title (str): 节点标题。
        note (str): 面向教学的中文说明。
        tensor (torch.Tensor | None): 该节点的真实输出张量。
        rows (tuple[int, ...]): 需要展示的行索引。
        formula (str | None): 对应公式。
        values (dict | None): 附带展示的标量数值。
        detail (dict | None): 卷积逐项复算明细。
        map_labels (tuple[str, ...] | None): 特征图窗口的图注。
        gradient (bool): 是否为梯度节点。
    Returns:
        dict: 前端可渲染的节点数据。
    """
    result = {"title": title, "note": note}
    if tensor is not None:
        result["shape"] = list(tensor.shape)
        result["maps"] = tensor_preview(tensor, rows)
    if formula:
        result["formula"] = formula
    if values is not None:
        result["values"] = values
    if detail is not None:
        result["detail"] = detail
    if map_labels:
        result["mapLabels"] = map_labels
    if gradient:
        result["gradient"] = True
    return result


def convolution_detail(layer, source, output) -> dict:
    """展开第一层卷积的中心像元，逐项复算模型实际输出。
    Args:
        layer (nn.Conv2d): 第一层卷积模块。
        source (torch.Tensor): 进入该层的输入张量。
        output (torch.Tensor): 该层的真实输出张量。
    Returns:
        dict: 中心像元的输入窗口、卷积核、逐项乘积和求和结果。
    """
    output_row = output.shape[-2] // 2
    output_col = output.shape[-1] // 2
    height, width = layer.kernel_size
    pad_y, pad_x = layer.padding
    padded = F.pad(source[0, 0], (pad_x, pad_x, pad_y, pad_y))
    row_offset = output_row * layer.stride[0]
    col_offset = output_col * layer.stride[1]
    window = padded[row_offset:row_offset + height, col_offset:col_offset + width]
    kernel = layer.weight[0, 0].detach()
    products = window * kernel
    if layer.bias is None:
        bias = 0.0
    else:
        bias = float(layer.bias[0].detach())
    dot = float(products.sum())
    result = {
        "row": output_row,
        "col": output_col,
        "channel": 0,
        "patch": _matrix(window),
        "kernel": _matrix(kernel),
        "products": _matrix(products),
        "bias": bias,
        "dot": dot,
        "sum": dot + bias,
        "actual": float(output[0, 0, output_row, output_col]),
    }
    return result


class Capture:
    """监听指定层，按真实执行顺序记录前向节点。"""

    def __init__(self, model: nn.Module, rows: tuple[int, ...]) -> None:
        """保存待监听模型及展示行索引。
        Args:
            model (nn.Module): 已加载检查点的模型。
            rows (tuple[int, ...]): 特征图需要展示的行索引。
        """
        self.model = model
        self.rows = rows
        self.steps = []
        self.handles = []
        self.counts = Counter()
        self.first_convolution = True

    def __enter__(self):
        """注册模块钩子。共享 ReLU 和池化层按其实际执行次数记录。
        Returns:
            Capture: 当前上下文管理器。
        """
        observed_types = (
            nn.Conv2d,
            nn.MaxPool2d,
            nn.ReLU,
            nn.GELU,
            nn.Flatten,
            nn.Linear,
            nn.Sigmoid,
            nn.LayerNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.TransformerEncoderLayer,
            ResidualBlock,
        )
        for name, layer in self.model.named_modules():
            # Transformer 子层由编码块及注意力权重表示；局部辅助头在对应损失页解释。
            internal = ".layers." in name and not isinstance(layer, nn.TransformerEncoderLayer)
            if isinstance(layer, observed_types) and not internal:
                self.handles.append(layer.register_forward_hook(self.hook(name)))
            if name == "backbone.layers.0":
                self.handles.append(layer.register_forward_pre_hook(self.attention))
            if name == "backbone.norm" and hasattr(self.model.backbone, "position_embedding"):
                self.handles.append(layer.register_forward_pre_hook(self.readout))
        return self

    def __exit__(self, exc_type, exc, traceback):
        """及时清除钩子，避免复用缓存模型时重复捕获。
        Args:
            exc_type (type | None): 上下文内未处理异常的类型。
            exc (BaseException | None): 上下文内未处理的异常。
            traceback (object | None): 异常回溯。
        """
        for handle in self.handles:
            handle.remove()

    def attention(self, layer, inputs):
        """记录加位置向量后的序列和第一个编码块四头的真实权重。
        Args:
            layer (nn.TransformerEncoderLayer): 第一个编码器层。
            inputs (tuple[torch.Tensor, ...]): 该层的输入序列。
        """
        tokens = inputs[0]
        self.steps.append(step(
            "输入 token 序列", "第 0 行为 CLS，其余来自图块或卷积网格。模型在这里加上可学习的位置向量。", tokens,
        ))
        with torch.no_grad():
            normalized = layer.norm1(tokens)
            _, weights = layer.self_attn(
                normalized, normalized, normalized, need_weights=True, average_attn_weights=False,
            )
        self.steps.append(step(
            "首层自注意力", "行是查询 token，列是键 token。滑块切换注意力头，每一行的完整权重和为 1。",
            weights, formula="softmax(QKᵀ / √dₕ)",
        ))

    def readout(self, layer, inputs):
        """记录模型实际送入末端归一化的读出向量。
        Args:
            layer (nn.Module): 末端归一化层。
            inputs (tuple[torch.Tensor, ...]): 送入归一化层的特征向量。
        """
        backbone = self.model.backbone
        architecture = backbone.architecture
        if hasattr(backbone, "pool_score_weight"):
            note = "用可学习权重给图块 token 打分，沿位置做 Softmax，再对 token 加权求和。"
            formula = "h = Σⱼ softmax(wᵀtⱼ) · tⱼ"
        elif "mean_pool" in architecture:
            note = "将全部图块 token 的特征取等权平均，排除第 0 个位置的 CLS。"
            formula = "h = mean(t₁, …, tₙ)"
        else:
            note = "使用第 0 个位置的 CLS 向量作为整张图的特征。"
            formula = "h = t₀"
        self.steps.append(step("图像 token 读出", note, inputs[0], formula=formula))

    def hook(self, name: str):
        """用模块语义和真实输出组织一个可阅读的运算步骤。
        Args:
            name (str): 模块在模型中的完整名称。
        Returns:
            Callable: 注册到模块的前向钩子。
        """
        def collect(layer, inputs, output):
            self.counts[name] += 1
            call_index = self.counts[name]
            detail = None
            formula = None
            map_labels = None
            rows = self.rows
            if isinstance(layer, nn.Conv2d):
                title = f"卷积 · {name.rsplit('.', 1)[-1]}"
                note = (
                    f"使用 {layer.kernel_size[0]}×{layer.kernel_size[1]} 的卷积核提取局部响应，"
                    f"步长 {layer.stride}，填充 {layer.padding}。"
                )
                if self.first_convolution:
                    self.first_convolution = False
                    detail = convolution_detail(layer, inputs[0], output)
                    formula = "输出像元 = Σ(输入窗口 × 卷积核) + 偏置"
            elif isinstance(layer, nn.ReLU):
                if name.endswith("backbone.relu"):
                    title = f"ReLU · {call_index}"
                else:
                    title = "ReLU"
                note = "负响应归零，非负响应保留。"
                formula = "ReLU(x) = max(0, x)"
            elif isinstance(layer, nn.GELU):
                title = "GELU"
                note = "以标准正态分布累积概率为权重，平滑地缩放每个响应。"
                formula = "GELU(x) = x·Φ(x)"
            elif isinstance(layer, nn.MaxPool2d):
                title = f"最大池化 · {call_index}"
                note = "用窗口内最大的响应代表这块区域，空间尺寸缩小，通道数保持。"
            elif isinstance(layer, nn.Flatten):
                title = "展平"
                note = "按固定顺序将各通道的空间网格排列为一维向量。"
            elif isinstance(layer, nn.Linear):
                title = "线性投影"
                note = "每个输出是输入向量的加权和，含偏置的层再加偏置。"
                formula = "z = Wx + b"
                if name == "classifier":
                    title = "分类 logits"
                    note = "每个值对应训练词表中的一个类别，最大值用于预测。"
                elif name == "similarity_layer":
                    title = "加权绝对差"
                    note = f"对每个候选分别将 {layer.in_features} 个绝对差乘以共享评分权重并求和。"
                    formula = "s = Σ wⱼ |h_qⱼ − h_cⱼ|"
                    rows = (0,)
                    map_labels = ("候选 1 · logit",)
            elif isinstance(layer, nn.TransformerEncoderLayer):
                index = int(name.rsplit(".", 1)[-1]) + 1
                title = f"编码器 · {index}"
                note = "先做归一化与多头自注意力，再做归一化与前馈网络。两个子层都加回残差。"
            elif isinstance(layer, nn.LayerNorm):
                title = "层归一化"
                note = "对每个特征向量的维度做归一化，再应用可学习缩放与偏移。"
            elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                title = "批归一化"
                note = "推理使用检查点中的均值和方差，再套用该层的缩放与偏移。"
            elif isinstance(layer, ResidualBlock):
                title = f"残差块 · {name}"
                note = "将卷积分支与捷径相加，再经过 ReLU。"
            else:
                title = "Sigmoid 嵌入"
                note = "将每个特征压到 0 与 1 之间，之后用于孪生相似度计算。"
                formula = "σ(z) = 1 / (1 + exp(−z))"
            node = step(title, note, output, rows=rows, formula=formula, detail=detail, map_labels=map_labels)
            self.steps.append(node)
        return collect


def gradient_stat(name: str, parameter: torch.Tensor, gradient: torch.Tensor) -> dict:
    """选择该层绝对梯度最大的元素，为更新演示保留真实数值。
    Args:
        name (str): 参数名称。
        parameter (torch.Tensor): 当前权重张量。
        gradient (torch.Tensor): 该权重的梯度张量。
    Returns:
        dict: 最大梯度元素的位置、数值及整层梯度的均方根。
    """
    flat = gradient.detach().flatten()
    index = int(flat.abs().argmax())
    weight = float(parameter.detach().flatten()[index])
    gradient_value = float(flat[index])
    rms = float(torch.linalg.vector_norm(flat) / math.sqrt(flat.numel()))
    result = {
        "name": name,
        "shape": list(gradient.shape),
        "index": index,
        "weight": weight,
        "gradient": gradient_value,
        "rms": rms,
    }
    return result
