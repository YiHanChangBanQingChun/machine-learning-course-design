"""用于 28×28 和 81×81 灰度字符的轻量 Vision Transformer。"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


IMAGE_SIZE = 28
PATCH_SIZE = 4
FEATURE_DIM = 128
NUM_LAYERS = 4
NUM_HEADS = 4
FEEDFORWARD_DIM = 512
PATCHES_PER_SIDE = IMAGE_SIZE // PATCH_SIZE
NUM_PATCHES = PATCHES_PER_SIDE * PATCHES_PER_SIDE
PATCH_PIXELS = PATCH_SIZE * PATCH_SIZE
CONV_STEM_CHANNELS = 16
CONV_STEM_FIRST_STRIDE = 2
TRANSFORMER_ARCHITECTURE = "vit28"
CONV_STEM_ARCHITECTURE = "vit28_conv_stem"
MEAN_POOL_ARCHITECTURE = "vit28_mean_pool"
CONV_MEAN_POOL_ARCHITECTURE = "vit28_conv_mean_pool"
CONV_SEQ_POOL_ARCHITECTURE = "vit28_conv_seq_pool"
CONV_MEAN_POOL_DEPTH6_ARCHITECTURE = "vit28_conv_mean_pool_depth6"
CONV_MEAN_POOL_GRID14_ARCHITECTURE = "vit28_conv_mean_pool_grid14"
CONV_MEAN_POOL_81_ARCHITECTURE = "vit81_conv_mean_pool"
CONV_MEAN_POOL_81_MLP768_ARCHITECTURE = "vit81_conv_mean_pool_mlp768"
KAIMING_81_ARCHITECTURE = "vit81_conv_mean_pool_kaiming"
UNSHUFFLE_81_ARCHITECTURE = "vit81_unshuffle_conv_mean_pool"
STRIDE2_81_ARCHITECTURE = "vit81_stride2_conv_mean_pool"
# 81×81 优化对照：相同 token 网格下更换初始化，以及两种保留输入像素的卷积入口。
OPTIMIZED_81_ARCHITECTURES = (
    KAIMING_81_ARCHITECTURE,
    UNSHUFFLE_81_ARCHITECTURE,
    STRIDE2_81_ARCHITECTURE,
)
VIT81_ARCHITECTURES = (
    CONV_MEAN_POOL_81_ARCHITECTURE,
    CONV_MEAN_POOL_81_MLP768_ARCHITECTURE,
    *OPTIMIZED_81_ARCHITECTURES,
)
# 每项依次为输出通道、卷积核、步长和填充。历史入口完整输入经 81 → 27 → 14 → 7。
CONV_STEM_81_LAYERS = ((16, 5, 3, 2), (32, 3, 2, 1), (FEATURE_DIM, 3, 2, 1))


@dataclass(frozen=True)
class ConvStemLayer:
    """记录卷积入口一层网络的输出通道、核大小、步长和填充。"""

    out_channels: int
    kernel_size: int
    stride: int
    padding: int


UNSHUFFLE_81_FACTOR = 3
# 先按 3×3 像素块重排成通道，再用三层卷积压到 7×7。重排不丢弃任何输入像素。
UNSHUFFLE_81_LAYERS = (
    ConvStemLayer(32, 3, 1, 1),
    ConvStemLayer(64, 3, 2, 1),
    ConvStemLayer(FEATURE_DIM, 3, 2, 1),
)
# 三次步长 2 的下采样把 81 压到 11×11，保留更密的空间 token。
STRIDE2_81_LAYERS = (
    ConvStemLayer(32, 3, 2, 1),
    ConvStemLayer(64, 3, 2, 1),
    ConvStemLayer(FEATURE_DIM, 3, 2, 1),
)
VIT_ARCHITECTURES = (
    TRANSFORMER_ARCHITECTURE,
    CONV_STEM_ARCHITECTURE,
    MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
    *VIT81_ARCHITECTURES,
)
CONV_STEM_ARCHITECTURES = (
    CONV_STEM_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
    *VIT81_ARCHITECTURES,
)
MEAN_POOL_ARCHITECTURES = (
    MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
    *VIT81_ARCHITECTURES,
)


def vit_image_size(architecture: str) -> int:
    """返回骨干对照使用的输入边长，课程 CNN 和旧 ViT 均使用 28。
    Args:
        architecture (str): 本实验的 ViT 布局名。
    Returns:
        int: 输入图像边长。
    """
    if architecture in VIT81_ARCHITECTURES:
        image_size = 81
    else:
        image_size = IMAGE_SIZE
    return image_size


def vit_feedforward_dim(architecture: str) -> int:
    """只在高分辨率容量对照中加宽前馈层。
    Args:
        architecture (str): 本实验的 ViT 布局名。
    Returns:
        int: Transformer 前馈层宽度。
    """
    if architecture == CONV_MEAN_POOL_81_MLP768_ARCHITECTURE:
        feedforward_dim = 768
    else:
        feedforward_dim = FEEDFORWARD_DIM
    return feedforward_dim


def vit_conv_stem_layers(architecture: str) -> tuple[ConvStemLayer, ...] | None:
    """返回 81×81 入口逐层卷积规格，其他布局返回 None 并使用原入口。

    Args:
        architecture (str): 本实验的 ViT 布局名。

    Returns:
        tuple[ConvStemLayer, ...] | None: 依次执行的卷积层；线性图块或 28×28 入口为 None。
    """
    if architecture in (
        CONV_MEAN_POOL_81_ARCHITECTURE,
        CONV_MEAN_POOL_81_MLP768_ARCHITECTURE,
        KAIMING_81_ARCHITECTURE,
    ):
        layers = tuple(ConvStemLayer(*layer) for layer in CONV_STEM_81_LAYERS)
        return layers
    if architecture == UNSHUFFLE_81_ARCHITECTURE:
        return UNSHUFFLE_81_LAYERS
    if architecture == STRIDE2_81_ARCHITECTURE:
        return STRIDE2_81_LAYERS
    return None


def vit_unshuffle_factor(architecture: str) -> int:
    """返回进入卷积前把像素块重排为通道的边长，1 表示保持原图。

    Args:
        architecture (str): 本实验的 ViT 布局名。

    Returns:
        int: 像素重排边长；只有 unshuffle 入口返回大于 1 的值。
    """
    if architecture == UNSHUFFLE_81_ARCHITECTURE:
        return UNSHUFFLE_81_FACTOR
    return 1


def vit_uses_kaiming_stem(architecture: str) -> bool:
    """返回卷积入口是否使用 Kaiming 初始化。

    Args:
        architecture (str): 本实验的 ViT 布局名。

    Returns:
        bool: 优化入口为 True；历史 ViT 保持原 xavier 初始化，便于旧归档复核。
    """
    uses_kaiming = architecture in OPTIMIZED_81_ARCHITECTURES
    return uses_kaiming


def vit_stem_summary(architecture: str) -> str:
    """给出结构图使用的入口文字说明，并按规格计算各阶段特征图边长。

    Args:
        architecture (str): 81×81 ViT 布局名。

    Returns:
        str: 多行入口描述，包含下采样后的特征图边长。

    Raises:
        ValueError: 布局不是 81×81 ViT。
    """
    stem_layers = vit_conv_stem_layers(architecture)
    if architecture not in VIT81_ARCHITECTURES or stem_layers is None:
        raise ValueError(f"需要 81×81 ViT 布局：{architecture}")
    factor = vit_unshuffle_factor(architecture)
    sides = [vit_image_size(architecture) // factor]
    for stem_layer in stem_layers:
        sides.append(
            (sides[-1] + 2 * stem_layer.padding - stem_layer.kernel_size) // stem_layer.stride + 1
        )
    # 结构图的一格只放得下三段左右，舍去输入边长，保留逐级下采样后的特征图边长。
    grid = " → ".join(str(side) for side in sides[1:])
    if vit_uses_kaiming_stem(architecture):
        suffix = "\nKaiming init"
    else:
        suffix = ""
    if factor > 1:
        summary = f"{factor}×{factor} unshuffle\n+{len(stem_layers)} conv layers\n{grid}{suffix}"
    else:
        strides = ", ".join(str(stem_layer.stride) for stem_layer in stem_layers)
        summary = f"{len(stem_layers)} conv layers\nStrides {strides}\n{grid}{suffix}"
    return summary


def vit_layout(architecture: str) -> tuple[int, int, int]:
    """提供模型与结构图共用的层数、第二层卷积步长和 token 网格边长。

    Args:
        architecture (str): 本实验的 ViT 布局名。

    Returns:
        tuple[int, int, int]: 编码器层数、第二层卷积步长、图像 token 网格边长。
        线性图块入口只使用层数和网格边长。

    Raises:
        ValueError: 布局名不属于本实验的 ViT。
    """
    if architecture not in VIT_ARCHITECTURES:
        raise ValueError(f"未知的 ViT 架构：{architecture}")
    num_layers = NUM_LAYERS
    second_conv_stride = 2
    if architecture == CONV_MEAN_POOL_DEPTH6_ARCHITECTURE:
        num_layers = 6
    if architecture == CONV_MEAN_POOL_GRID14_ARCHITECTURE:
        second_conv_stride = 1
    patches_per_side = PATCHES_PER_SIDE
    stem_layers = vit_conv_stem_layers(architecture)
    if architecture in VIT81_ARCHITECTURES:
        patches_per_side = vit_image_size(architecture) // vit_unshuffle_factor(architecture)
        for stem_layer in stem_layers:
            patches_per_side = (
                patches_per_side + 2 * stem_layer.padding - stem_layer.kernel_size
            ) // stem_layer.stride + 1
    elif architecture in CONV_STEM_ARCHITECTURES:
        # 两层卷积均使用 3×3 核和 padding=1，28 可被两层步长的乘积整除。
        total_stride = CONV_STEM_FIRST_STRIDE * second_conv_stride
        patches_per_side = IMAGE_SIZE // total_stride
    return num_layers, second_conv_stride, patches_per_side


class VisionTransformerBackbone(nn.Module):
    """将字符图像编码为 128 维特征，供任务 4 的分类头使用。"""

    def __init__(self, architecture: str = TRANSFORMER_ARCHITECTURE) -> None:
        """建立图像入口、位置嵌入、指定深度的编码器和对应的读出。

        Args:
            architecture (str): 编码器布局名，决定入口网格、编码深度和读出。

        Raises:
            ValueError: 架构名不属于本实验的 ViT 布局。
        """
        super().__init__()
        num_layers, second_conv_stride, patches_per_side = vit_layout(architecture)
        num_patches = patches_per_side * patches_per_side
        sequence_length = num_patches + 1
        self.architecture = architecture
        self.image_size = vit_image_size(architecture)
        self.unshuffle_factor = vit_unshuffle_factor(architecture)
        recorded_layers = vit_conv_stem_layers(architecture)
        if recorded_layers is not None:
            # 81×81 入口先可选地把像素块重排成通道，再按记录的层规格逐级压缩特征图。
            projections = []
            # 像素重排把每个块展开到通道维，第一层卷积读取 factor² 个通道。
            input_channels = self.unshuffle_factor ** 2
            for recorded in recorded_layers:
                if projections:
                    projections.append(nn.GELU())
                layer = nn.Conv2d(
                    input_channels, recorded.out_channels, recorded.kernel_size,
                    stride=recorded.stride, padding=recorded.padding,
                )
                projections.append(layer)
                input_channels = recorded.out_channels
            self.patch_projection = nn.Sequential(*projections)
        elif architecture in CONV_STEM_ARCHITECTURES:
            # 首层把边长降到 14。第二层步长 2 得到 7×7，步长 1 保留 14×14。
            self.patch_projection = nn.Sequential(
                nn.Conv2d(1, CONV_STEM_CHANNELS, kernel_size=3, stride=CONV_STEM_FIRST_STRIDE, padding=1),
                nn.GELU(),
                nn.Conv2d(CONV_STEM_CHANNELS, FEATURE_DIM, kernel_size=3, stride=second_conv_stride, padding=1),
            )
        else:
            self.patch_projection = nn.Linear(PATCH_PIXELS, FEATURE_DIM)
        self.cls_token = nn.Parameter(torch.empty(1, 1, FEATURE_DIM))
        self.position_embedding = nn.Parameter(torch.empty(1, sequence_length, FEATURE_DIM))
        self.layers = nn.ModuleList()
        self.norm = nn.LayerNorm(FEATURE_DIM)

        # 历史入口保留 xavier 初始化，以便复核旧归档；优化入口改用 Kaiming 初始化，
        # 补偿三层卷积逐层收缩的激活尺度，让内容信号不再弱于位置嵌入。
        kaiming_stem = vit_uses_kaiming_stem(architecture)
        for layer in self.patch_projection.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                if kaiming_stem:
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        # 各层独立初始化。归一化放在注意力和前馈子层之前，编码器末尾再做一次归一化。
        for _ in range(num_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=FEATURE_DIM,
                nhead=NUM_HEADS,
                dim_feedforward=vit_feedforward_dim(architecture),
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            nn.init.zeros_(layer.self_attn.in_proj_bias)
            for projection in (layer.self_attn.out_proj, layer.linear1, layer.linear2):
                nn.init.xavier_uniform_(projection.weight)
                nn.init.zeros_(projection.bias)
            self.layers.append(layer)

        if architecture == CONV_SEQ_POOL_ARCHITECTURE:
            # 每个图块用同一组线性权重打分。零初始化使各位置初始等权，并保留共同层的种子初始化。
            # Softmax 对所有位置共享的偏置不敏感，因此只学习打分权重。
            self.pool_score_weight = nn.Parameter(torch.zeros(1, FEATURE_DIM))

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """生成布局对应的图像 token，经注意力编码后读出整张图的特征。

        Args:
            images (torch.Tensor): 形状为 (B, 1, H, H) 的灰度字符批次，H 由架构决定。

        Returns:
            torch.Tensor: 形状为 (B, 128) 的图像特征。

        Raises:
            ValueError: 输入通道数或图像尺寸与骨干设置不一致。
        """
        size = self.image_size
        if images.ndim != 4 or images.shape[1:] != (1, size, size):
            raise ValueError(f"Transformer 编码器需要形状为 (B, 1, {size}, {size}) 的灰度图像")
        batch_size = images.shape[0]

        if self.architecture in CONV_STEM_ARCHITECTURES:
            # 像素重排把相邻的 3×3 块放入通道维，不丢弃任何输入像素。
            if self.unshuffle_factor > 1:
                images = F.pixel_unshuffle(images, self.unshuffle_factor)
            # 逐行展开 7×7 或 11×11 特征图，第二维对应图像 token 的位置。
            feature_map = self.patch_projection(images)
            patch_tokens = feature_map.flatten(2).transpose(1, 2)
        else:
            # 先分开图块行列与块内行列，再将每个 4×4 图块展平成 16 个像素。
            patches = images.reshape(batch_size, PATCHES_PER_SIDE, PATCH_SIZE, PATCHES_PER_SIDE, PATCH_SIZE)
            patches = patches.permute(0, 1, 3, 2, 4)
            patches = patches.reshape(batch_size, NUM_PATCHES, PATCH_PIXELS)
            patch_tokens = self.patch_projection(patches)

        # 类别 token 排在图像 token 之前，位置嵌入覆盖整个输入序列。
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls_tokens, patch_tokens), dim=1)
        tokens = tokens + self.position_embedding
        for layer in self.layers:
            tokens = layer(tokens)
        # 三种读出共用同一注意力输入。汇总图块时排除第 0 个位置的 CLS。
        if self.architecture in MEAN_POOL_ARCHITECTURES:
            image_features = tokens[:, 1:, :].mean(dim=1)
        elif self.architecture == CONV_SEQ_POOL_ARCHITECTURE:
            image_tokens = tokens[:, 1:, :]
            scores = F.linear(image_tokens, self.pool_score_weight)
            # 在图块位置上归一化打分，再对图像编码做加权求和。
            weights = torch.softmax(scores, dim=1)
            weighted_tokens = image_tokens * weights
            image_features = weighted_tokens.sum(dim=1)
        else:
            image_features = tokens[:, 0, :]
        features = self.norm(image_features)
        return features
