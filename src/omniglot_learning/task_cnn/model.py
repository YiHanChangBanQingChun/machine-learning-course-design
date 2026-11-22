"""用于课程版灰度字符的轻量 Vision Transformer 编码器。"""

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
VIT_ARCHITECTURES = (
    TRANSFORMER_ARCHITECTURE,
    CONV_STEM_ARCHITECTURE,
    MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
)
CONV_STEM_ARCHITECTURES = (
    CONV_STEM_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
)
MEAN_POOL_ARCHITECTURES = (
    MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
)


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
    if architecture in CONV_STEM_ARCHITECTURES:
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
        if architecture in CONV_STEM_ARCHITECTURES:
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

        for layer in self.patch_projection.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        # 各层独立初始化。归一化放在注意力和前馈子层之前，编码器末尾再做一次归一化。
        for _ in range(num_layers):
            layer = nn.TransformerEncoderLayer(
                d_model=FEATURE_DIM,
                nhead=NUM_HEADS,
                dim_feedforward=FEEDFORWARD_DIM,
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
            images (torch.Tensor): 形状为 (B, 1, 28, 28) 的灰度字符批次。

        Returns:
            torch.Tensor: 形状为 (B, 128) 的图像特征。

        Raises:
            ValueError: 输入通道数或图像尺寸与课程版设置不一致。
        """
        if images.ndim != 4 or images.shape[1:] != (1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Transformer 编码器需要形状为 (B, 1, 28, 28) 的灰度图像")
        batch_size = images.shape[0]

        if self.architecture in CONV_STEM_ARCHITECTURES:
            # 逐行展开 7×7 或 14×14 特征图，第二维对应图像 token 的位置。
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
