"""核对任务 4 扩展的单项结构改动和独立归档设置。"""

from pathlib import Path
import unittest

import torch
from torch import nn

from omniglot_learning.task_t.config import load_backbone_comparison_config
from omniglot_learning.task_t.model import (
    CONV_MEAN_POOL_81_ARCHITECTURE,
    CONV_MEAN_POOL_81_MLP768_ARCHITECTURE,
    CONV_MEAN_POOL_ARCHITECTURE,
    CONV_MEAN_POOL_DEPTH6_ARCHITECTURE,
    CONV_MEAN_POOL_GRID14_ARCHITECTURE,
    CONV_SEQ_POOL_ARCHITECTURE,
    CONV_STEM_ARCHITECTURE,
    VisionTransformerBackbone,
)
from omniglot_learning.task4.model import OmniglotClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class VisionTransformerVariantTests(unittest.TestCase):
    def test_81px_stem_and_feedforward_width(self) -> None:
        """两组将原生输入映射到同样的 49 个 token，容量组仅加宽各块的前馈层。"""
        images = torch.randn(1, 1, 81, 81)
        counts = []
        layouts = (
            (CONV_MEAN_POOL_81_ARCHITECTURE, 512),
            (CONV_MEAN_POOL_81_MLP768_ARCHITECTURE, 768),
        )
        for architecture, width in layouts:
            with self.subTest(architecture=architecture):
                backbone = VisionTransformerBackbone(architecture)
                model = OmniglotClassifier(num_classes=1623, backbone=backbone).eval()
                self.assertEqual(len(backbone.layers), 4)
                self.assertEqual(backbone.layers[0].linear1.out_features, width)
                self.assertEqual(backbone.position_embedding.shape, (1, 50, 128))
                with torch.no_grad():
                    self.assertEqual(backbone.patch_projection(images).shape, (1, 128, 7, 7))
                    self.assertEqual(model(images).shape, (1, 1623))
                with self.assertRaises(ValueError):
                    model(torch.randn(1, 1, 28, 28))
                counts.append(sum(parameter.numel() for parameter in model.parameters()))
        self.assertEqual(counts, [1051287, 1314455])

    def test_mean_readout_excludes_cls_and_preserves_input_sequence(self) -> None:
        """两组共用相同参数，直接核对读出前的 50 个 token 和实际归一化结果。"""
        baseline = VisionTransformerBackbone().eval()
        candidate = VisionTransformerBackbone("vit28_mean_pool").eval()
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        images = torch.randn(2, 1, 28, 28)
        outputs = []

        def record_tokens(layer: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            """记录最后一个编码块的输出，供独立计算 CLS 与图块均值。"""
            outputs.append(output)

        with torch.no_grad():
            for model in (baseline, candidate):
                with model.layers[-1].register_forward_hook(record_tokens):
                    features = model.forward_features(images)
                if model is baseline:
                    expected = outputs[-1][:, 0, :]
                else:
                    expected = outputs[-1][:, 1:, :].mean(dim=1)
                torch.testing.assert_close(features, model.norm(expected))
        self.assertEqual(outputs[0].shape, (2, 50, 128))
        torch.testing.assert_close(outputs[0], outputs[1])

    def test_conv_stem_preserves_grid_and_receives_gradients(self) -> None:
        """两次下采样仍产生 49 个位置，分类特征的梯度能回到第一层卷积。"""
        model = VisionTransformerBackbone("vit28_conv_stem")
        images = torch.randn(2, 1, 28, 28)
        feature_map = model.patch_projection(images)
        self.assertEqual(feature_map.shape, (2, 128, 7, 7))
        features = model.forward_features(images)
        self.assertEqual(features.shape, (2, 128))
        features[:, 0].sum().backward()
        gradient = model.patch_projection[0].weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_conv_readout_variants_share_initial_weights(self) -> None:
        """卷积入口三组初始化同样的编码器与分类头，加权组从等权开始。"""
        models = []
        architectures = (CONV_STEM_ARCHITECTURE, CONV_MEAN_POOL_ARCHITECTURE, CONV_SEQ_POOL_ARCHITECTURE)
        for architecture in architectures:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                backbone = VisionTransformerBackbone(architecture)
                model = OmniglotClassifier(num_classes=3, backbone=backbone)
                models.append(model.eval())
        cls_model, mean_model, seq_model = models
        initial_state = cls_model.state_dict()
        for model in (mean_model, seq_model):
            state = model.state_dict()
            for name, parameter in initial_state.items():
                torch.testing.assert_close(state[name], parameter, rtol=0, atol=0)

        images = torch.ones(2, 1, 28, 28)
        with torch.no_grad():
            mean_features = mean_model.backbone.forward_features(images)
            seq_features = seq_model.backbone.forward_features(images)
        torch.testing.assert_close(seq_features, mean_features)

    def test_sequence_pooling_uses_patch_weights_and_learns(self) -> None:
        """核对 softmax 跨图块归一化且排除 CLS，打分权重能够接收梯度。"""
        model = VisionTransformerBackbone(CONV_SEQ_POOL_ARCHITECTURE).eval()
        images = torch.ones(2, 1, 28, 28)
        outputs = []

        def record_tokens(layer: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            """记录注意力输出，供独立计算加权读出。"""
            outputs.append(output.detach())

        with torch.no_grad():
            model.pool_score_weight[0, 0] = 0.5
        with model.layers[-1].register_forward_hook(record_tokens):
            features = model.forward_features(images)
        patch_features = outputs[0][:, 1:, :]
        scores = 0.5 * patch_features[:, :, 0]
        weights = scores.softmax(dim=1)
        expected = torch.einsum("bn,bnd->bd", weights, patch_features)
        torch.testing.assert_close(features, model.norm(expected))

        features[:, 0].sum().backward()
        gradient = model.pool_score_weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_presets_only_change_architecture_and_output_root(self) -> None:
        """核对两个 TOML 均沿用相同训练条件，并按各自的架构名分别归档。"""
        directory = PROJECT_ROOT / "configs/task-t"
        original = load_backbone_comparison_config(directory / "transformer.toml", PROJECT_ROOT)
        for variant in ("conv_stem", "mean_pool"):
            with self.subTest(variant=variant):
                path = directory / f"transformer_{variant}.toml"
                config = load_backbone_comparison_config(path, PROJECT_ROOT)
                expected = original.snapshot()
                expected["architecture"] = f"vit28_{variant}"
                expected["run_dir"] = str(original.run_dir.parent / f"transformer_{variant}")
                self.assertEqual(config.snapshot(), expected)

    def test_scaling_variants_keep_the_closed_set_readout(self) -> None:
        """核对层数、网格、位置嵌入及参数量，并验证两组均排除 CLS。

        图像仍使用 28×28，分类头仍接收归一化后的 128 维图块均值。
        """
        cases = (
            (CONV_MEAN_POOL_DEPTH6_ARCHITECTURE, 6, 7, 2, 1424503),
            (CONV_MEAN_POOL_GRID14_ARCHITECTURE, 4, 14, 1, 1046775),
        )
        images = torch.randn(1, 1, 28, 28)
        for architecture, depth, grid_side, second_stride, expected_params in cases:
            with self.subTest(architecture=architecture):
                backbone = VisionTransformerBackbone(architecture)
                model = OmniglotClassifier(num_classes=1623, backbone=backbone).eval()
                self.assertEqual(len(backbone.layers), depth)
                self.assertEqual(backbone.patch_projection[2].stride, (second_stride, second_stride))
                sequence_length = grid_side * grid_side + 1
                self.assertEqual(backbone.position_embedding.shape, (1, sequence_length, 128))
                parameter_count = sum(parameter.numel() for parameter in model.parameters())
                self.assertEqual(parameter_count, expected_params)

                outputs = []

                def record_tokens(layer: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
                    """记录最后一层注意力输出，供分类头读出核对。"""
                    outputs.append(output)

                with torch.no_grad():
                    feature_map = backbone.patch_projection(images)
                    self.assertEqual(feature_map.shape, (1, 128, grid_side, grid_side))
                    with backbone.layers[-1].register_forward_hook(record_tokens):
                        logits = model(images)
                    self.assertEqual(outputs[0].shape, (1, sequence_length, 128))
                    pooled = outputs[0][:, 1:, :].mean(dim=1)
                    features = backbone.norm(pooled)
                    expected_logits = model.classifier(torch.relu(features))
                    self.assertEqual(logits.shape, (1, 1623))
                    torch.testing.assert_close(logits, expected_logits)
