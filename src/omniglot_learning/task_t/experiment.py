"""复用任务 4 的闭集训练循环，并接入 ViT 骨干和训练对照。"""

import json
from pathlib import Path

from collections.abc import Iterable

import torch

from ..common.runtime import make_loader, write_json
from ..task4.data import ClassificationDataset
from ..task4.experiment import ClassificationExperiment
from ..task4.model import OmniglotClassifier
from .config import BackboneComparisonConfig
from .model import VIT81_ARCHITECTURES, VIT_ARCHITECTURES, VisionTransformerBackbone, vit_feedforward_dim, vit_layout
from .training import AffineTrainingLoader, TranslatedTrainingDataset, adamw_learning_rate


class BackboneComparisonExperiment(ClassificationExperiment):
    """在固定闭集协议下构造模型、调度优化器和加载训练样本。"""

    config: BackboneComparisonConfig

    def _build_model(self, num_classes: int) -> OmniglotClassifier:
        """两种编码器共用 ReLU 特征和 1,623 类线性头。

        Args:
            num_classes (int): 训练字符类别数，决定线性分类头的输出宽度。

        Returns:
            OmniglotClassifier: 使用所选骨干且尚未加载训练权重的闭集分类器。
        """
        config = self.config
        if config.architecture in VIT_ARCHITECTURES:
            backbone = VisionTransformerBackbone(config.architecture)
            model = OmniglotClassifier(num_classes, config.embedding_dim, backbone=backbone)
        else:
            model = super()._build_model(num_classes)
        return model

    def _build_optimizer(self, model: OmniglotClassifier) -> torch.optim.Optimizer:
        """按配置构造原 SGD 或使用解耦权重衰减的 AdamW。
        Args:
            model (OmniglotClassifier): 提供待更新参数的分类器。
        Returns:
            torch.optim.Optimizer: 已绑定模型参数的优化器。
        """
        settings = self.config.optimizer
        if settings is None:
            optimizer = super()._build_optimizer(model)
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=settings.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=settings.weight_decay,
            )
        return optimizer

    def _set_schedule(self, optimizer: torch.optim.Optimizer, epoch: int) -> tuple[float, float | None]:
        """仅对 AdamW 应用预热和余弦衰减，SGD 调度沿用原实现。
        
        Args:
            optimizer (torch.optim.Optimizer): 训练优化器。
            epoch (int): 当前训练轮次。
        Returns:
            tuple[float, float | None]: 当前轮次的学习率和动量，SGD 返回动量，AdamW 返回 None。
        
        """
        settings = self.config.optimizer
        if settings is None:
            learning_rate, momentum = super()._set_schedule(optimizer, epoch)
        else:
            max_epochs = self.config.training.max_epochs
            learning_rate = adamw_learning_rate(settings, epoch, max_epochs)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            # AdamW 记录自己的训练配置，SGD 的 momentum 日志列留空。
            momentum = None
        return learning_rate, momentum

    def _make_training_loader(
        self, dataset: ClassificationDataset, epoch: int,
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        """仅包装训练集，验证和测试仍读取原图。

        Args:
            dataset (ClassificationDataset): 训练集。
            epoch (int): 当前训练轮次。

        Returns:
            Iterable[tuple[torch.Tensor, torch.Tensor]]: 返回已变形的图像批次和类别标签。

        Raises:
            ValueError: 仿射参数越界。
        """
        config = self.config
        affine = config.affine
        translation = config.augmentation
        if affine is None and translation is None:
            loader = super()._make_training_loader(dataset, epoch)
            return loader
        # 变换参数与批次顺序使用独立种子，换用不同的训练增强不改变每轮的图像顺序。
        augmentation_seed = config.seed + 2000 + epoch
        shuffle_seed = config.seed + 1000 + epoch
        if affine is not None:
            if translation is None:
                translation_pixels = 0
            else:
                translation_pixels = translation.max_translation_pixels
            loader = AffineTrainingLoader(
                dataset, self.device, config.training, augmentation_seed, affine, translation_pixels,
                shuffle_seed=shuffle_seed,
            )
        else:
            translated = TranslatedTrainingDataset(dataset, translation.max_translation_pixels, augmentation_seed)
            loader = make_loader(translated, config.training, shuffle_seed, shuffle=True)
        return loader

    def _checkpoint_signature(self, description: dict, class_names: tuple[str, ...]) -> dict:
        """额外校验启用的训练方案，无附加方案时兼容已有检查点。
        
        Args:
            description (dict): 数据集描述。
            class_names (tuple[str, ...]): 类别名称元组。
        Returns:
            dict: 检查点签名。
        """
        signature = super()._checkpoint_signature(description, class_names)
        signature.update(self.config.recipe_settings())
        return signature

    def extend_training(self, source_run: Path) -> None:
        """从已跑满原轮次预算的 SGD 权重，在新目录继续训练。

        Args:
            source_run (Path): 保存原轮次检查点及运行环境的归档目录。

        Raises:
            ValueError: 源运行尚未达到轮次上限，或两次训练的设置除轮次上限外还有差异。
            FileExistsError: 目标目录已经有检查点，可在该目录使用常规续训。
        """
        if self.config.optimizer is not None:
            raise ValueError("延长轮次使用 SGD 调度，AdamW 的余弦调度会随总轮次改变")
        if self.checkpoint_path.exists():
            raise FileExistsError("目标目录已有检查点，请使用 train --resume")
        source_checkpoint = source_run / "checkpoint.pt"
        state = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        source_signature = state["signature"]
        source_max_epochs = source_signature["training"]["max_epochs"]
        completed_epochs = len(state["history"])
        if state["stop_reason"] != "max_epochs" or completed_epochs != source_max_epochs:
            raise ValueError("源训练需要已达到原轮次上限")
        max_epochs = self.config.training.max_epochs
        if max_epochs <= source_max_epochs:
            raise ValueError("新配置的 max_epochs 需要大于源运行的上限")

        # 对签名只替换轮次上限；随后的常规续训会再次校验当前数据指纹和类别顺序。
        description = {"sha256": source_signature["data_sha256"]}
        class_names = source_signature["class_names"]
        target_signature = self._checkpoint_signature(description, class_names)
        source_signature["training"]["max_epochs"] = max_epochs
        if source_signature != target_signature:
            raise ValueError("延长训练时只有 training.max_epochs 可以改变")

        environment_path = source_run / "environment.json"
        source_environment = json.loads(environment_path.read_text(encoding="utf-8"))
        continuation = {
            "source_run": str(source_run),
            "source_max_epochs": source_max_epochs,
            "source_completed_epochs": completed_epochs,
            "target_max_epochs": max_epochs,
            "source_environment": source_environment,
        }
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.config.run_dir / "continuation.json", continuation)
        # 保留最后一轮权重、优化器、历次验证结果和最佳记录，只清除原轮次上限的结束标志。
        state["stop_reason"] = None
        temporary_path = self.checkpoint_path.with_suffix(".pt.tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(self.checkpoint_path)
        print(f"extend_from={source_run} completed_epochs={completed_epochs}", flush=True)
        self.train(resume=True)

    def inspect(self) -> dict:
        """回显实际启用的 ViT 布局和训练方案，供开跑前核对。
        
        Returns:
            dict: 实际启用的配置信息。
        """
        summary = super().inspect()
        if self.config.architecture in VIT_ARCHITECTURES:
            num_layers, _, patches_per_side = vit_layout(self.config.architecture)
            summary["encoder_layers"] = num_layers
            summary["token_grid"] = [patches_per_side, patches_per_side]
            summary["image_token_count"] = patches_per_side * patches_per_side
            if self.config.architecture in VIT81_ARCHITECTURES:
                summary["feedforward_dim"] = vit_feedforward_dim(self.config.architecture)
                model = self._build_model(summary["num_classes"])
                summary["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        summary.update(self.config.recipe_settings())
        return summary
