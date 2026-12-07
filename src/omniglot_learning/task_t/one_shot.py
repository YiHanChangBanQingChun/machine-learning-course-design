"""任务 4 方式 1：把 Transformer 分类器迁移到新字符最近邻评测。"""

from pathlib import Path

from ..common.runtime import write_json
from ..task4.figures import render_figures as render_classifier_figures
from .config import OneShotTransformerConfig
from .experiment import BackboneComparisonExperiment
from .figures import plot_architecture


class OneShotTransformerExperiment(BackboneComparisonExperiment):
    """在 one-shot 划分上训练 ViT 分类器，并复用任务 4 的选模与测试流程。

    训练仍用交叉熵和训练字符标签，验证与测试改为分类头之前的特征最近邻，
    因此除模型与训练增强外，评测口径与任务 4 方式 1 的 CNN 基线一致。
    """

    config: OneShotTransformerConfig

    def _build_model(self, num_classes: int):
        """构造 ViT 分类器，并把特征读出方式传给最近邻编码。

        Args:
            num_classes (int): 训练字符类别数。

        Returns:
            OmniglotClassifier: 已设置 encode_activation 的分类器。
        """
        model = super()._build_model(num_classes)
        model.encode_activation = self.config.feature_activation == "relu"
        return model

    def evaluate(self) -> dict:
        """在测试汇总中记录最近邻使用的特征读出方式。

        Returns:
            dict: 任务 4 方式 1 的测试指标，包含 feature_activation。
        """
        metrics = super().evaluate()
        metrics["feature_activation"] = self.config.feature_activation
        write_json(self.config.run_dir / "metrics.json", metrics)
        return metrics


def render_figures(run_dir: Path, data_dir: Path) -> None:
    """绘制 ViT 结构图、训练损失和新字符验证曲线。

    方式 1 没有闭集逐图预测，因此不生成混淆图；其余曲线与任务 4 共用。

    Args:
        run_dir (Path): 含 config.json、history.csv 和 validation.json 的运行目录。
        data_dir (Path): Omniglot 数据根目录，供共用绘图函数读取配置。
    """
    render_classifier_figures(run_dir, data_dir, architecture_plotter=plot_architecture)
