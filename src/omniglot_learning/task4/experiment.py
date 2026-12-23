"""训练常规分类器，并按所选数据划分执行验证和测试。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ..common.data import Corpus, Split, build_episodes
from ..common.nearest_neighbor import evaluate_nearest_neighbors
from ..common.runtime import (
    describe_data,
    make_cuda_grad_scaler,
    make_loader,
    select_device,
    set_schedule,
    write_history,
    write_json,
)
from .config import ClassificationConfig
from .data import BatchedClassificationImages, ClassificationDataset, build_class_names, load_classification_data
from .model import OmniglotClassifier

DISTANCE_METRIC = "euclidean"


def train_epoch(
    model: OmniglotClassifier,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> tuple[float, float]:
    """用单张字符图像及其类别训练一轮，返回平均交叉熵和训练准确率。

    Args:
        model (OmniglotClassifier): 接收灰度图像批次并输出类别 logits 的分类器。
        loader (Iterable): 返回图像及训练类别编号的批次。
        optimizer (torch.optim.Optimizer): 更新编码器和分类头权重的优化器。
        device (torch.device): 模型和批次所在设备。
        scaler (torch.amp.GradScaler | None): CUDA 混合精度缩放器。FP32 训练时为 None。

    Returns:
        tuple[float, float]: 整轮按图像数加权的平均交叉熵和训练集 top-1 准确率。
    """
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.int64, device=device)
    image_count = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            logits = model(images)
        # 以 FP32 计算交叉熵，分类头直接返回 logits。
        logits = logits.float()
        loss = F.cross_entropy(logits, targets)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        batch_size = targets.size(0)
        predictions = logits.detach().argmax(dim=1)
        loss_sum += loss.detach() * batch_size
        correct_count += (predictions == targets).sum()
        image_count += batch_size
    average_loss = loss_sum.item() / image_count
    accuracy = correct_count.item() / image_count
    return average_loss, accuracy


@torch.inference_mode()
def evaluate_classification(
    model: OmniglotClassifier,
    dataset: ClassificationDataset,
    loader: DataLoader,
    class_names: tuple[str, ...],
    device: torch.device,
    keep_trials: bool = False,
) -> tuple[dict, list[dict]]:
    """通过分类头预测类别，按确定的图像顺序记录测试结果。

    loader 须按 dataset 的索引顺序返回批次。真实类别和预测类别均使用
    训练时建立的类别 ID，对应名称为「字母表/字符目录」。

    Args:
        model (OmniglotClassifier): 已切换到评估模式的闭集分类器。
        dataset (ClassificationDataset): 提供分类图像索引及原始图像路径的数据集。
        loader (DataLoader): 按数据集原顺序遍历且未洗牌的 DataLoader。
        class_names (tuple[str, ...]): 按训练类别编号排列的字母表／字符目录名称。
        device (torch.device): 执行图像分类的设备。
        keep_trials (bool): 为 True 时保存逐图预测和真实标签。

    Returns:
        tuple[dict, list[dict]]: 准确率、正确数和平均交叉熵的汇总，以及按图像顺序保存的预测列表。
    """
    loss_sum = torch.zeros((), device=device)
    correct_count = torch.zeros((), dtype=torch.int64, device=device)
    image_count = 0
    trials = []
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, targets, reduction="sum")
        predictions = logits.argmax(dim=1)
        correct_count += (predictions == targets).sum()
        if keep_trials:
            target_ids = targets.tolist()
            prediction_ids = predictions.tolist()
            # 累计图像数是当前批次在顺序加载器中的起点，用于回查原始图像路径。
            for row, (target, prediction) in enumerate(zip(target_ids, prediction_ids, strict=True)):
                image_index = dataset.image_indices[image_count + row]
                trials.append({
                    "image_index": image_index,
                    "image_path": dataset.corpus.relative_paths[image_index],
                    "target": target,
                    "target_class": class_names[target],
                    "prediction": prediction,
                    "predicted_class": class_names[prediction],
                    "correct": prediction == target,
                })
        image_count += targets.size(0)
    correct = correct_count.item()
    accuracy = correct / image_count
    metrics = {
        "accuracy": accuracy,
        "classification_accuracy": accuracy,
        "correct": correct,
        "trial_count": image_count,
        "cross_entropy": loss_sum.item() / image_count,
    }
    return metrics, trials


def checkpoint_signature(config: ClassificationConfig, description: dict, class_names: tuple[str, ...]) -> dict:
    """记录影响网络、数据划分和训练结果的条件，包含分类头类别顺序。

    Args:
        config (ClassificationConfig): 当前分类器、划分及优化预算的设置。
        description (dict): 包含图像预处理和划分指纹的摘要。
        class_names (tuple[str, ...]): 分类头输出位置对应的训练类别顺序。

    Returns:
        dict: 用于检验归档与当前实验兼容性的签名。
    """
    signature = {
        "task": "classification",
        "protocol_version": 1,
        "protocol": config.protocol,
        "data_sha256": description["sha256"],
        "seed": config.seed,
        "architecture": config.architecture,
        "embedding_dim": config.embedding_dim,
        "class_names": class_names,
        "amp": config.amp,
        "training": asdict(config.training),
    }
    if config.uses_batched_images:
        signature["training_image_batching"] = "batched_affine_v1"
    if config.affine_copies:
        signature["affine_copies"] = config.affine_copies
        signature["affine_geometry"] = "native_105_translation"
    return signature


class ClassificationExperiment:
    """训练一个独立的分类器，保存验证最优权重和逐样本测试结果。"""

    def __init__(self, config: ClassificationConfig) -> None:
        """绑定配置、设备和运行目录中的检查点。

        Args:
            config (ClassificationConfig): 指定模型、划分、设备和输出目录的分类设置。

        Raises:
            RuntimeError: 明确配置的加速设备不可用。
        """
        self.config = config
        torch.set_num_threads(config.threads)
        self.device = select_device(config.device)
        self.checkpoint_path = config.run_dir / "checkpoint.pt"

    def _build_model(self, num_classes: int) -> OmniglotClassifier:
        """构造当前实验的模型，训练和测试共用此入口。

        Args:
            num_classes (int): 训练类别表中的字符数，也是分类头输出宽度。

        Returns:
            OmniglotClassifier: 按当前设置构造、尚未加载权重的分类网络。
        """
        config = self.config
        model = OmniglotClassifier(num_classes, config.embedding_dim, architecture=config.architecture)
        return model

    def _build_optimizer(self, model: OmniglotClassifier) -> torch.optim.Optimizer:
        """根据原任务 4 的 SGD 设置构造优化器。
        Args:
            model (OmniglotClassifier): 提供待更新参数的分类器。
        Returns:
            torch.optim.Optimizer: 绑定模型参数的 SGD 优化器。
        """
        settings = self.config.training
        optimizer = torch.optim.SGD(
            model.parameters(), lr=settings.learning_rate,
            momentum=settings.initial_momentum, weight_decay=settings.weight_decay,
        )
        return optimizer

    def _set_schedule(self, optimizer: torch.optim.Optimizer, epoch: int) -> tuple[float, float | None]:
        """设置本轮学习率和动量，供训练与日志共用。
        Args:
            optimizer (torch.optim.Optimizer): 本轮使用的优化器。
            epoch (int): 从 1 开始的训练轮次。
        Returns:
            tuple[float, float | None]: 本轮学习率与动量，AdamW 下动量为 None。
        """
        learning_rate, momentum = set_schedule(optimizer, self.config.training, epoch)
        return learning_rate, momentum

    def _make_training_loader(self, dataset: ClassificationDataset, epoch: int) -> DataLoader:
        """为当前轮创建训练加载器，每轮完整遍历训练样本。
        Args:
            dataset (ClassificationDataset): 训练集图像与类别编号。
            epoch (int): 从 1 开始的训练轮次。
        Returns:
            DataLoader: 按本轮种子打乱后的训练加载器。
        """
        seed = self.config.seed + 1000 + epoch
        loader = make_loader(dataset, self.config.training, seed, shuffle=True)
        return loader

    def _checkpoint_signature(self, description: dict, class_names: tuple[str, ...]) -> dict:
        """生成训练、续训和测试共同校验的检查点签名。
        Args:
            description (dict): 数据划分指纹与类别数量描述。
            class_names (tuple[str, ...]): 分类头对应的类别名称。
        Returns:
            dict: 用于核对检查点兼容性的签名。
        """
        signature = checkpoint_signature(self.config, description, class_names)
        return signature

    def inspect(self) -> dict:
        """检查图像划分、分类头类别数和实际用于评估的样本数量。

        Returns:
            dict: 数据与模型摘要，以及所选划分实际使用的验证和测试样本数。
        """
        config = self.config
        corpus, train, validation, test = load_classification_data(config.data_dir, config.image_size, config.protocol)
        summary = describe_data(corpus, (train, validation, test))
        class_names = build_class_names(train)
        summary["protocol"] = config.protocol
        summary["architecture"] = config.architecture
        summary["embedding_dim"] = config.embedding_dim
        summary["num_classes"] = len(class_names)
        summary["amp"] = config.amp
        summary["run_dir"] = str(config.run_dir)
        if config.uses_batched_images:
            training_image_count = summary["splits"]["train"]["image_count"]
            summary["affine_copies"] = config.affine_copies
            summary["effective_train_images"] = training_image_count * (1 + config.affine_copies)
        if config.protocol == "one-shot":
            validation_episodes = build_episodes(validation, 16, config.seed + 2)
            test_episodes = build_episodes(test, 20, config.seed)
            summary["validation_trials"] = sum(len(episode.query_indices) for episode in validation_episodes)
            summary["test_trials"] = sum(len(episode.query_indices) for episode in test_episodes)
            summary["distance_metric"] = DISTANCE_METRIC
        else:
            summary["validation_trials"] = summary["splits"]["validation"]["image_count"]
            summary["test_trials"] = summary["splits"]["test"]["image_count"]
        return summary

    def _read_checkpoint(self, signature: dict) -> dict:
        """验证检查点与当前划分、模型及类别表一致，再返回其完整状态。

        Args:
            signature (dict): 当前数据、优化设置及分类头顺序生成的签名。

        Returns:
            dict: 含最近轮次状态与验证最优权重的检查点。

        Raises:
            FileNotFoundError: 运行目录缺少检查点。
            ValueError: 数据或训练设置与归档签名不符。
        """
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到任务 4 检查点，请先训练：{self.checkpoint_path}")
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("任务 4 配置或数据与检查点不一致，请核对划分方式、尺寸和训练配置")
        return state

    def _evaluate_split(
        self,
        model: OmniglotClassifier,
        corpus: Corpus,
        split: Split,
        class_names: tuple[str, ...],
        keep_trials: bool = False,
    ) -> tuple[dict, list[dict]]:
        """同一划分的验证与测试使用一致的预测规则。

        Args:
            model (OmniglotClassifier): 待评估的分类模型。
            corpus (Corpus): 与划分索引共用的预处理图像库。
            split (Split): 当前验证或测试划分。
            class_names (tuple[str, ...]): 分类头的类别名称表。
            keep_trials (bool): 为 True 时保留逐查询或逐图像的判定。

        Returns:
            tuple[dict, list[dict]]: 当前协议的准确率摘要和逐项预测记录。
        """
        config = self.config
        model.eval()
        if config.protocol == "one-shot":
            # 验证和测试字符类别与训练集互斥，编码后在每组候选中匹配。
            rounds = 16
            seed = config.seed + 2
            if split.name == "test":
                rounds = 20
                seed = config.seed
            episodes = build_episodes(split, rounds, seed)
            summaries, predictions = evaluate_nearest_neighbors(
                model.encode, corpus, episodes, self.device, (DISTANCE_METRIC,), keep_trials=keep_trials,
            )
            metrics = summaries[DISTANCE_METRIC]
            metrics["accuracy"] = metrics["one_shot_accuracy"]
            metrics["distance_metric"] = DISTANCE_METRIC
            return metrics, predictions[DISTANCE_METRIC]

        dataset = ClassificationDataset(corpus, split, class_names)
        loader = make_loader(dataset, config.training, config.seed, shuffle=False)
        metrics, trials = evaluate_classification(model, dataset, loader, class_names, self.device, keep_trials)
        return metrics, trials

    def train(self, resume: bool = False) -> None:
        """用训练字符标签最小化交叉熵，按当前协议的验证准确率选择最佳轮次。

        Args:
            resume (bool): 是否从已保存且兼容的轮次继续训练。

        Raises:
            RuntimeError: 启用了 CUDA 混合精度，当前设备却无法执行 CUDA 训练。
            FileExistsError: 新训练的运行目录已有检查点。
        """
        config = self.config
        settings = config.training
        scaler = None
        precision = "fp32"
        if config.amp:
            if self.device.type != "cuda":
                raise RuntimeError("AMP 训练需要可用的 CUDA 设备")
            scaler = make_cuda_grad_scaler()
            precision = "cuda_amp_fp16"
        if self.checkpoint_path.exists() and not resume:
            raise FileExistsError(f"检查点已存在，请用 --resume 续训：{self.checkpoint_path}")

        corpus, train, validation, test = load_classification_data(config.data_dir, config.image_size, config.protocol)
        description = describe_data(corpus, (train, validation, test))
        class_names = build_class_names(train)
        signature = self._checkpoint_signature(description, class_names)
        torch.manual_seed(config.seed)
        model = self._build_model(len(class_names))
        model.to(self.device)
        if config.uses_batched_images and self.device.type == "cuda":
            model.to(memory_format=torch.channels_last)
        optimizer = self._build_optimizer(model)
        if resume:
            state = self._read_checkpoint(signature)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scaler is not None:
                scaler.load_state_dict(state["grad_scaler"])
        else:
            state = {"signature": signature, "history": [], "best_validation": None, "stop_reason": None}

        config.run_dir.mkdir(parents=True, exist_ok=True)
        history_path = config.run_dir / "history.csv"
        validation_path = config.run_dir / "validation.json"
        if state["history"]:
            # 检查点先写入，续训时从其状态恢复可能尚未落盘的 CSV 和 JSON。
            write_history(history_path, state["history"])
            write_json(validation_path, state["best_validation"])
        if state["stop_reason"]:
            best_epoch = state["best_validation"]["best_epoch"]
            print(f"训练已结束，最佳轮次 {best_epoch}。", flush=True)
            return

        environment = {
            "device": str(self.device),
            "torch_version": str(torch.__version__),
            "training_precision": precision,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        }
        write_json(config.run_dir / "config.json", config.snapshot())
        write_json(config.run_dir / "environment.json", environment)
        write_json(config.run_dir / "split.json", description)
        write_json(config.run_dir / "labels.json", {"class_names": class_names})

        train_data = ClassificationDataset(corpus, train, class_names)
        effective_train_images = len(train_data) * (1 + config.affine_copies)
        print(
            f"device={self.device} protocol={config.protocol} architecture={config.architecture} "
            f"train_images={effective_train_images} num_classes={len(class_names)} precision={precision}",
            flush=True,
        )
        batched_images = None
        if config.uses_batched_images:
            preparation_start = perf_counter()
            batched_images = BatchedClassificationImages(train_data, self.device, config.seed, config.affine_copies)
            environment["image_batch_preparation_seconds"] = perf_counter() - preparation_start
            write_json(config.run_dir / "environment.json", environment)
        start_epoch = len(state["history"]) + 1
        for epoch in range(start_epoch, settings.max_epochs + 1):
            epoch_start = perf_counter()
            learning_rate, momentum = self._set_schedule(optimizer, epoch)
            train_start = perf_counter()
            # 训练图像每轮均完整遍历，顺序由当前轮次的种子决定。
            if batched_images is None:
                loader = self._make_training_loader(train_data, epoch)
            else:
                loader_seed = config.seed + 1000 + epoch
                loader = batched_images.batches(settings, loader_seed)
            train_loss, train_accuracy = train_epoch(model, loader, optimizer, self.device, scaler)
            train_seconds = perf_counter() - train_start
            current, _ = self._evaluate_split(model, corpus, validation, class_names)
            previous = state["best_validation"]
            # 两种划分都用对应的验证正确数选模。闭集验证交叉熵单独写入日志。
            if previous is None or current["correct"] > previous["correct"]:
                current["best_epoch"] = epoch
                current["protocol"] = config.protocol
                state["best_validation"] = current
                best_model = {}
                for name, tensor in model.state_dict().items():
                    best_model[name] = tensor.detach().cpu().clone()
                state["best_model"] = best_model
            best = state["best_validation"]

            epoch_seconds = perf_counter() - epoch_start
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_accuracy": current["accuracy"],
                "learning_rate": learning_rate,
                "momentum": momentum,
                "seconds": epoch_seconds,
                "train_seconds": train_seconds,
            }
            if config.protocol == "closed-set":
                row["validation_loss"] = current["cross_entropy"]
            state["history"].append(row)
            if epoch - best["best_epoch"] >= settings.patience:
                state["stop_reason"] = "validation_patience"
            elif epoch == settings.max_epochs:
                state["stop_reason"] = "max_epochs"
            self._save_epoch(state, model, optimizer, scaler)
            write_history(history_path, state["history"])
            write_json(validation_path, best)
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_accuracy:.2%} "
                f"val_acc={current['accuracy']:.2%} best={best['accuracy']:.2%} seconds={epoch_seconds:.1f}",
                flush=True,
            )
            if state["stop_reason"]:
                break

    def _save_epoch(
        self, state: dict, model: OmniglotClassifier, optimizer: torch.optim.Optimizer,
        scaler: torch.amp.GradScaler | None,
    ) -> None:
        """在临时文件中保存最近轮训练状态，再原子替换检查点。

        Args:
            state (dict): 含训练历史、最优验证指标和早停状态的运行记录。
            model (OmniglotClassifier): 本轮结束后的当前分类器。
            optimizer (torch.optim.Optimizer): 负责更新模型的优化器。
            scaler (torch.amp.GradScaler | None): CUDA 梯度缩放器。FP32 训练时为 None。
        """
        state["model"] = model.state_dict()
        state["optimizer"] = optimizer.state_dict()
        if scaler is not None:
            state["grad_scaler"] = scaler.state_dict()
        temporary_path = self.checkpoint_path.with_suffix(".pt.tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(self.checkpoint_path)

    def compare_validation_readouts(self) -> dict:
        """固定归档最佳 CNN 权重和验证题，比较 ReLU 前后的归一化特征。

        仅诊断方式 1。每种读出都用欧氏最近邻，不写回原检查点或测试结果。

        Returns:
            dict: 两种读出在验证题上的答对数与逐题变化。
        """

        config = self.config
        if config.protocol != "one-shot":
            raise ValueError("最近邻读出对照只适用于任务 4 方式 1")
        corpus, train, validation, test = load_classification_data(
            config.data_dir, config.image_size, config.protocol,
        )
        description = describe_data(corpus, (train, validation, test))
        class_names = build_class_names(train)
        signature = self._checkpoint_signature(description, class_names)
        state = self._read_checkpoint(signature)
        model = self._build_model(len(class_names))
        model.load_state_dict(state["best_model"])
        model.to(self.device)
        result = {}
        for name, activation in (("relu", True), ("identity", False)):
            model.encode_activation = activation
            metrics, _ = self._evaluate_split(model, corpus, validation, class_names)
            result[name] = {"correct": metrics["correct"], "trial_count": metrics["trial_count"]}
        return result

    def evaluate(self) -> dict:
        """用验证最优权重评估独立测试集，写出汇总指标和逐样本预测。

        Returns:
            dict: 所选协议的测试指标、模型元数据和训练耗时。

        Raises:
            RuntimeError: 训练尚未达到停止条件。
        """
        config = self.config
        corpus, train, validation, test = load_classification_data(config.data_dir, config.image_size, config.protocol)
        description = describe_data(corpus, (train, validation, test))
        class_names = build_class_names(train)
        signature = self._checkpoint_signature(description, class_names)
        state = self._read_checkpoint(signature)
        if not state["stop_reason"]:
            raise RuntimeError("训练尚未结束，请先完成训练再测试")
        model = self._build_model(len(class_names))
        model.to(self.device)
        model.load_state_dict(state["best_model"])

        start_time = perf_counter()
        metrics, trials = self._evaluate_split(model, corpus, test, class_names, keep_trials=True)
        decision_seconds = perf_counter() - start_time
        best = state["best_validation"]
        metrics["protocol"] = config.protocol
        metrics["architecture"] = config.architecture
        metrics["embedding_dim"] = config.embedding_dim
        metrics["num_classes"] = len(class_names)
        metrics["best_epoch"] = best["best_epoch"]
        metrics["validation_accuracy"] = best["accuracy"]
        metrics["completed_epochs"] = len(state["history"])
        metrics["stop_reason"] = state["stop_reason"]
        metrics["training_seconds"] = sum(row["seconds"] for row in state["history"])
        metrics["decision_seconds"] = decision_seconds
        metrics["evaluation_device"] = str(self.device)
        if config.uses_batched_images:
            base_train_images = description["splits"]["train"]["image_count"]
            metrics["affine_copies"] = config.affine_copies
            metrics["effective_train_images"] = base_train_images * (1 + config.affine_copies)
        predictions = {"protocol": config.protocol, "trials": trials}
        write_json(config.run_dir / "predictions.json", predictions)
        write_json(config.run_dir / "metrics.json", metrics)
        return metrics
