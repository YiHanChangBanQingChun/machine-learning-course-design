"""组织数据核查、验证集驱动的训练与独立测试。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from ..common.backbone import PAPER_STAGE_SIZES
from ..common.config import TrainingConfig
from ..common.data import Corpus, ORIGINAL_IMAGE_SIZE, WAYS, build_episodes, load_data, read_image
from ..common.pairs import PairDataset
from ..common.runtime import (
    describe_data,
    make_cuda_grad_scaler,
    make_loader,
    select_device,
    set_schedule,
    write_history,
    write_json,
)
from .batches import BatchedTrainingPairs
from .config import Config
from .evaluation import episode_probabilities, evaluate_episodes, score_pairs, select_threshold, verification_accuracy
from .model import KochSiamese, OPTIMIZER_LAYERS

LEGACY_PROTOCOL_VERSION = 1
KOCH_PROTOCOL_VERSION = 2


def build_optimizer(model: KochSiamese, config: Config) -> torch.optim.SGD:
    """创建 SGD 优化器，根据配置使用统一或逐层参数组。

    Args:
        model (KochSiamese): 提供共享卷积分支和相似度层的网络。
        config (Config): 提供全局优化参数及逐层覆盖值的实验配置。

    Returns:
        torch.optim.SGD: 已绑定模型参数的优化器。默认权重按层设置衰减，偏置跳过衰减。
    """
    settings = config.training
    parameters = model.parameters()
    paper_layout = config.architecture in PAPER_STAGE_SIZES
    # 新协议在两种分辨率下均采用论文的参数更新量递推。旧协议保留原先的布局差异。
    use_layer_groups = bool(config.layers) or paper_layout or not config.legacy_protocol
    paper_velocity = (paper_layout or not config.legacy_protocol) and not config.legacy_sgd
    if use_layer_groups:
        groups = []
        for name in OPTIMIZER_LAYERS:
            if name == "similarity_layer":
                module = model.similarity_layer
            else:
                module = getattr(model.backbone, name)
            initial_lr = settings.learning_rate
            maximum_momentum = settings.maximum_momentum
            weight_decay = settings.weight_decay
            layer = config.layers.get(name)
            if layer is not None:
                if layer.learning_rate is not None:
                    initial_lr = layer.learning_rate
                if layer.maximum_momentum is not None:
                    maximum_momentum = layer.maximum_momentum
                if layer.l2_penalty is not None:
                    # λ ||W||² 的梯度为 2λW，SGD 接收的是 2λ。
                    weight_decay = 2 * layer.l2_penalty
            groups.append({
                "params": [module.weight],
                "initial_lr": initial_lr,
                "maximum_momentum": maximum_momentum,
                "weight_decay": weight_decay,
                "paper_velocity": paper_velocity,
            })
            if module.bias is not None:
                groups.append({
                    "params": [module.bias],
                    "initial_lr": initial_lr,
                    "maximum_momentum": maximum_momentum,
                    "weight_decay": 0.0,
                    "paper_velocity": paper_velocity,
                })
        parameters = groups
    optimizer = torch.optim.SGD(
        parameters, lr=settings.learning_rate, weight_decay=settings.weight_decay,
        momentum=settings.initial_momentum,
    )
    return optimizer


def train_epoch(
    model: KochSiamese, loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.SGD, device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """完成一轮图像对训练，并让两条分支的梯度更新同一组参数。

    Args:
        model (KochSiamese): 待训练的共享权重网络。
        loader (Iterable): 当前这一轮的图像对与标签批次。
        optimizer (torch.optim.SGD): 用于更新模型参数的优化器。
        device (torch.device): 模型与训练批次使用的设备。
        scaler (torch.amp.GradScaler | None): CUDA 混合精度的梯度缩放器。默认以 FP32 张量训练。

    Returns:
        float: 按图像对数量加权的平均二元交叉熵。
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    loss_sum = torch.zeros((), device=device)
    pair_count = 0
    # 每个样本由两张图像和同类标签 y 构成。1 表示同一字符，0 表示不同字符。
    for x_1, x_2, y in loader:
        x_1 = x_1.to(device)
        x_2 = x_2.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            logits = model(x_1, x_2)
            loss = criterion(logits, y)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        batch_pairs = y.numel()
        loss_sum += loss.detach() * batch_pairs
        pair_count += batch_pairs
    mean_loss = loss_sum.item() / pair_count
    return mean_loss


def checkpoint_signature(config: Config, data_description: dict) -> dict:
    """整理恢复训练和评估时需要匹配的实验设置。

    Args:
        config (Config): 包含网络布局、采样种子和训练参数的配置。
        data_description (dict): 含有 sha256 字段的数据核查结果。

    Returns:
        dict: 包含数据指纹与关键设置的检查点签名，不含运行目录。
    """
    protocol_version = KOCH_PROTOCOL_VERSION
    if config.legacy_protocol:
        protocol_version = LEGACY_PROTOCOL_VERSION
    signature = {
        "protocol_version": protocol_version,
        "seed": config.seed,
        "training": asdict(config.training),
        "data_sha256": data_description["sha256"],
    }
    if config.architecture != "valid28":
        signature["architecture"] = config.architecture
    if config.layers:
        signature["layers"] = asdict(config)["layers"]
    if config.training.affine_copies:
        signature["affine_geometry"] = "native_105_translation"
    if config.amp:
        signature["training_precision"] = "cuda_amp_fp16"
    if protocol_version == KOCH_PROTOCOL_VERSION and config.legacy_sgd:
        signature["legacy_sgd"] = True
    if config.batched_pairs:
        signature["training_pair_batching"] = "batched_affine_v1"
    if config.affine_before_resize:
        # 原图变化可能被缩图抹掉，单独比对源图指纹才能可靠续训。
        signature["affine_before_resize"] = True
        signature["affine_source_sha256"] = data_description["affine_source_sha256"]
    if config.independent_train_pairs:
        signature["independent_train_pairs"] = True
    return signature


class Experiment:
    """使用一个实验配置组织数据核查、训练、测试、预测和出图。"""

    def __init__(self, config: Config) -> None:
        """绑定实验配置，设置 PyTorch 线程数和检查点位置。

        Args:
            config (Config): 提供数据、输出路径和设备设置的实验配置。

        Raises:
            RuntimeError: 明确配置的加速设备不可用。
        """
        self.config = config
        if config.affine_before_resize:
            if not config.batched_pairs or not config.training.affine_copies:
                raise ValueError("affine_before_resize 需要启用批量配对，并配置仿射副本")
            if config.image_size >= ORIGINAL_IMAGE_SIZE:
                raise ValueError("affine_before_resize 需要使用小于原图的输入尺寸")
        # 设置 PyTorch 的 CPU 算子线程数。DataLoader 的工作进程由 num_workers 单独控制。
        torch.set_num_threads(config.threads)
        self.device = select_device(config.device)
        self.checkpoint_path = config.run_dir / "checkpoint.pt"

    def _load_affine_source(self, corpus: Corpus, description: dict) -> torch.Tensor | None:
        """核对仿射原图与预处理图像的索引，并记录源图指纹。

        Args:
            corpus (Corpus): 按模型输入尺寸预处理的图像库。
            description (dict): 当前运行的划分和数据指纹记录。

        Returns:
            torch.Tensor | None: 启用先仿射再缩图时，返回与 corpus 行顺序相同的 105×105 图像。
        """
        if not self.config.affine_before_resize:
            return None
        original, train, validation, test = load_data(self.config.data_dir, ORIGINAL_IMAGE_SIZE)
        if original.relative_paths != corpus.relative_paths:
            raise ValueError("仿射原图与预处理图像的路径索引不一致")
        source_description = describe_data(original, (train, validation, test))
        description["affine_source_sha256"] = source_description["sha256"]
        return original.images

    def inspect(self) -> dict:
        """读取数据并核对划分、配对预算及固定评测协议。

        Returns:
            dict: 图像形状、数据指纹、各划分统计、运行目录和查询数量。
        """
        config = self.config
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        result = describe_data(corpus, (train, validation, test))
        if config.affine_before_resize:
            self._load_affine_source(corpus, result)
            result["affine_before_resize"] = True
        result["architecture"] = config.architecture
        result["amp"] = config.amp
        result["train_pairs"] = config.training.train_pairs
        result["validation_pairs"] = config.training.validation_pairs
        result["test_pairs"] = config.training.test_pairs
        result["affine_copies"] = config.training.affine_copies
        result["effective_train_pairs"] = config.training.train_pairs * (1 + config.training.affine_copies)
        result["legacy_protocol"] = config.legacy_protocol
        result["batched_pairs"] = config.batched_pairs
        result["independent_train_pairs"] = config.independent_train_pairs or config.legacy_protocol
        result["run_dir"] = str(config.run_dir)
        score_l2 = config.training.weight_decay / 2
        score_layer = config.layers.get("similarity_layer")
        if score_layer is not None and score_layer.l2_penalty is not None:
            score_l2 = score_layer.l2_penalty
        result["score_l2_penalty"] = score_l2
        validation_episodes = build_episodes(
            validation, 16, config.seed + 2, random_alphabets=not config.legacy_protocol,
        )
        test_episodes = build_episodes(test, 20, config.seed)
        result["validation_trials"] = sum(len(episode.query_indices) for episode in validation_episodes)
        result["test_trials"] = sum(len(episode.query_indices) for episode in test_episodes)
        return result

    def _read_checkpoint(self, signature: dict) -> dict:
        """从磁盘读取检查点，并核验当前配置及数据指纹。

        Args:
            signature (dict): 由当前实验配置和数据计算的预期签名。

        Returns:
            dict: 加载到 CPU 的检查点，含训练进度、优化器状态和验证最优权重。

        Raises:
            FileNotFoundError: 找不到当前运行的检查点。
            ValueError: 检查点签名与当前配置或数据不一致。
        """
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到检查点，请先训练：{self.checkpoint_path}")
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["signature"] == signature:
            return state
        # 允许常用入口打开旧归档，其余配置和数据指纹仍须逐项匹配。
        if signature["protocol_version"] == KOCH_PROTOCOL_VERSION:
            legacy_signature = signature.copy()
            legacy_signature["protocol_version"] = LEGACY_PROTOCOL_VERSION
            legacy_signature.pop("legacy_sgd", None)
            if state["signature"] == legacy_signature:
                return state
        raise ValueError("本次配置或数据与检查点不一致，请选择对应配置或使用新的运行目录")

    def train(self, resume: bool = False) -> None:
        """训练孪生验证网络，并根据固定的 320 次验证查询选择最佳权重。

        逐轮保存最近权重、优化器状态、最佳权重及历史。达到轮数上限或验证准确率
        连续指定轮数没有提高时结束训练。

        Args:
            resume (bool): 是否从同一运行的最近一轮检查点继续训练。

        Raises:
            FileExistsError: 未指定续训且目标目录已有检查点。
            FileNotFoundError: 续训时缺少检查点，或找不到输入数据。
            ValueError: 续训配置或数据指纹与已有记录不同。
            RuntimeError: 启用 AMP 训练时未使用 CUDA 设备。
        """
        config = self.config
        settings = config.training
        is_cuda = self.device.type == "cuda"
        scaler = None
        training_precision = "fp32"
        if config.amp:
            if not is_cuda:
                raise RuntimeError("AMP 训练需要可用的 CUDA 设备")
            scaler = make_cuda_grad_scaler()
            training_precision = "cuda_amp_fp16"
        if self.checkpoint_path.exists() and not resume:
            raise FileExistsError(f"{self.checkpoint_path} 已存在。可用 --resume 续跑或更换运行目录。")
        # 训练、验证和测试划分的图像路径和像素不变，且在训练轮次之间固定。
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        affine_source_images = self._load_affine_source(corpus, description)
        signature = checkpoint_signature(config, description)
        if resume:
            state = self._read_checkpoint(signature)
            if state["signature"]["protocol_version"] == LEGACY_PROTOCOL_VERSION:
                config = replace(config, legacy_protocol=True)
        torch.manual_seed(config.seed)
        model = KochSiamese(config.architecture).to(self.device)
        if config.batched_pairs and is_cuda:
            model.to(memory_format=torch.channels_last)

        optimizer = build_optimizer(model, config)
        if resume:
            if config.legacy_sgd:
                saved_groups = state["optimizer"]["param_groups"]
                if any(group.get("paper_velocity") for group in saved_groups):
                    raise ValueError("--legacy-sgd 只能继续使用旧 SGD 梯度缓冲的归档")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scaler is not None:
                scaler.load_state_dict(state["grad_scaler"])
        else:
            state = {
                "signature": signature,
                "history": [],
                "best_model": {},
                "best_epoch": 0,
                "best_accuracy": -1.0,
                "best_threshold": 0.5,
                "stop_reason": None,
            }

        config.run_dir.mkdir(parents=True, exist_ok=True)
        momentum_update = "sgd_gradient_buffer"
        if any(group.get("paper_velocity") for group in optimizer.param_groups):
            momentum_update = "parameter_update_velocity"
        environment = {
            "device": str(self.device), "torch_version": str(torch.__version__),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "momentum_update": momentum_update,
            "training_precision": training_precision,
            "batched_pairs": config.batched_pairs,
        }
        write_json(config.run_dir / "config.json", config.snapshot())
        write_json(config.run_dir / "environment.json", environment)
        write_json(config.run_dir / "split.json", description)
        if state["history"]:
            write_history(config.run_dir / "history.csv", state["history"])
        if state["stop_reason"]:
            print(f"训练已结束，最佳轮次 {state['best_epoch']}。", flush=True)
            return

        # 训练轮次之间只改变访问顺序。两种验证数据在训练开始时固定。
        use_koch_protocol = not config.legacy_protocol
        matched_training_pairs = use_koch_protocol and not config.independent_train_pairs
        train_pairs = PairDataset(
            corpus, train, settings.train_pairs, config.seed, settings.affine_copies,
            matched_pairs=matched_training_pairs,
        )
        validation_pairs = PairDataset(
            corpus, validation, settings.validation_pairs, config.seed + 1, matched_pairs=use_koch_protocol,
        )
        validation_episodes = build_episodes(validation, 16, config.seed + 2, random_alphabets=use_koch_protocol)
        print(
            f"device={self.device} train_pairs={len(train_pairs)} "
            f"validation_pairs={len(validation_pairs)} precision={training_precision}",
            flush=True,
        )
        batched_pairs = None
        if config.batched_pairs:
            prepare_start = perf_counter()
            batched_pairs = BatchedTrainingPairs(train_pairs, self.device, affine_source_images=affine_source_images)
            # 批量加载器接管源图，CUDA 训练无需同时在主存保留这一份。
            del affine_source_images
            environment["pair_batch_preparation_seconds"] = perf_counter() - prepare_start
            write_json(config.run_dir / "environment.json", environment)
        start_epoch = len(state["history"]) + 1
        for epoch in range(start_epoch, settings.max_epochs + 1):
            # 训练轮次之间的随机种子不同，保证每轮访问顺序不同。验证集和测试集的划分、查询和候选图固定。
            start_time = perf_counter()
            learning_rate, momentum = set_schedule(optimizer, settings, epoch)
            if is_cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            train_start = perf_counter()
            loader_seed = config.seed + 1000 + epoch
            if batched_pairs is None:
                train_loader = make_loader(train_pairs, settings, loader_seed, shuffle=True)
            else:
                train_loader = batched_pairs.batches(settings, loader_seed)
            train_loss = train_epoch(model, train_loader, optimizer, self.device, scaler)
            train_seconds = perf_counter() - train_start
            train_peak_allocated_mib = None
            train_peak_reserved_mib = None
            if is_cuda:
                train_peak_allocated_mib = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                train_peak_reserved_mib = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
            validation_loss, probabilities, labels = score_pairs(
                model, validation_pairs, settings.batch_size, self.device,
            )
            threshold = select_threshold(probabilities, labels)
            pair_accuracy = verification_accuracy(probabilities, labels, threshold)
            validation_results, _ = evaluate_episodes(model, corpus, validation_episodes, self.device)
            accuracy = validation_results["one_shot_accuracy"]
            epoch_seconds = perf_counter() - start_time
            history_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_verification_accuracy": pair_accuracy,
                "validation_one_shot_accuracy": accuracy,
                "learning_rate": learning_rate,
                "momentum": momentum,
                "seconds": epoch_seconds,
                "train_seconds": train_seconds,
                "train_pairs_per_second": len(train_pairs) / train_seconds,
                "train_peak_cuda_allocated_mib": train_peak_allocated_mib,
                "train_peak_cuda_reserved_mib": train_peak_reserved_mib,
            }
            state["history"].append(history_row)
            if accuracy > state["best_accuracy"]:
                state["best_epoch"] = epoch
                state["best_accuracy"] = accuracy
                state["best_threshold"] = threshold
                state["best_model"] = {}
                for name, parameter in model.state_dict().items():
                    state["best_model"][name] = parameter.detach().cpu().clone()
            elapsed_without_improvement = epoch - state["best_epoch"]
            if elapsed_without_improvement >= settings.patience:
                state["stop_reason"] = "validation_patience"
            elif epoch == settings.max_epochs:
                state["stop_reason"] = "max_epochs"
            state["model"] = model.state_dict()
            state["optimizer"] = optimizer.state_dict()
            if scaler is not None:
                state["grad_scaler"] = scaler.state_dict()
            temporary_path = self.checkpoint_path.with_suffix(".pt.tmp")
            torch.save(state, temporary_path)
            temporary_path.replace(self.checkpoint_path)
            write_history(config.run_dir / "history.csv", state["history"])
            print(
                f"epoch={epoch:03d} loss={train_loss:.4f} val_bce={validation_loss:.4f} "
                f"val_1shot={accuracy:.2%} best={state['best_accuracy']:.2%} seconds={epoch_seconds:.1f}",
                flush=True,
            )
            if state["stop_reason"]:
                break

    def evaluate(self) -> dict:
        """用验证集选出的最优权重和验证阈值执行独立测试。

        结果写入 metrics.json 和 predictions.json。后者保留 Lake 测试清单中
        每次查询的全部候选概率及判定。

        Returns:
            dict: 包含 one-shot 总体与分字母表指标、成对验证指标及训练摘要。

        Raises:
            FileNotFoundError: 找不到所需数据或训练检查点。
            ValueError: 检查点与当前配置或数据不匹配。
            RuntimeError: 训练尚未因达到预算或触发早停而结束。
        """
        config = self.config
        settings = config.training
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        self._load_affine_source(corpus, description)
        signature = checkpoint_signature(config, description)
        state = self._read_checkpoint(signature)
        if not state["stop_reason"]:
            raise RuntimeError("训练尚未结束，请恢复训练并达到预算或触发早停后再测试")
        model = KochSiamese(config.architecture).to(self.device)
        model.load_state_dict(state["best_model"])
        use_koch_protocol = state["signature"]["protocol_version"] == KOCH_PROTOCOL_VERSION
        test_pairs = PairDataset(corpus, test, settings.test_pairs, config.seed + 3, matched_pairs=use_koch_protocol)
        verification_loss, probabilities, labels = score_pairs(
            model, test_pairs, settings.batch_size, self.device,
        )
        test_episodes = build_episodes(test, 20, config.seed)
        start_time = perf_counter()
        metrics, trials = evaluate_episodes(model, corpus, test_episodes, self.device, keep_trials=True)
        # 计时只覆盖 one-shot 判定。成对测试沿用最佳验证轮选出的阈值。
        metrics["decision_seconds"] = perf_counter() - start_time
        threshold = state["best_threshold"]
        metrics["verification_accuracy"] = verification_accuracy(probabilities, labels, threshold)
        metrics["verification_threshold"] = threshold
        metrics["verification_loss"] = verification_loss
        metrics["verification_pairs"] = len(test_pairs)
        metrics["best_epoch"] = state["best_epoch"]
        metrics["validation_one_shot_accuracy"] = state["best_accuracy"]
        metrics["completed_epochs"] = len(state["history"])
        metrics["stop_reason"] = state["stop_reason"]
        metrics["training_seconds"] = sum(row["seconds"] for row in state["history"])
        metrics["evaluation_device"] = str(self.device)
        write_json(config.run_dir / "predictions.json", {"trials": trials})
        write_json(config.run_dir / "metrics.json", metrics)
        return metrics

    def predict(self, query_path: Path, support_paths: list[Path]) -> dict:
        """用已完成训练的最佳权重，在指定的 20 张候选图中识别一张查询图。

        Args:
            query_path (Path): 一张原始 105×105 查询图的路径。
            support_paths (list[Path]): 20 张不同的原始候选图路径，每个类别提供一张。

        Returns:
            dict: 获选候选、按输入顺序排列的候选概率及最佳轮次等信息。

        Raises:
            ValueError: 候选数量、图像路径或原图尺寸不合法，或者配置与检查点不匹配。
            FileNotFoundError: 找不到划分记录、检查点或指定图像。
            RuntimeError: 当前运行的训练尚未结束。
        """
        if len(support_paths) != WAYS or len(set(support_paths)) != WAYS:
            raise ValueError("需要恰好 20 个不同的候选文件，每个候选对应一个字符类别")
        if query_path in support_paths:
            raise ValueError("查询图不能同时作为候选图")

        config = self.config
        description_path = config.run_dir / "split.json"
        if not description_path.is_file():
            raise FileNotFoundError(f"找不到划分记录，请先训练：{description_path}")
        description = json.loads(description_path.read_text(encoding="utf-8"))
        signature = checkpoint_signature(config, description)
        state = self._read_checkpoint(signature)
        if not state["stop_reason"]:
            raise RuntimeError("请先完成训练，再使用最优验证权重预测")

        query_image = read_image(query_path, config.image_size)
        query_images = torch.from_numpy(query_image).unsqueeze(0).unsqueeze(0)
        candidate_images = []
        for path in support_paths:
            image = read_image(path, config.image_size)
            candidate_images.append(torch.from_numpy(image))
        support_images = torch.stack(candidate_images).unsqueeze(1)
        model = KochSiamese(config.architecture).to(self.device)
        model.load_state_dict(state["best_model"])
        scores = episode_probabilities(model, query_images, support_images, self.device)
        probabilities = scores[0].tolist()
        prediction = scores[0].argmax().item()
        candidates = []
        for path, probability in zip(support_paths, probabilities, strict=True):
            candidates.append({"path": str(path), "same_class_probability": probability})
        result = {
            "query": str(query_path),
            "candidate": candidates[prediction],
            "candidates": candidates,
            "best_epoch": state["best_epoch"],
            "architecture": config.architecture,
        }
        return result

    def figures(self) -> None:
        """读取已有训练和测试记录，生成训练曲线、预测示例、卷积核及结构图。

        Raises:
            FileNotFoundError: 找不到生成图件所需的检查点、数据或运行记录。
            ValueError: 检查点与当前配置或数据不匹配。
        """
        from .figures import render_figures

        config = self.config
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        self._load_affine_source(corpus, description)
        signature = checkpoint_signature(config, description)
        state = self._read_checkpoint(signature)
        model = KochSiamese(config.architecture)
        model.load_state_dict(state["best_model"])
        render_figures(config.run_dir, corpus.images, model)
