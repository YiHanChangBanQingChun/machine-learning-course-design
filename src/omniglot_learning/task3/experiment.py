"""组织三元组训练、验证集选模及固定的 20-way 最近邻测试。"""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from ..common.data import build_episodes, load_data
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
from .config import TripletConfig
from .data import TripletDataset
from .model import TripletNetwork, triplet_losses, triplet_squared_distances

DISTANCE_METRIC = "euclidean"


def train_epoch(
    model: TripletNetwork,
    loader: DataLoader,
    optimizer: torch.optim.SGD,
    device: torch.device,
    margin: float,
    scaler: torch.amp.GradScaler | None,
) -> float:
    """让三个分支共同更新编码器，返回按三元组数加权的一轮平均损失。

    Args:
        model (TripletNetwork): 返回批次内正、负平方距离的模型。
        loader (DataLoader): 按顺序给出锚点、正样本、负样本图像的加载器。
        optimizer (torch.optim.SGD): 更新共享编码器参数的优化器。
        device (torch.device): 模型和训练批次所在的设备。
        margin (float): 异类平方距离应超过同类平方距离的间隔。
        scaler (GradScaler | None): CUDA 混合精度的梯度缩放器，FP32 时为 None。

    Returns:
        float: 按三元组数加权的平均 hinge 损失。
    """
    model.train()
    loss_sum = torch.zeros((), device=device)
    triplet_count = 0
    for x_a, x_p, x_n in loader:
        x_a = x_a.to(device)
        x_p = x_p.to(device)
        x_n = x_n.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            d_ap, d_an = model(x_a, x_p, x_n)
        losses = triplet_losses(d_ap, d_an, margin)
        loss = losses.mean()
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        loss_sum += losses.detach().sum()
        triplet_count += x_a.size(0)
    mean_loss = loss_sum.item() / triplet_count
    return mean_loss


@torch.inference_mode()
def describe_validation_triplets(
    model: TripletNetwork, triplets: TripletDataset, batch_size: int, device: torch.device, margin: float,
) -> dict[str, float]:
    """计算固定验证三元组的损失、平方距离均值和间隔违反比例。

    model 应处于评估模式。每张唯一的图像只编码一次，按索引取出嵌入计算距离。

    Args:
        model (TripletNetwork): 已切换到评估模式的共享编码器。
        triplets (TripletDataset): 由原始预处理图像构成的固定验证三元组。
        batch_size (int): 编码唯一图像和回取三元组嵌入的批次大小。
        device (torch.device): 计算嵌入和距离的设备。
        margin (float): 用于判断正、负平方距离差的间隔。

    Returns:
        dict[str, float]: 平均损失、正负平方距离均值及损失大于零的验证三元组比例。

    Raises:
        ValueError: 验证三元组包含仿射副本。
    """
    if triplets.affine_copies:
        raise ValueError("三元组验证只使用原始预处理图像")
    records = triplets.triplet_records
    image_indices = set()
    for record in records:
        image_indices.update((record.anchor_index, record.positive_index, record.negative_index))
    unique_indices = sorted(image_indices)
    index_to_row = {}
    for row, index in enumerate(unique_indices):
        index_to_row[index] = row
    embedding_batches = []
    for start in range(0, len(unique_indices), batch_size):
        indices = unique_indices[start:start + batch_size]
        images = triplets.corpus.images[indices].to(device)
        embedding_batches.append(model.encode(images))
    embeddings = torch.cat(embedding_batches, dim=0)

    positive_batches = []
    negative_batches = []
    for start in range(0, len(records), batch_size):
        anchor_rows = []
        positive_rows = []
        negative_rows = []
        for record in records[start:start + batch_size]:
            anchor_rows.append(index_to_row[record.anchor_index])
            positive_rows.append(index_to_row[record.positive_index])
            negative_rows.append(index_to_row[record.negative_index])
        h_a = embeddings[anchor_rows]
        h_p = embeddings[positive_rows]
        h_n = embeddings[negative_rows]
        d_ap, d_an = triplet_squared_distances(h_a, h_p, h_n)
        positive_batches.append(d_ap.cpu())
        negative_batches.append(d_an.cpu())
    positive_distances = torch.cat(positive_batches)
    negative_distances = torch.cat(negative_batches)
    losses = triplet_losses(positive_distances, negative_distances, margin)
    active_count = int((losses > 0).sum())
    summary = {
        "triplet_loss": losses.mean().item(),
        "mean_positive_squared_distance": positive_distances.mean().item(),
        "mean_negative_squared_distance": negative_distances.mean().item(),
        "active_triplet_fraction": active_count / len(records),
    }
    return summary


def checkpoint_signature(config: TripletConfig, description: dict) -> dict:
    """记录任务、数据指纹和影响训练及选模结果的参数。

    Args:
        config (TripletConfig): 包含训练预算、间隔及编码器设置的任务 3 配置。
        description (dict): 包含数据指纹的图像划分摘要。

    Returns:
        dict: 用于检查归档兼容性的训练和数据签名。
    """
    signature = {
        "task": "triplet",
        "protocol_version": 1,
        "data_sha256": description["sha256"],
        "seed": config.seed,
        "architecture": config.architecture,
        "embedding_dim": config.embedding_dim,
        "margin": config.margin,
        "amp": config.amp,
        "training": asdict(config.training),
    }
    return signature


class TripletExperiment:
    """在独立的运行目录中组织一组固定间隔与分辨率的实验。"""

    def __init__(self, config: TripletConfig) -> None:
        """绑定配置、设备、CPU 线程数及检查点路径。

        Args:
            config (TripletConfig): 指定数据、设备和检查点目录的任务 3 配置。

        Raises:
            RuntimeError: 明确配置的加速设备不可用。
        """
        self.config = config
        torch.set_num_threads(config.threads)
        self.device = select_device(config.device)
        self.checkpoint_path = config.run_dir / "checkpoint.pt"

    def inspect(self) -> dict:
        """核查数据划分、三元组预算、网络参数和固定评测查询数。

        Returns:
            dict: 划分统计、基础和有效三元组数、网络设置及固定查询数。
        """
        config = self.config
        settings = config.training
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        result = describe_data(corpus, (train, validation, test))
        result["architecture"] = config.architecture
        result["embedding_dim"] = config.embedding_dim
        result["margin"] = config.margin
        result["distance_metric"] = DISTANCE_METRIC
        result["amp"] = config.amp
        result["run_dir"] = str(config.run_dir)
        result["train_triplets"] = settings.train_triplets
        result["validation_triplets"] = settings.validation_triplets
        result["affine_copies"] = settings.affine_copies
        result["effective_train_triplets"] = settings.train_triplets * (1 + settings.affine_copies)
        validation_episodes = build_episodes(validation, 16, config.seed + 2)
        test_episodes = build_episodes(test, 20, config.seed)
        result["validation_trials"] = sum(len(episode.query_indices) for episode in validation_episodes)
        result["test_trials"] = sum(len(episode.query_indices) for episode in test_episodes)
        return result

    def _read_checkpoint(self, signature: dict) -> dict:
        """读取最近进度和验证最优权重，并核验实验签名。

        Args:
            signature (dict): 当前任务、数据和训练设置的预期签名。

        Returns:
            dict: 含最近轮次和验证最优权重的检查点状态。

        Raises:
            FileNotFoundError: 运行目录缺少检查点。
            ValueError: 归档签名与当前实验不一致。
        """
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到任务 3 检查点，请先训练：{self.checkpoint_path}")
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("任务 3 配置或数据与检查点不一致，请核对尺寸、间隔和训练配置")
        return state

    def train(self, resume: bool = False) -> None:
        """训练共享编码器，按固定验证查询的答对数选权重并逐轮保存检查点。

        验证答对数并列时保留较早的轮次。续训使用最近一轮的网络、优化器和训练历史。

        Args:
            resume (bool): 为 True 时加载兼容的检查点，继续尚未结束的训练。

        Raises:
            RuntimeError: 启用了 CUDA 混合精度，当前设备却无法执行 CUDA 训练。
            FileExistsError: 新训练的运行目录已有检查点。
        """
        config = self.config
        settings = config.training
        scaler = None
        training_precision = "fp32"
        if config.amp:
            if self.device.type != "cuda":
                raise RuntimeError("AMP 训练需要可用的 CUDA 设备")
            scaler = make_cuda_grad_scaler()
            training_precision = "cuda_amp_fp16"
        if self.checkpoint_path.exists() and not resume:
            raise FileExistsError(f"检查点已存在，请用 --resume 续训：{self.checkpoint_path}")

        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        signature = checkpoint_signature(config, description)
        torch.manual_seed(config.seed)
        model = TripletNetwork(config.embedding_dim, architecture=config.architecture).to(self.device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=settings.learning_rate,
            momentum=settings.initial_momentum, weight_decay=settings.weight_decay,
        )
        if resume:
            state = self._read_checkpoint(signature)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            if scaler is not None:
                scaler.load_state_dict(state["grad_scaler"])
        else:
            state = {
                "signature": signature,
                "history": [],
                "best_model": {},
                "best_validation": None,
                "stop_reason": None,
            }

        config.run_dir.mkdir(parents=True, exist_ok=True)
        history_path = config.run_dir / "history.csv"
        validation_path = config.run_dir / "validation.json"
        if state["history"]:
            # 检查点先于日志落盘。恢复时补齐中断前可能来不及写出的文本记录。
            write_history(history_path, state["history"])
            write_json(validation_path, state["best_validation"])
        if state["stop_reason"]:
            best_epoch = state["best_validation"]["best_epoch"]
            print(f"训练已结束，最佳轮次 {best_epoch}。", flush=True)
            return

        environment = {
            "device": str(self.device),
            "torch_version": str(torch.__version__),
            "training_precision": training_precision,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        }
        write_json(config.run_dir / "config.json", config.snapshot())
        write_json(config.run_dir / "environment.json", environment)
        write_json(config.run_dir / "split.json", description)

        train_triplets = TripletDataset(corpus, train, settings.train_triplets, config.seed, settings.affine_copies)
        validation_triplets = TripletDataset(corpus, validation, settings.validation_triplets, config.seed + 1)
        validation_episodes = build_episodes(validation, 16, config.seed + 2)
        print(
            f"device={self.device} architecture={config.architecture} train_triplets={len(train_triplets)} "
            f"margin={config.margin} precision={training_precision}",
            flush=True,
        )
        start_epoch = len(state["history"]) + 1
        for epoch in range(start_epoch, settings.max_epochs + 1):
            start_time = perf_counter()
            learning_rate, momentum = set_schedule(optimizer, settings, epoch)
            train_start = perf_counter()
            # 三元组固定采样。只用随轮次变化的种子打乱访问顺序，方便复现和续训。
            loader = make_loader(train_triplets, settings, config.seed + 1000 + epoch, shuffle=True)
            train_loss = train_epoch(model, loader, optimizer, self.device, config.margin, scaler)
            train_seconds = perf_counter() - train_start

            model.eval()
            diagnostic = describe_validation_triplets(
                model, validation_triplets, settings.batch_size, self.device, config.margin,
            )
            results, _ = evaluate_nearest_neighbors(
                model.encode, corpus, validation_episodes, self.device, (DISTANCE_METRIC,),
            )
            current = results[DISTANCE_METRIC]
            previous = state["best_validation"]
            # 三元组损失衡量固定三元组约束，检查点按 20-way 验证正确数选出。
            if previous is None or current["correct"] > previous["correct"]:
                current["best_epoch"] = epoch
                current["margin"] = config.margin
                current["distance_metric"] = DISTANCE_METRIC
                current["triplet_diagnostics"] = diagnostic
                state["best_validation"] = current
                best_model = {}
                for name, tensor in model.state_dict().items():
                    best_model[name] = tensor.detach().cpu().clone()
                state["best_model"] = best_model
            best = state["best_validation"]

            epoch_seconds = perf_counter() - start_time
            history_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": diagnostic["triplet_loss"],
                "validation_one_shot_accuracy": current["one_shot_accuracy"],
                "validation_mean_positive_squared_distance": diagnostic["mean_positive_squared_distance"],
                "validation_mean_negative_squared_distance": diagnostic["mean_negative_squared_distance"],
                "validation_active_triplet_fraction": diagnostic["active_triplet_fraction"],
                "learning_rate": learning_rate,
                "momentum": momentum,
                "seconds": epoch_seconds,
                "train_seconds": train_seconds,
            }
            state["history"].append(history_row)
            if epoch - best["best_epoch"] >= settings.patience:
                state["stop_reason"] = "validation_patience"
            elif epoch == settings.max_epochs:
                state["stop_reason"] = "max_epochs"
            self._save_epoch(state, model, optimizer, scaler)
            write_history(history_path, state["history"])
            write_json(validation_path, best)
            print(
                f"epoch={epoch:03d} loss={train_loss:.4f} val_loss={diagnostic['triplet_loss']:.4f} "
                f"val_1shot={current['one_shot_accuracy']:.2%} best={best['one_shot_accuracy']:.2%} "
                f"active={diagnostic['active_triplet_fraction']:.2%} seconds={epoch_seconds:.1f}",
                flush=True,
            )
            if state["stop_reason"]:
                break

    def _save_epoch(
        self, state: dict, model: TripletNetwork, optimizer: torch.optim.SGD, scaler: torch.amp.GradScaler | None,
    ) -> None:
        """写入最近训练状态，再用完整文件替换检查点。

        Args:
            state (dict): 含历史、最佳轮次和停止原因的运行状态。
            model (TripletNetwork): 当前轮结束后的三元组网络。
            optimizer (torch.optim.SGD): 当前轮结束后的 SGD 状态来源。
            scaler (torch.amp.GradScaler | None): CUDA 混合精度缩放器。FP32 训练时为 None。
        """
        state["model"] = model.state_dict()
        state["optimizer"] = optimizer.state_dict()
        if scaler is not None:
            state["grad_scaler"] = scaler.state_dict()
        temporary_path = self.checkpoint_path.with_suffix(".pt.tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(self.checkpoint_path)

    def evaluate(self) -> dict:
        """用验证最优权重完成 400 次测试，写入总体结果及逐查询距离。

        Returns:
            dict: 400 次 20-way 查询的汇总指标、验证最佳轮次及训练耗时。

        Raises:
            RuntimeError: 训练尚未达到停止条件。
        """
        config = self.config
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        signature = checkpoint_signature(config, description)
        state = self._read_checkpoint(signature)
        if not state["stop_reason"]:
            raise RuntimeError("训练尚未结束，请先完成训练再测试")
        model = TripletNetwork(config.embedding_dim, architecture=config.architecture).to(self.device)
        model.load_state_dict(state["best_model"])
        model.eval()

        episodes = build_episodes(test, 20, config.seed)
        start_time = perf_counter()
        results, trials = evaluate_nearest_neighbors(
            model.encode, corpus, episodes, self.device, (DISTANCE_METRIC,), keep_trials=True,
        )
        decision_seconds = perf_counter() - start_time
        best = state["best_validation"]
        metrics = results[DISTANCE_METRIC]
        metrics["architecture"] = config.architecture
        metrics["embedding_dim"] = config.embedding_dim
        metrics["margin"] = config.margin
        metrics["distance_metric"] = DISTANCE_METRIC
        metrics["best_epoch"] = best["best_epoch"]
        metrics["validation_one_shot_accuracy"] = best["one_shot_accuracy"]
        metrics["completed_epochs"] = len(state["history"])
        metrics["stop_reason"] = state["stop_reason"]
        metrics["training_seconds"] = sum(row["seconds"] for row in state["history"])
        metrics["decision_seconds"] = decision_seconds
        metrics["evaluation_device"] = str(self.device)
        predictions = {"distance_metric": DISTANCE_METRIC, "trials": trials[DISTANCE_METRIC]}
        write_json(config.run_dir / "predictions.json", predictions)
        write_json(config.run_dir / "metrics.json", metrics)
        return metrics
