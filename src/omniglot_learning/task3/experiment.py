"""组织三元组训练、验证集选模及固定的 20-way 最近邻测试。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from time import perf_counter

import torch

from ..common.batches import BatchedImageGroups
from ..common.data import Corpus, Split, build_episodes, load_data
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
from .data import TripletDataset, sample_triplets
from .mining import mine_semi_hard_negatives
from .model import TripletNetwork, triplet_losses, triplet_squared_distances

DISTANCE_METRIC = "euclidean"
TRAIN_PROBE_TRIPLETS = 1000
# 挖掘编码只做前向，批大小可以小于训练批，降低 4 GB 显存上的峰值占用。
MINING_ENCODE_BATCH_SIZE = 32


def train_epoch(
    model: TripletNetwork,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.SGD,
    device: torch.device,
    margin: float,
    scaler: torch.amp.GradScaler | None,
    after_batch: Callable[[int], None] | None = None,
) -> float:
    """让三个分支共同更新编码器，返回按三元组数加权的一轮平均损失。

    Args:
        model (TripletNetwork): 返回批次内正、负平方距离的模型。
        loader (Iterable): 按顺序给出锚点、正样本和负样本的批次。
        optimizer (torch.optim.SGD): 更新共享编码器参数的优化器。
        device (torch.device): 模型和训练批次所在的设备。
        margin (float): 异类平方距离应超过同类平方距离的间隔。
        scaler (GradScaler | None): CUDA 混合精度的梯度缩放器，FP32 时为 None。
        after_batch (Callable | None): 完成一个批次后的回调，参数为轮内批次编号。

    Returns:
        float: 按三元组数加权的平均 hinge 损失。
    """
    model.train()
    loss_sum = torch.zeros((), device=device)
    triplet_count = 0
    for batch_index, (x_a, x_p, x_n) in enumerate(loader, start=1):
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
        if after_batch is not None:
            after_batch(batch_index)
    mean_loss = loss_sum.item() / triplet_count
    return mean_loss


@torch.inference_mode()
@torch.inference_mode()
def encode_image_indices(
    model: TripletNetwork, corpus: Corpus, image_indices: list[int], batch_size: int, device: torch.device,
) -> torch.Tensor:
    """按传入的图像索引顺序缓存嵌入，调用方先切换到评估模式。

    缓存用于筛选索引和统计距离。实际训练会重新编码所选图像并反向传播。
    全程使用推理模式，避免为每个批次保留激活图；每批编码后立即回传 CPU。

    Args:
        model (TripletNetwork): 已处于评估模式的共享编码器。
        corpus (Corpus): 预处理图像及其全局索引。
        image_indices (list[int]): 要编码的非空图像索引列表。
        batch_size (int): 每次编码的图像数上限。
        device (torch.device): 编码器所在的设备。

    Returns:
        torch.Tensor: 按索引列表顺序排列的 FP32 图像嵌入。
    """
    embedding_batches = []
    for start in range(0, len(image_indices), batch_size):
        indices = image_indices[start:start + batch_size]
        images = corpus.images[indices].to(device)
        embedding_batches.append(model.encode(images).cpu())
    embeddings = torch.cat(embedding_batches, dim=0)
    return embeddings


@torch.inference_mode()
def describe_validation_triplets(
    model: TripletNetwork, triplets: TripletDataset, batch_size: int, device: torch.device, margin: float,
) -> dict[str, float]:
    """计算固定验证三元组或训练探针的损失、平方距离均值和间隔违反比例。

    model 应处于评估模式。每张唯一的图像只编码一次，按索引取出嵌入计算距离。

    Args:
        model (TripletNetwork): 已切换到评估模式的共享编码器。
        triplets (TripletDataset): 由原始预处理图像构成的固定三元组。
        batch_size (int): 编码唯一图像和回取三元组嵌入的批次大小。
        device (torch.device): 计算嵌入和距离的设备。
        margin (float): 用于判断正、负平方距离差的间隔。

    Returns:
        dict[str, float]: 平均损失、正负平方距离均值及损失大于零的三元组比例。

    Raises:
        ValueError: 诊断三元组包含仿射副本。
    """
    if triplets.affine_copies:
        raise ValueError("三元组距离诊断只使用原始预处理图像")
    records = triplets.triplet_records
    image_indices = set()
    for record in records:
        image_indices.update((record.anchor_index, record.positive_index, record.negative_index))
    unique_indices = sorted(image_indices)
    index_to_row = {}
    for row, index in enumerate(unique_indices):
        index_to_row[index] = row
    embeddings = encode_image_indices(model, triplets.corpus, unique_indices, batch_size, device)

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
        "training": config.training.checkpoint_settings(),
    }
    if config.batched_triplets:
        signature["training_triplet_batching"] = "batched_affine_v1"
    if config.validation_interval_batches:
        signature["validation_interval_batches"] = config.validation_interval_batches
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
        if config.batched_triplets:
            result["batched_triplets"] = True
        if settings.sampling != "fixed_random":
            result["sampling"] = settings.sampling
        if settings.sampling == "semi_hard":
            result["mining_warmup_epochs"] = settings.mining_warmup_epochs
            result["mining_fraction"] = settings.mining_fraction
            if settings.mining_stop_epoch:
                result["mining_stop_epoch"] = settings.mining_stop_epoch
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

    def _sample_epoch_triplets(
        self, corpus: Corpus, train: Split, model: TripletNetwork, epoch: int,
    ) -> tuple[TripletDataset, int, int]:
        """为逐轮采样生成训练集，返回数据集、挖掘请求数和命中数。

        随机重采样组和半困难组使用相同的基础索引。挖掘只替换负例，
        并使用由实验种子和轮次派生的独立随机序列，以便从检查点复现。

        Args:
            corpus (Corpus): 通过图像索引读取预处理图像的数据集。
            train (Split): 提供基础记录和挖掘候选的训练划分。
            model (TripletNetwork): 完成本轮更新前已有的共享编码器。
            epoch (int): 即将开始的训练轮次，从 1 开始。

        Returns:
            tuple[TripletDataset, int, int]: 本轮训练集、挖掘请求数和命中数。
        """
        config = self.config
        settings = config.training
        # 将逐轮采样的种子与固定验证、探针和加载器的种子分开。
        sampling_seed = config.seed + 2000 * epoch
        records = sample_triplets(train, settings.train_triplets, sampling_seed)
        requested_count = 0
        matched_count = 0
        mining_active = (
            settings.sampling == "semi_hard"
            and epoch > settings.mining_warmup_epochs
            and (settings.mining_stop_epoch == 0 or epoch <= settings.mining_stop_epoch)
        )
        if mining_active:
            train_image_indices = []
            for characters in train.alphabets.values():
                for drawings in characters.values():
                    train_image_indices.extend(drawings.values())
            train_image_indices.sort()
            image_rows = {}
            for row, image_index in enumerate(train_image_indices):
                image_rows[image_index] = row

            # 仅在训练划分中搜索。此处的嵌入来自本轮更新前的模型。
            model.eval()
            if self.device.type == "cuda":
                # 批量三元组缓存占着显存，编码前先释放上一轮留下的临时块。
                torch.cuda.empty_cache()
            embeddings = encode_image_indices(
                model, corpus, train_image_indices, MINING_ENCODE_BATCH_SIZE, self.device,
            )
            # 一次传回整份缓存，避免每个候选组都等待加速设备同步。
            embeddings = embeddings.cpu()
            mining_seed = sampling_seed + 1
            records, requested_count, matched_count = mine_semi_hard_negatives(
                train, records, embeddings, image_rows, config.margin, settings.mining_fraction, mining_seed,
            )

        triplets = TripletDataset(
            corpus, train, settings.train_triplets, sampling_seed, settings.affine_copies, triplet_records=records,
        )
        return triplets, requested_count, matched_count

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
        if config.batched_triplets and self.device.type == "cuda":
            model.to(memory_format=torch.channels_last)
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
        batch_history_path = config.run_dir / "batch_validation.csv"
        validation_interval = config.validation_interval_batches
        if validation_interval:
            state.setdefault("batch_history", [])
        if state["history"]:
            # 检查点先于日志落盘。恢复时补齐中断前可能来不及写出的文本记录。
            write_history(history_path, state["history"])
            write_json(validation_path, state["best_validation"])
            if validation_interval:
                write_history(batch_history_path, state["batch_history"])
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

        fixed_triplets = None
        if settings.sampling == "fixed_random":
            fixed_triplets = TripletDataset(corpus, train, settings.train_triplets, config.seed, settings.affine_copies)
        batch_groups = None
        if config.batched_triplets:
            # 图像库在设备上只装一次。逐轮重采样只替换图像索引和矩阵。
            batch_groups = BatchedImageGroups(corpus.images, self.device)
            if fixed_triplets is not None:
                batch_groups.prepare(fixed_triplets.image_groups(), len(fixed_triplets), fixed_triplets.seed)
        # 独立的随机探针固定到整个运行，用同一批未增强组合测量训练后的活跃程度。
        train_probe = TripletDataset(corpus, train, TRAIN_PROBE_TRIPLETS, config.seed + 3)
        validation_triplets = TripletDataset(corpus, validation, settings.validation_triplets, config.seed + 1)
        validation_episodes = build_episodes(validation, 16, config.seed + 2)
        effective_train_triplets = settings.train_triplets * (1 + settings.affine_copies)
        train_batch_count = (effective_train_triplets + settings.batch_size - 1) // settings.batch_size
        print(
            f"device={self.device} architecture={config.architecture} train_triplets={effective_train_triplets} "
            f"margin={config.margin} precision={training_precision} sampling={settings.sampling}",
            flush=True,
        )
        def record_validation(epoch: int, batch_index: int, *, full: bool) -> tuple[dict, dict, dict | None]:
            """在固定验证查询上选检查点，轮末额外记录诊断与训练探针。

            Args:
                epoch (int): 当前训练轮次。
                batch_index (int): 本轮内已完成的批次编号。
                full (bool): 是否同时计算三元组诊断和训练探针；轮内验证只用固定验证查询。

            Returns:
                tuple[dict, dict, dict | None]: 当前验证指标、固定三元组诊断和可选的训练探针诊断。
            """
            model.eval()
            diagnostic = describe_validation_triplets(
                model, validation_triplets, settings.batch_size, self.device, config.margin,
            )
            results, _ = evaluate_nearest_neighbors(
                model.encode, corpus, validation_episodes, self.device, (DISTANCE_METRIC,),
            )
            current = results[DISTANCE_METRIC]
            cumulative_batches = None
            if validation_interval:
                cumulative_batches = (epoch - 1) * train_batch_count + batch_index
                state["batch_history"].append({
                    "epoch": epoch,
                    "batch_in_epoch": batch_index,
                    "cumulative_train_batches": cumulative_batches,
                    "validation_loss": diagnostic["triplet_loss"],
                    "validation_one_shot_accuracy": current["one_shot_accuracy"],
                })
            previous = state["best_validation"]
            # 三元组损失衡量固定三元组约束，检查点按 20-way 验证正确数选出。
            if previous is None or current["correct"] > previous["correct"]:
                selected = dict(current)
                selected["best_epoch"] = epoch
                selected["margin"] = config.margin
                selected["distance_metric"] = DISTANCE_METRIC
                selected["triplet_diagnostics"] = diagnostic
                if cumulative_batches is not None:
                    selected["best_batch"] = cumulative_batches
                state["best_validation"] = selected
                best_model = {}
                for name, tensor in model.state_dict().items():
                    best_model[name] = tensor.detach().cpu().clone()
                state["best_model"] = best_model
            probe_diagnostic = None
            if full:
                probe_diagnostic = describe_validation_triplets(
                    model, train_probe, settings.batch_size, self.device, config.margin,
                )
            return current, diagnostic, probe_diagnostic

        start_epoch = len(state["history"]) + 1
        for epoch in range(start_epoch, settings.max_epochs + 1):
            start_time = perf_counter()
            learning_rate, momentum = set_schedule(optimizer, settings, epoch)
            sampling_seconds = 0.0
            requested_count = 0
            matched_count = 0
            train_triplets = fixed_triplets
            if train_triplets is None:
                sampling_start = perf_counter()
                train_triplets, requested_count, matched_count = self._sample_epoch_triplets(
                    corpus, train, model, epoch,
                )
                if batch_groups is not None:
                    batch_groups.prepare(train_triplets.image_groups(), len(train_triplets), train_triplets.seed)
                sampling_seconds = perf_counter() - sampling_start

            intra_validation_seconds = 0.0

            def validate_during_epoch(batch_index: int) -> None:
                """在轮内间隔点验证，轮末仍沿用完整验证流程。
                Args:
                    batch_index (int): 当前轮内的批序号。
                """
                nonlocal intra_validation_seconds
                if batch_index >= train_batch_count or batch_index % validation_interval != 0:
                    return
                validation_start = perf_counter()
                mid_current, mid_diagnostic, _ = record_validation(epoch, batch_index, full=False)
                model.train()
                intra_validation_seconds += perf_counter() - validation_start
                print(
                    f"validation epoch={epoch:03d} batch={batch_index}/{train_batch_count} "
                    f"accuracy={mid_current['one_shot_accuracy']:.2%} loss={mid_diagnostic['triplet_loss']:.4f}",
                    flush=True,
                )

            train_start = perf_counter()
            # 三种策略都用同一轮次种子打乱，固定随机组仍采用原来的组池和顺序。
            loader_seed = config.seed + 1000 + epoch
            if batch_groups is None:
                loader = make_loader(train_triplets, settings, loader_seed, shuffle=True)
            else:
                loader = batch_groups.image_batches(settings, loader_seed)
            if validation_interval:
                callback = validate_during_epoch
            else:
                callback = None
            train_loss = train_epoch(model, loader, optimizer, self.device, config.margin, scaler, callback)
            train_seconds = perf_counter() - train_start - intra_validation_seconds

            current, diagnostic, probe_diagnostic = record_validation(epoch, train_batch_count, full=True)
            best = state["best_validation"]

            epoch_seconds = perf_counter() - start_time
            fallback_count = requested_count - matched_count
            cumulative_train_batches = epoch * train_batch_count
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
                "sampling_seconds": sampling_seconds,
                "intra_validation_seconds": intra_validation_seconds,
                "train_probe_active_triplet_fraction": probe_diagnostic["active_triplet_fraction"],
                "mining_requested": requested_count,
                "mining_matched": matched_count,
                "mining_fallback": fallback_count,
                "cumulative_train_batches": cumulative_train_batches,
            }
            state["history"].append(history_row)
            if epoch - best["best_epoch"] >= settings.patience:
                state["stop_reason"] = "validation_patience"
            elif epoch == settings.max_epochs:
                state["stop_reason"] = "max_epochs"
            self._save_epoch(state, model, optimizer, scaler)
            write_history(history_path, state["history"])
            if validation_interval:
                write_history(batch_history_path, state["batch_history"])
            write_json(validation_path, best)
            print(
                f"epoch={epoch:03d} loss={train_loss:.4f} val_loss={diagnostic['triplet_loss']:.4f} "
                f"val_1shot={current['one_shot_accuracy']:.2%} best={best['one_shot_accuracy']:.2%} "
                f"active={diagnostic['active_triplet_fraction']:.2%} "
                f"train_probe_active={probe_diagnostic['active_triplet_fraction']:.2%} "
                f"mined={matched_count}/{requested_count} seconds={epoch_seconds:.1f}",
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
        if "best_batch" in best:
            metrics["best_batch"] = best["best_batch"]
        metrics["validation_one_shot_accuracy"] = best["one_shot_accuracy"]
        metrics["completed_epochs"] = len(state["history"])
        metrics["stop_reason"] = state["stop_reason"]
        metrics["training_seconds"] = sum(row["seconds"] for row in state["history"])
        metrics["decision_seconds"] = decision_seconds
        metrics["evaluation_device"] = str(self.device)
        if config.training.sampling != "fixed_random":
            metrics["sampling"] = config.training.sampling
        predictions = {"distance_metric": DISTANCE_METRIC, "trials": trials[DISTANCE_METRIC]}
        write_json(config.run_dir / "predictions.json", predictions)
        write_json(config.run_dir / "metrics.json", metrics)
        return metrics
