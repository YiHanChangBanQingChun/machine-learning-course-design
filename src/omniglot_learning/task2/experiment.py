"""组织任务 2 的图像对训练、验证集选模和最近邻测试。"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from ..common.batches import BatchedTrainingPairs
from ..common.config import TrainingConfig
from ..common.data import Corpus, build_episodes, load_data
from ..common.nearest_neighbor import DISTANCE_METRICS, evaluate_nearest_neighbors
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
from .config import ContrastiveConfig
from .mining import mine_semi_hard_negative_pairs
from .model import ContrastiveSiamese, contrastive_loss


def train_epoch(
    model: ContrastiveSiamese,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.SGD,
    device: torch.device,
    margin: float,
    scaler: torch.amp.GradScaler | None,
    after_batch: Callable[[int], None] | None = None,
) -> float:
    """完成一轮配对训练，两条分支的梯度共同更新共享编码器。

    Args:
        model (ContrastiveSiamese): 根据图像对返回欧氏距离的网络。
        loader (Iterable): 当前轮次的图像对与同类标签。
        optimizer (torch.optim.SGD): 已绑定编码器参数的 SGD 优化器。
        device (torch.device): 网络和训练批次使用的设备。
        margin (float): 异类对的欧氏距离间隔。
        scaler (GradScaler | None): CUDA 混合精度的梯度缩放器，FP32 训练时为 None。
        after_batch (Callable | None): 完成一个批次后的回调，参数为轮内批次编号。

    Returns:
        float: 按图像对数量加权的平均对比损失。
    """
    model.train()
    loss_sum = torch.zeros((), device=device)
    pair_count = 0
    for batch_index, (x_1, x_2, y) in enumerate(loader, start=1):
        x_1 = x_1.to(device)
        x_2 = x_2.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            # 编码器可以用 FP16，模型内部会将嵌入转回 FP32 后再算距离。
            distances = model(x_1, x_2)
        loss = contrastive_loss(distances, y, margin)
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
        if after_batch is not None:
            after_batch(batch_index)
    mean_loss = loss_sum.item() / pair_count
    return mean_loss


@torch.inference_mode()
def evaluate_pair_loss(
    model: ContrastiveSiamese,
    pairs: PairDataset,
    settings: TrainingConfig,
    device: torch.device,
    margin: float,
) -> float:
    """每张图编码一次，计算固定验证或测试图像对的平均对比损失。

    成对损失用于监测同类与异类对的拟合情况。单样本识别按查询与候选之间的
    最近邻判定，选模依据是固定验证查询的识别准确率。

    Args:
        model (ContrastiveSiamese): 处于评估模式的共享编码器。
        pairs (PairDataset): 固定的原始评估图像对。
        settings (TrainingConfig): 提供图像编码和距离计算的批大小。
        device (torch.device): 网络所在的设备。
        margin (float): 训练使用的异类距离间隔。

    Returns:
        float: 固定图像对上的平均对比损失。
    """
    if pairs.affine_copies:
        raise ValueError("成对评估只使用原始预处理图像")
    image_indices = set()
    for pair in pairs.pair_records:
        image_indices.add(pair.image_index_1)
        image_indices.add(pair.image_index_2)
    unique_indices = sorted(image_indices)
    index_to_row = {}
    for row, image_index in enumerate(unique_indices):
        index_to_row[image_index] = row

    batch_size = settings.batch_size
    embedding_batches = []
    for start in range(0, len(unique_indices), batch_size):
        indices = unique_indices[start:start + batch_size]
        images = pairs.corpus.images[indices].to(device)
        embedding_batches.append(model.encode(images))
    embeddings = torch.cat(embedding_batches, dim=0)
    distance_batches = []
    for start in range(0, len(pairs), batch_size):
        first_rows = []
        second_rows = []
        for pair in pairs.pair_records[start:start + batch_size]:
            first_rows.append(index_to_row[pair.image_index_1])
            second_rows.append(index_to_row[pair.image_index_2])
        difference = embeddings[first_rows] - embeddings[second_rows]
        distances = torch.linalg.vector_norm(difference, ord=2, dim=-1)
        distance_batches.append(distances.cpu())
    all_distances = torch.cat(distance_batches, dim=0)
    mean_loss = contrastive_loss(all_distances, pairs.labels, margin).item()
    return mean_loss


# 挖掘编码只做前向，批大小可以小于训练批，降低 4 GB 显存上的峰值占用。
MINING_ENCODE_BATCH_SIZE = 32


@torch.inference_mode()
def encode_image_indices(
    model: ContrastiveSiamese, corpus: Corpus, image_indices: list[int], batch_size: int, device: torch.device,
) -> torch.Tensor:
    """按传入的图像索引顺序缓存嵌入，调用方先切换到评估模式。

    缓存用于筛选负例候选。实际训练会重新编码所选图像并反向传播。
    全程使用推理模式，避免为每个批次保留激活图；每批编码后立即回传 CPU。

    Args:
        model (ContrastiveSiamese): 已处于评估模式的共享编码器。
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


def checkpoint_signature(config: ContrastiveConfig, description: dict) -> dict:
    """记录会影响权重或选模的设置，供续训、评估和跨设备核验。

    Args:
        config (ContrastiveConfig): 包含间隔、精度和训练预算的任务 2 配置。
        description (dict): 包含预处理后数据指纹的划分摘要。

    Returns:
        dict: 用于核对训练、续训和测试是否使用同一实验设置的签名。
    """
    signature = {
        "task": "contrastive",
        "protocol_version": 1,
        "data_sha256": description["sha256"],
        "seed": config.seed,
        "architecture": config.architecture,
        "embedding_dim": config.embedding_dim,
        "margin": config.margin,
        "amp": config.amp,
        "training": asdict(config.training),
    }
    # 旧检查点的签名保持一致，新采样模式必须使用同模式的检查点。
    if config.train_cross_drawer_negatives:
        signature["train_cross_drawer_negatives"] = True
    if config.matched_train_pairs:
        signature["matched_train_pairs"] = True
    if config.batched_pairs:
        signature["training_pair_batching"] = "batched_affine_v1"
    if config.training.affine_copies:
        signature["affine_geometry"] = "native_105_translation"
    if config.validation_interval_batches:
        signature["validation_interval_batches"] = config.validation_interval_batches
    if config.pair_sampling != "fixed":
        signature["pair_sampling"] = config.pair_sampling
    if config.pair_mining != "none":
        signature["pair_mining"] = config.pair_mining
        signature["mining_warmup_epochs"] = config.mining_warmup_epochs
        signature["mining_fraction"] = config.mining_fraction
        if config.mining_stop_epoch:
            signature["mining_stop_epoch"] = config.mining_stop_epoch
    return signature


def pair_sampling_seed(config: ContrastiveConfig, epoch: int) -> int:
    """返回该轮训练配对池使用的随机种子。

    Args:
        config (ContrastiveConfig): 包含采样模式与运行种子的任务 2 配置。
        epoch (int): 即将开始的训练轮次，从 1 开始。

    Returns:
        int: 固定模式始终返回运行种子；逐轮重采样为每轮派生独立种子。
    """
    if config.pair_sampling == "fixed":
        sampling_seed = config.seed
    else:
        sampling_seed = config.seed + 2000 * epoch
    return sampling_seed


def select_validation_result(results: dict[str, dict], epoch: int, margin: float, pair_loss: float) -> dict:
    """在本轮验证查询上选准确率最高的距离，同分时选欧氏距离。

    Args:
        results (dict[str, dict]): 在同一组验证查询上按距离名称索引的评测结果。
        epoch (int): 从 1 开始计数的当前轮次。
        margin (float): 本次训练的欧氏距离间隔。
        pair_loss (float): 固定验证图像对的平均对比损失。

    Returns:
        dict: 所选距离、验证正确数、当前轮次及两种距离的完整验证指标。
    """
    selected_metric = DISTANCE_METRICS[0]
    for metric in DISTANCE_METRICS[1:]:
        if results[metric]["correct"] > results[selected_metric]["correct"]:
            selected_metric = metric
    selected = results[selected_metric]
    summary = {
        "margin": margin,
        "best_epoch": epoch,
        "distance_metric": selected_metric,
        "one_shot_accuracy": selected["one_shot_accuracy"],
        "correct": selected["correct"],
        "trial_count": selected["trial_count"],
        "pair_contrastive_loss": pair_loss,
        "metrics_by_distance": results,
    }
    return summary


class ContrastiveExperiment:
    """运行一组间隔和输入尺寸固定的任务 2 实验。"""

    def __init__(self, config: ContrastiveConfig) -> None:
        """绑定实验配置及设备，并使用独立运行目录保存检查点。

        Args:
            config (ContrastiveConfig): 指定数据、设备和运行目录的任务 2 配置。

        Raises:
            RuntimeError: 明确配置的加速设备不可用。
        """
        self.config = config
        torch.set_num_threads(config.threads)
        self.device = select_device(config.device)
        self.checkpoint_path = config.run_dir / "checkpoint.pt"

    def inspect(self) -> dict:
        """检查图像划分、配对预算、嵌入和固定查询数。

        Returns:
            dict: 图像尺寸、划分统计、基础与有效配对数和固定验证／测试查询数。
        """
        config = self.config
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        result = describe_data(corpus, (train, validation, test))
        result["architecture"] = config.architecture
        result["embedding_dim"] = config.embedding_dim
        result["margin"] = config.margin
        result["validation_distance_metrics"] = DISTANCE_METRICS
        result["amp"] = config.amp
        result["run_dir"] = str(config.run_dir)
        result["train_pairs"] = config.training.train_pairs
        result["train_cross_drawer_negatives"] = config.train_cross_drawer_negatives
        if config.matched_train_pairs:
            result["matched_train_pairs"] = True
        if config.batched_pairs:
            result["batched_pairs"] = True
        if config.validation_interval_batches:
            result["validation_interval_batches"] = config.validation_interval_batches
        if config.pair_sampling != "fixed":
            result["pair_sampling"] = config.pair_sampling
        if config.pair_mining != "none":
            result["pair_mining"] = config.pair_mining
            result["mining_warmup_epochs"] = config.mining_warmup_epochs
            result["mining_fraction"] = config.mining_fraction
            if config.mining_stop_epoch:
                result["mining_stop_epoch"] = config.mining_stop_epoch
        result["affine_copies"] = config.training.affine_copies
        result["effective_train_pairs"] = config.training.train_pairs * (1 + config.training.affine_copies)
        validation_episodes = build_episodes(validation, 16, config.seed + 2)
        test_episodes = build_episodes(test, 20, config.seed)
        result["validation_trials"] = sum(len(episode.query_indices) for episode in validation_episodes)
        result["test_trials"] = sum(len(episode.query_indices) for episode in test_episodes)
        return result

    def _read_checkpoint(self, signature: dict) -> dict:
        """读取最近轮次和验证最优权重，核对任务、配置及数据指纹。

        Args:
            signature (dict): 从当前配置和数据重新生成的预期签名。

        Returns:
            dict: 含最近轮次、优化器状态和验证最优权重的检查点。

        Raises:
            FileNotFoundError: 运行目录缺少检查点。
            ValueError: 已保存的签名与当前实验不一致。
        """
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"找不到任务 2 检查点，请先训练：{self.checkpoint_path}")
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("任务 2 配置或数据与检查点不一致，请核对尺寸、间隔和训练配置")
        return state

    def train(self, resume: bool = False) -> None:
        """使用训练图像对拟合嵌入，按验证查询选择轮次和最近邻距离。

        同一轮两种距离并列时选欧氏距离，跨轮并列时保留较早的轮次。
        每轮保存最近进度和历史，以便从中断处恢复。

        Args:
            resume (bool): 为 True 时从签名匹配的最近轮次继续。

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
        model = ContrastiveSiamese(config.embedding_dim, architecture=config.architecture).to(self.device)
        if config.batched_pairs and self.device.type == "cuda":
            model.to(memory_format=torch.channels_last)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=settings.learning_rate, momentum=settings.initial_momentum,
            weight_decay=settings.weight_decay,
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
        environment = {
            "device": str(self.device),
            "torch_version": str(torch.__version__),
            "training_precision": training_precision,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        }
        write_json(config.run_dir / "config.json", config.snapshot())
        write_json(config.run_dir / "environment.json", environment)
        write_json(config.run_dir / "split.json", description)
        if state["history"]:
            write_history(history_path, state["history"])
            write_json(validation_path, state["best_validation"])
            if validation_interval:
                write_history(batch_history_path, state["batch_history"])
        if state["stop_reason"]:
            best_epoch = state["best_validation"]["best_epoch"]
            print(f"训练已结束，最佳轮次 {best_epoch}。", flush=True)
            return

        def build_train_pairs(epoch: int) -> tuple[PairDataset, int, int]:
            """生成该轮的训练配对池；固定模式在各轮返回同一个种子。
            Args:
                epoch (int): 从 1 开始的训练轮次。
            Returns:
                tuple[PairDataset, int, int]: 配对池、挖掘尝试数和命中数。
            """
            sampling_seed = pair_sampling_seed(config, epoch)
            pairs = PairDataset(
                corpus, train, settings.train_pairs, sampling_seed, settings.affine_copies,
                cross_drawer_negatives=config.train_cross_drawer_negatives,
                matched_pairs=config.matched_train_pairs,
            )
            requested_count = 0
            matched_count = 0
            mining_active = (
                config.pair_mining != "none"
                and epoch > config.mining_warmup_epochs
                and (config.mining_stop_epoch == 0 or epoch <= config.mining_stop_epoch)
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
                model.eval()
                if self.device.type == "cuda":
                    # 批量配对缓存占着显存，编码前先释放上一轮留下的临时块。
                    torch.cuda.empty_cache()
                embeddings = encode_image_indices(
                    model, corpus, train_image_indices, MINING_ENCODE_BATCH_SIZE, self.device,
                )
                mining_seed = sampling_seed + 1
                mined_records, requested_count, matched_count = mine_semi_hard_negative_pairs(
                    train, pairs.pair_records, embeddings, image_rows, config.margin,
                    config.mining_fraction, mining_seed,
                    preserve_drawer=config.pair_mining == "matched_active",
                )
                pairs = PairDataset(
                    corpus, train, settings.train_pairs, sampling_seed, settings.affine_copies,
                    pair_records=mined_records,
                )
            return pairs, requested_count, matched_count

        # 固定模式只建一次配对池；逐轮重采样或挖掘在每轮开始前重建并刷新仿射矩阵。
        if config.pair_sampling == "fixed" and config.pair_mining == "none":
            train_pairs, mining_requested, mining_matched = build_train_pairs(1)
        else:
            train_pairs, mining_requested, mining_matched = None, 0, 0
        validation_pairs = PairDataset(corpus, validation, settings.validation_pairs, config.seed + 1)
        validation_episodes = build_episodes(validation, 16, config.seed + 2)
        effective_pairs = settings.train_pairs * (1 + settings.affine_copies)
        print(
            f"device={self.device} architecture={config.architecture} train_pairs={effective_pairs} "
            f"margin={config.margin} sampling={config.pair_sampling} precision={training_precision}",
            flush=True,
        )
        batched_pairs = None
        if config.batched_pairs and config.pair_sampling == "fixed" and config.pair_mining == "none":
            preparation_start = perf_counter()
            batched_pairs = BatchedTrainingPairs(train_pairs, self.device)
            environment["pair_batch_preparation_seconds"] = perf_counter() - preparation_start
            write_json(config.run_dir / "environment.json", environment)
        batches_per_epoch = (effective_pairs + settings.batch_size - 1) // settings.batch_size

        def record_validation(epoch: int, batch_index: int) -> dict:
            """固定验证题选检查点，同时记下两种距离的正确数和成对损失。
            Args:
                epoch (int): 从 1 开始的训练轮次。
                batch_index (int): 轮内批序号，用于定位中途验证点。
            Returns:
                dict: 本轮验证汇总与选模结果。
            """
            model.eval()
            validation_loss = evaluate_pair_loss(model, validation_pairs, settings, self.device, config.margin)
            results, _ = evaluate_nearest_neighbors(model.encode, corpus, validation_episodes, self.device)
            current = select_validation_result(results, epoch, config.margin, validation_loss)
            if validation_interval:
                cumulative_batches = (epoch - 1) * batches_per_epoch + batch_index
                current["best_batch"] = cumulative_batches
                state["batch_history"].append({
                    "epoch": epoch,
                    "batch_in_epoch": batch_index,
                    "cumulative_train_batches": cumulative_batches,
                    "validation_loss": validation_loss,
                    "validation_euclidean_accuracy": results["euclidean"]["one_shot_accuracy"],
                    "validation_manhattan_accuracy": results["manhattan"]["one_shot_accuracy"],
                })
            previous = state["best_validation"]
            # 按 one-shot 验证正确数选模。并列保留较早轮次，成对损失只用于诊断。
            if previous is None or current["correct"] > previous["correct"]:
                state["best_validation"] = current
                best_model = {}
                for name, tensor in model.state_dict().items():
                    best_model[name] = tensor.detach().cpu().clone()
                state["best_model"] = best_model
            return current

        start_epoch = len(state["history"]) + 1
        for epoch in range(start_epoch, settings.max_epochs + 1):
            start_time = perf_counter()
            learning_rate, momentum = set_schedule(optimizer, settings, epoch)
            intra_validation_seconds = 0.0
            pair_sampling_seconds = 0.0
            mining_requested = 0
            mining_matched = 0
            rebuild_pairs = (
                config.pair_sampling == "epoch_random"
                or config.pair_mining != "none"
            )
            if rebuild_pairs:
                sampling_start = perf_counter()
                epoch_pairs, mining_requested, mining_matched = build_train_pairs(epoch)
                if config.batched_pairs:
                    # 图像库只上传一次，后续轮次只替换配对索引和仿射矩阵。
                    if batched_pairs is None:
                        batched_pairs = BatchedTrainingPairs(epoch_pairs, self.device)
                    else:
                        batched_pairs.update(epoch_pairs)
                else:
                    train_pairs = epoch_pairs
                pair_sampling_seconds = perf_counter() - sampling_start

            def validate_during_epoch(batch_index: int) -> None:
                """轮末沿用原验证流程，避免最后一批重复验证。
                Args:
                    batch_index (int): 当前轮内的批序号。
                """
                nonlocal intra_validation_seconds
                if batch_index >= batches_per_epoch or batch_index % validation_interval != 0:
                    return
                validation_start = perf_counter()
                current = record_validation(epoch, batch_index)
                model.train()
                intra_validation_seconds += perf_counter() - validation_start
                print(
                    f"validation epoch={epoch:03d} batch={batch_index}/{batches_per_epoch} "
                    f"selected={current['distance_metric']} accuracy={current['one_shot_accuracy']:.2%}",
                    flush=True,
                )

            train_start = perf_counter()
            loader_seed = config.seed + 1000 + epoch
            if batched_pairs is None:
                train_loader = make_loader(train_pairs, settings, loader_seed, shuffle=True)
            else:
                train_loader = batched_pairs.batches(settings, loader_seed)
            callback = None
            if validation_interval:
                callback = validate_during_epoch
            train_loss = train_epoch(model, train_loader, optimizer, self.device, config.margin, scaler, callback)
            train_seconds = perf_counter() - train_start - intra_validation_seconds
            current = record_validation(epoch, batches_per_epoch)
            results = current["metrics_by_distance"]
            best = state["best_validation"]
            epoch_seconds = perf_counter() - start_time
            history_row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": current["pair_contrastive_loss"],
                "validation_euclidean_accuracy": results["euclidean"]["one_shot_accuracy"],
                "validation_manhattan_accuracy": results["manhattan"]["one_shot_accuracy"],
                "learning_rate": learning_rate,
                "momentum": momentum,
                "seconds": epoch_seconds,
                "train_seconds": train_seconds,
                "pair_sampling_seconds": pair_sampling_seconds,
            }
            if config.pair_mining != "none":
                history_row["mining_requested"] = mining_requested
                history_row["mining_matched"] = mining_matched
            state["history"].append(history_row)
            if epoch - best["best_epoch"] >= settings.patience:
                state["stop_reason"] = "validation_patience"
            elif epoch == settings.max_epochs:
                state["stop_reason"] = "max_epochs"
            state["model"] = model.state_dict()
            state["optimizer"] = optimizer.state_dict()
            if scaler is not None:
                state["grad_scaler"] = scaler.state_dict()
            temporary_path = self.checkpoint_path.with_suffix(".pt.tmp")
            # 先写完整的检查点，再发布可由检查点重建的学习曲线与验证摘要。
            torch.save(state, temporary_path)
            temporary_path.replace(self.checkpoint_path)
            write_history(history_path, state["history"])
            if validation_interval:
                write_history(batch_history_path, state["batch_history"])
            write_json(validation_path, best)
            print(
                f"epoch={epoch:03d} loss={train_loss:.4f} val_loss={current['pair_contrastive_loss']:.4f} "
                f"val_L2={history_row['validation_euclidean_accuracy']:.2%} "
                f"val_L1={history_row['validation_manhattan_accuracy']:.2%} "
                f"best={best['one_shot_accuracy']:.2%} seconds={epoch_seconds:.1f}",
                flush=True,
            )
            if state["stop_reason"]:
                break

    def evaluate(self, *, distance: str | None = None, output_dir: Path | None = None) -> dict:
        """以验证最优权重执行独立测试，保存指标与逐查询距离。

        Args:
            distance (str | None): 复评用的固定距离。默认使用验证选出的距离。
            output_dir (Path | None): 固定距离复评结果的独立目录。

        Returns:
            dict: 含 400 次 20-way 判定、成对损失及训练记录的测试摘要。

        Raises:
            RuntimeError: 训练尚未达到停止条件。
        """
        config = self.config
        if distance is not None:
            if distance not in DISTANCE_METRICS or output_dir is None:
                raise ValueError("固定距离复评需要合法距离和独立输出目录")
            output_dir = output_dir.resolve()
            if output_dir == config.run_dir.resolve() or (output_dir / "config.json").exists():
                raise ValueError("固定距离复评请使用独立目录")
        elif output_dir is not None:
            raise ValueError("使用独立输出目录时需要指定复评距离")
        else:
            output_dir = config.run_dir
        settings = config.training
        corpus, train, validation, test = load_data(config.data_dir, config.image_size)
        description = describe_data(corpus, (train, validation, test))
        signature = checkpoint_signature(config, description)
        state = self._read_checkpoint(signature)
        if not state["stop_reason"]:
            raise RuntimeError("训练尚未结束，请先完成训练再测试")
        model = ContrastiveSiamese(config.embedding_dim, architecture=config.architecture).to(self.device)
        model.load_state_dict(state["best_model"])
        model.eval()
        best = state["best_validation"]
        validation_distance = best["distance_metric"]
        distance_metric = validation_distance
        if distance is not None:
            distance_metric = distance

        test_episodes = build_episodes(test, 20, config.seed)
        start_time = perf_counter()
        results, trials = evaluate_nearest_neighbors(
            model.encode, corpus, test_episodes, self.device, (distance_metric,), keep_trials=True,
        )
        decision_seconds = perf_counter() - start_time
        test_pairs = PairDataset(corpus, test, settings.test_pairs, config.seed + 3)
        pair_loss = evaluate_pair_loss(model, test_pairs, settings, self.device, config.margin)

        metrics = results[distance_metric]
        metrics["architecture"] = config.architecture
        metrics["embedding_dim"] = config.embedding_dim
        metrics["margin"] = config.margin
        metrics["distance_metric"] = distance_metric
        if distance is not None:
            metrics["validation_selected_distance"] = validation_distance
        metrics["decision_seconds"] = decision_seconds
        metrics["test_pair_contrastive_loss"] = pair_loss
        metrics["test_pairs"] = len(test_pairs)
        metrics["best_epoch"] = best["best_epoch"]
        if "best_batch" in best:
            metrics["best_batch"] = best["best_batch"]
        if config.pair_sampling != "fixed":
            metrics["pair_sampling"] = config.pair_sampling
        if config.pair_mining != "none":
            metrics["pair_mining"] = config.pair_mining
        metrics["validation_one_shot_accuracy"] = best["one_shot_accuracy"]
        metrics["completed_epochs"] = len(state["history"])
        metrics["stop_reason"] = state["stop_reason"]
        metrics["training_seconds"] = sum(row["seconds"] for row in state["history"])
        metrics["evaluation_device"] = str(self.device)
        predictions = {"distance_metric": distance_metric, "trials": trials[distance_metric]}
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "predictions.json", predictions)
        write_json(output_dir / "metrics.json", metrics)
        return metrics
