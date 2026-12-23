"""用已有检查点展示真实预测、损失和一次反向传播。"""

from functools import lru_cache
from pathlib import Path
import random
from threading import Lock

import torch
from torch import nn
from torch.nn import functional as F

from omniglot_learning.common.augmentation import distort_image
from omniglot_learning.common.data import Episode, Split, WAYS
from omniglot_learning.common.nearest_neighbor import candidate_distances
from omniglot_learning.common.pairs import _sample_pairs
from omniglot_learning.experiment.data import augment
from omniglot_learning.experiment.evaluation import EpisodeEvaluator
from omniglot_learning.experiment.model import SpatialEncoder
from omniglot_learning.task1.model import KochSiamese
from omniglot_learning.task2.model import ContrastiveSiamese, contrastive_loss
from omniglot_learning.task3.data import sample_triplets
from omniglot_learning.task3.mining import mine_semi_hard_negatives
from omniglot_learning.task3.model import TripletNetwork, triplet_losses, triplet_squared_distances
from omniglot_learning.task4.data import build_class_names
from omniglot_learning.task4.model import OmniglotClassifier
from omniglot_learning.task_t.model import VisionTransformerBackbone
from omniglot_learning.task_t.training import TranslatedTrainingDataset

from .catalog import TASKS, Run, discover_runs
from .samples import Samples, image_details
from .trace import Capture, gradient_stat, step


CLOSED_TASKS = {"task4-closed", "task-t"}
PAIR_TASKS = {"task1", "task2"}


class Laboratory:
    """复用已加载的 CPU 模型，在本进程按请求串行捕获真实层输出。"""

    def __init__(self, dataset: Path, archives: Path) -> None:
        """登记数据根目录与本地归档，延迟加载样本和模型。
        Args:
            dataset (Path): omniglot-py 数据根目录。
            archives (Path): 实验归档根目录。
        """
        self.dataset = dataset
        self.runs = discover_runs(archives)
        self._samples = None
        self.lock = Lock()

    @property
    def samples(self) -> Samples:
        """首次预测时才索引磁盘上的数据。
        Returns:
            Samples: 按需读图的样本索引。
        """
        if self._samples is None:
            self._samples = Samples(self.dataset)
        return self._samples

    def catalog(self) -> dict:
        """汇集任务、归档与可选字母表。
        Returns:
            dict: 目录页所需的任务清单、字母表、字形预览和数据状态。
        """
        tasks = []
        for key, (title, protocol, description) in TASKS.items():
            runs = []
            for run in self.runs.values():
                if run.task == key:
                    runs.append(run.metadata())
            runs.sort(key=lambda run: (not run["preferred"], run["label"]))
            task_entry = {
                "id": key,
                "title": title,
                "protocol": protocol,
                "description": description,
                "runs": runs,
            }
            tasks.append(task_entry)
        alphabets = {"one-shot": [], "closed-set": []}
        glyphs = []
        problem = None
        try:
            samples = self.samples
            alphabets["one-shot"] = sorted({run["alphabet"] for run in samples.runs})
            alphabets["closed-set"] = samples.alphabets
            glyphs = [run["query_paths"][0] for run in samples.runs[::4]]
        except (OSError, ValueError) as error:
            problem = f"找不到完整的 Omniglot 数据：{error}"
        result = {
            "tasks": tasks,
            "alphabets": alphabets,
            "glyphs": glyphs,
            "dataProblem": problem,
        }
        return result

    @lru_cache(maxsize=2)
    def _model(self, identifier: str):
        """读取最优权重，检查分类词表，避免加载未经训练的替代网络。
        Args:
            identifier (str): 归档目录的相对路径标识。
        Returns:
            tuple: 已加载权重的模型与闭集类别名称元组。
        """
        archive = self.runs[identifier]
        config = archive.config
        try:
            state = torch.load(archive.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as error:
            if "mmap" not in str(error):
                raise
            state = torch.load(archive.checkpoint, map_location="cpu", weights_only=True)

        classes = ()
        if archive.task == "experiment":
            model = SpatialEncoder(
                config["classes"],
                config["width"],
                config.get("local_weight", 0.0),
                archive.image_size,
                config.get("learned_relation", False),
            )
            model.load_state_dict(state["model"])
        else:
            architecture = config["architecture"]
            embedding_dim = config.get("embedding_dim", 128)
            if archive.task == "task1":
                model = KochSiamese(architecture)
            elif archive.task == "task2":
                model = ContrastiveSiamese(embedding_dim, architecture=architecture)
            elif archive.task == "task3":
                model = TripletNetwork(embedding_dim, architecture=architecture)
            else:
                if archive.task in CLOSED_TASKS:
                    split = self.samples.closed_train
                else:
                    split = self.samples.train
                classes = build_class_names(split)
                saved_classes = state.get("signature", {}).get("class_names")
                if saved_classes is not None and tuple(saved_classes) != classes:
                    raise ValueError("检查点类别顺序与当前数据不一致")
                if archive.task == "task-t":
                    backbone = VisionTransformerBackbone(architecture)
                else:
                    backbone = None
                model = OmniglotClassifier(
                    len(classes),
                    embedding_dim,
                    architecture=architecture,
                    backbone=backbone,
                )
            weights = state.get("best_model")
            if not weights:
                raise ValueError("这次运行还没有可用的最佳验证权重")
            model.load_state_dict(weights)
        model.eval()
        return model, classes

    def calculate(self, identifier, seed, alphabet, backward=False, margin=None, augment_demo=False) -> dict:
        """挑选可复现的题图，运行所属实验的预测与可选梯度教学。
        Args:
            identifier (str): 归档目录的相对路径标识。
            seed (int): 题目与演示样本的随机种子。
            alphabet (str | None): 限定的字母表目录名。
            backward (bool): 是否附加一次梯度与参数更新演示。
            margin (float | None): 预览用的间隔覆盖值。
            augment_demo (bool): 是否在反向传播演示中展示训练增强。
        Returns:
            dict: 前向预测节点、可选训练节点及归档摘要。
        """
        if identifier not in self.runs:
            raise ValueError("请选择一个可用的检查点")
        if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
            raise ValueError("种子需要在 0 到 2147483647 之间")
        if type(backward) is not bool or type(augment_demo) is not bool:
            raise ValueError("演示开关应为布尔值")
        archive = self.runs[identifier]
        if margin is not None:
            limit = {"task2": 2, "task3": 4}.get(archive.task, 0)
            if type(margin) not in {int, float} or not 0 < margin < limit:
                raise ValueError("所选任务的预览间隔超出有效范围")
        if archive.task in CLOSED_TASKS:
            protocol = "closed-set"
        else:
            protocol = "one-shot"
        with self.lock:
            model, classes = self._model(identifier)
            if protocol == "closed-set":
                allowed = self.samples.alphabets
            else:
                allowed = {run["alphabet"] for run in self.samples.runs}
            if alphabet and alphabet not in allowed:
                raise ValueError("该字母表不在当前测试协议中")
            question = self.samples.choose(protocol, random.Random(seed), alphabet)
            result = self._predict(archive, model, classes, question)
            if backward:
                result["training"] = self._backward(archive, model, classes, seed, margin, augment_demo)
        result["seed"] = seed
        result["archive"] = archive.metadata()
        return result

    @torch.inference_mode()
    def _predict(self, archive: Run, model, classes, question) -> dict:
        """复用对应模型的推理规则，并记录真正执行过的算子。
        Args:
            archive (Run): 当前演示归档。
            model (nn.Module): 已加载检查点的模型。
            classes (tuple[str, ...]): 闭集类别名称。
            question (dict): 查询图、候选图与正确候选位置。
        Returns:
            dict: 排序结果和逐层前向节点。
        """
        task = archive.task
        paths = [question["query"], *question["supports"]]
        images = self.samples.batch(paths, archive.image_size, task == "experiment")
        query = image_details(paths[0])
        supports = [image_details(path) for path in paths[1:]]
        target = question["target"]
        if target is None:
            displayed_rows = (0,)
        else:
            displayed_rows = (0, target + 1)
        pixel_step = step(
            "像素输入",
            "将灰度图反相为亮笔画，并缩放到检查点输入尺寸。空间扩展还会裁剪墨迹边界并居中。",
            images,
            rows=displayed_rows,
            formula="x = (255 − 灰度值) / 255",
        )
        prefix = [pixel_step]
        suffix = []
        lower_is_better = False
        if task == "experiment":
            scores, encoder_steps, matching_steps = self._spatial_scores(
                archive, model, images, supports, query, target,
            )
            suffix.extend(matching_steps)
            label = "融合相似度"
        else:
            with Capture(model, displayed_rows) as capture:
                if task in CLOSED_TASKS:
                    logits = model(images)
                    probabilities = F.softmax(logits, dim=-1)
                    scores = probabilities[0]
                    target = classes.index(query["className"])
                    label = "Softmax 概率"
                    softmax_step = step(
                        "Softmax 与类别判定",
                        "对整个闭集词表归一化，选出概率最大的字符类别。",
                        probabilities,
                        formula="pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)",
                        map_labels=("词表前 128 类 · Softmax",),
                    )
                    suffix.append(softmax_step)
                elif task == "task1":
                    embeddings = model.backbone(images)
                    difference = (embeddings[0:1] - embeddings[1:]).abs()
                    difference_step = step(
                        "逐坐标绝对差",
                        "用查询嵌入与 20 张候选分别做差并取绝对值。窗口展示正确候选的一行。",
                        difference,
                        rows=(target,),
                        formula="δⱼ = |h_qⱼ − h_cⱼ|",
                        map_labels=("真实同类候选的绝对差",),
                    )
                    capture.steps.append(difference_step)
                    logits = model.score_embeddings(embeddings[0:1], embeddings[1:])
                    scores = logits.sigmoid()
                    label = "同类分数"
                    sigmoid_step = step(
                        "Sigmoid 与候选排序",
                        "把每个候选的 logit 映射到 0–1，然后选最大者。每对独立打分，20 个数无需加总为 1。",
                        scores.unsqueeze(0),
                        formula="p = σ(s)",
                        map_labels=("20 个候选 · 同类分数",),
                    )
                    suffix.append(sigmoid_step)
                else:
                    embeddings = model.encode(images)
                    embedding_step = step(
                        "单位长度嵌入",
                        "逐图对特征做 L2 归一化。",
                        embeddings,
                        rows=displayed_rows,
                        formula="z = h / max(‖h‖₂, ε)",
                    )
                    capture.steps.append(embedding_step)
                    if task == "task2":
                        metric = archive.distance
                    else:
                        metric = "euclidean"
                    scores = candidate_distances(embeddings[:1], embeddings[1:], metric)[0]
                    lower_is_better = True
                    distance_labels = {
                        "euclidean": "欧氏距离 L2",
                        "manhattan": "曼哈顿距离 L1",
                    }
                    label = distance_labels[metric]
                    if metric == "euclidean":
                        formula = "d = ‖z_q − z_c‖₂"
                    else:
                        formula = "d = Σⱼ |z_qⱼ − z_cⱼ|"
                    distance_step = step(
                        "距离与最近邻",
                        f"用{label}比较全部候选，选择距离最小的一张。",
                        scores.unsqueeze(0),
                        formula=formula,
                        map_labels=("20 个候选 · 距离",),
                    )
                    suffix.append(distance_step)
            encoder_steps = capture.steps

        order = scores.argsort(descending=not lower_is_better, stable=True).tolist()
        if supports:
            names = [item["className"] for item in supports]
            displayed = order
        else:
            names = classes
            displayed = order[:8]
        rankings = []
        for rank, index in enumerate(displayed, start=1):
            if supports:
                support_image = supports[index]
            else:
                support_image = None
            ranking = {
                "rank": rank,
                "index": index,
                "className": names[index],
                "value": float(scores[index]),
                "correct": index == target,
                "image": support_image,
            }
            rankings.append(ranking)
        if supports:
            forward_labels = ["查询图", "真实同类候选"]
        else:
            forward_labels = ["查询图"]
        result = {
            "query": query,
            "supports": supports,
            "target": target,
            "targetName": names[target],
            "prediction": rankings[0],
            "rankings": rankings,
            "scoreLabel": label,
            "lowerIsBetter": lower_is_better,
            "run": question["run"],
            "forward": prefix + encoder_steps + suffix,
            "forwardLabels": forward_labels,
        }
        return result

    def _spatial_scores(self, archive, model, images, supports, query, target) -> tuple:
        """沿用扩展实验的视图编码与局部打分函数。
        Args:
            archive (Run): 当前演示归档。
            model (SpatialEncoder): 空间扩展模型。
            images (torch.Tensor): 批量图像输入。
            supports (list[dict]): 候选图详细信息。
            query (dict): 查询图详细信息。
            target (int): 真实同类候选位置。
        Returns:
            tuple: 融合后的分数、编码器步骤和匹配步骤。
        """
        classes = tuple(item["character"] for item in supports)
        episode = Episode(
            "demo",
            query["alphabet"],
            int(query["drawer"]),
            int(supports[0]["drawer"]),
            (query["character"],),
            classes,
            (0,),
            tuple(range(1, 21)),
            (target,),
        )
        evaluator = EpisodeEvaluator([episode])
        views = archive.metrics.get("views", "single")
        if views.startswith("quarter"):
            turns = range(4)
        else:
            turns = range(1)
        three_views = views in {"three", "quarter-three"}
        with Capture(model, (0, target + 1)) as capture:
            embeddings, patches = evaluator._encode_images(model, images, 0, three_views)
        matrices = [evaluator._score_episodes(model, embeddings, patches, images.device)[0, 0]]
        for turn in list(turns)[1:]:
            features = evaluator._encode_images(model, images, turn, three_views)
            matrices.append(evaluator._score_episodes(model, *features, images.device)[0, 0])
        view_scores = torch.stack(matrices)
        scores = view_scores.mean(dim=0)
        rows = (0, target + 1)
        global_step = step(
            "单位长度的全局特征",
            "对每张图的全局特征向量做 L2 归一化。三视图模式在当前方向先合并原图和两次小角度转动的特征。",
            embeddings,
            rows=rows,
            formula="z = h / max(‖h‖₂, ε)",
        )
        matching = [global_step]
        if patches is not None:
            local_query = patches[evaluator.queries]
            local_support = patches[evaluator.supports]
        else:
            local_query = None
            local_support = None
        global_scores, local_scores = model.similarity_terms(
            embeddings[evaluator.queries],
            embeddings[evaluator.supports],
            local_query,
            local_support,
        )
        cosine_step = step(
            "全局余弦相似度",
            "用查询单位向量与每张候选图的单位向量做点积，得到首个方向的全局分数。",
            global_scores,
            formula="s_global = z_q · z_c",
        )
        matching.append(cosine_step)
        if local_scores is not None:
            note = "从两张图的单位局部向量计算两两相似度并减去位置代价，再从两个方向各取最佳对应并求均值。"
            if model.relation is not None:
                note += "此归档再加上学习得到的对称关系修正项。"
            local_step = step(
                "局部笔画匹配",
                note,
                local_scores,
                values={"同类候选的局部分数": float(local_scores[0, 0, target])},
            )
            matching.append(local_step)
        final = step(
            "融合分数与视图汇总",
            f"视图方案为 {views}。每行是一个方向对 20 张候选的融合分数，再沿方向平均后排序。",
            view_scores.unsqueeze(0),
            formula="s = (1 − λ)·全局余弦 + λ·局部匹配",
            values={"局部权重 λ": archive.config.get("local_weight", 0.0), "方向数": len(matrices)},
        )
        matching.append(final)
        return scores, capture.steps, matching

    def _backward(self, archive, model, classes, seed, margin, augment_demo) -> dict:
        """以训练划分样本构图，计算参数与输入梯度，不执行参数更新。
        Args:
            archive (Run): 当前演示归档。
            model (nn.Module): 已加载检查点的模型。
            classes (tuple[str, ...]): 闭集类别名称。
            seed (int): 训练样本采样的随机种子。
            margin (float | None): 预览用的间隔覆盖值。
            augment_demo (bool): 是否展示训练增强前后的输入。
        Returns:
            dict: 损失、梯度统计、更新预览及训练样本说明。
        """
        task = archive.task
        if task in PAIR_TASKS:
            paths, context = self._pair_sample(archive, seed)
        elif task == "task3":
            paths, context = self._triplet_sample(archive, model, seed, margin)
        elif task == "experiment":
            query_count = archive.config.get("queries", 3)
            paths, label_ids, class_count = self.samples.training_episode(query_count, seed)
            context = {"queryCount": query_count, "labelIds": label_ids, "classCount": class_count}
        else:
            if task in CLOSED_TASKS:
                split = self.samples.closed_train
            else:
                split = self.samples.train
            paths = [self.samples.sample_class(split, random.Random(seed))]
            context = {"target": classes.index(image_details(paths[0])["className"])}

        images = self.samples.batch(paths, archive.image_size, task == "experiment")
        nodes = []
        if augment_demo:
            original = images
            images = self._augmented(archive, images, seed, context)
            preview = torch.stack((original[0], images[0]))
            augmentation_step = step(
                "训练样本增强",
                "两张图是同一训练样本增强前后的模型输入。此设置仅影响反向传播演示。",
                preview,
                rows=(0, 1),
                values=context.get("augmentation"),
                map_labels=("增强前", "增强后"),
            )
            nodes.append(augmentation_step)
        inputs = images.requires_grad_()
        activations = []
        early_layer = next((layer for layer in model.modules() if isinstance(layer, nn.Conv2d)), None)
        if early_layer is None:
            early_layer = next(layer for layer in model.modules() if isinstance(layer, nn.Linear))
        late_layer = next(
            (layer for layer in reversed(list(model.modules())) if isinstance(layer, nn.Linear)),
            early_layer,
        )
        observed = [("输入投影", early_layer)]
        if late_layer is not early_layer:
            observed.append(("末端线性层", late_layer))
        hooks = []
        for label, layer in observed:
            def capture(module, arguments, output, name=label):
                # 共享层可能为正对与负对分别调用，保留每次执行。
                activations.append((name, output))
            hooks.append(layer.register_forward_hook(capture))
        try:
            loss, loss_node = self._loss(archive, model, inputs, context, margin)
        finally:
            for hook in hooks:
                hook.remove()
        nodes.append(loss_node)

        named_weights = [(name, value) for name, value in model.named_parameters() if name.endswith("weight")]
        weight_count = len(named_weights)
        selected_indices = sorted({0, weight_count // 3, 2 * weight_count // 3, weight_count - 1})
        selected_parameters = [named_weights[index] for index in selected_indices]
        selected_count = len(selected_parameters)
        differentiated = (inputs, *(value for _, value in selected_parameters), *(value for _, value in activations))
        gradients = torch.autograd.grad(loss, differentiated, allow_unused=True)
        gradient_rows = []
        for (name, parameter), gradient in zip(selected_parameters, gradients[1:selected_count + 1], strict=True):
            if gradient is not None:
                gradient_rows.append(gradient_stat(name, parameter, gradient))
        shown_layers = set()
        pairs = list(zip(activations, gradients[selected_count + 1:], strict=True))
        for (name, _), gradient in reversed(pairs):
            if gradient is not None and name not in shown_layers:
                shown_layers.add(name)
                activation_step = step(
                    f"梯度 · {name}",
                    "反向传播到这层的输出。共享层被多次调用时展示最后一次调用的梯度。",
                    gradient,
                    formula="∂L/∂h = Jᵀ · ∂L/∂z",
                    gradient=True,
                )
                nodes.append(activation_step)
        annotation = "显示训练批次第一张图的输入梯度。正负值代表增加像素会使损失增大或减小的局部方向。"
        gradient_node = step("梯度 · 输入像素", annotation, gradients[0], formula="∂L/∂x = 逐层应用链式法则", gradient=True)
        nodes.append(gradient_node)
        update_node = step(
            "查看一次参数更新",
            "选取各层绝对梯度最大的一个权重。学习率可调，下面只预览 SGD 单步，省略训练配置里的动量、衰减与优化器状态。",
            formula="wₙₑw = w − η · ∂L/∂w",
        )
        nodes.append(update_node)
        optimizer_config = archive.config.get("optimizer", {})
        training_config = archive.config.get("training", {})
        learning_rate = optimizer_config.get(
            "learning_rate", training_config.get("learning_rate", archive.config.get("lr", 0.01)),
        )
        visible_paths = paths[:4]
        if task == "experiment":
            visible_paths = [paths[0], paths[1], paths[context["queryCount"] + 1]]
            roles = ["同类支持图", "查询图", "异类支持图"]
        elif task in PAIR_TASKS:
            roles = ["正对 A", "正对 B", "负对 A", "负对 B"]
        elif task == "task3":
            roles = ["锚点", "正例", "负例"]
        else:
            roles = ["训练图"]
        result = {
            "steps": nodes,
            "loss": float(loss.detach()),
            "gradients": gradient_rows,
            "learningRate": learning_rate,
            "samples": [image_details(path) for path in visible_paths],
            "roles": roles,
            "mining": context.get("mining"),
        }
        return result

    def _pair_sample(self, archive, seed) -> tuple[list[str], dict]:
        """沿用原实验的训练配对规则，分别取一正一负。
        Args:
            archive (Run): 当前演示归档。
            seed (int): 配对采样的随机种子。
        Returns:
            tuple[list[str], dict]: 四个图像路径及空的采样上下文。
        """
        cross = archive.config.get("train_cross_drawer_negatives", False)
        records = _sample_pairs(self.samples.train, 2, seed, cross_drawer_negatives=cross)
        ordered = sorted(records, key=lambda record: -record.label)
        paths = []
        for record in ordered:
            paths.extend([
                self.samples.paths[record.image_index_1],
                self.samples.paths[record.image_index_2],
            ])
        return paths, {}

    def _triplet_sample(self, archive, model, seed, margin) -> tuple[list[str], dict]:
        """按归档的训练策略生成一条三元组，复用半困难条件筛选。
        Args:
            archive (Run): 当前演示归档。
            model (nn.Module): 用于半困难负例编码的模型。
            seed (int): 三元组采样的随机种子。
            margin (float | None): 预览用的间隔覆盖值。
        Returns:
            tuple[list[str], dict]: 三个图像路径及半困难筛选上下文。
        """
        split = self.samples.train
        records = sample_triplets(split, 1, seed)
        record = records[0]
        config = archive.config.get("training", {})
        context = {"mining": None}
        if config.get("sampling") == "semi_hard":
            original = record.negative_index
            positive_path = self.samples.paths[record.positive_index]
            positive = image_details(positive_path)
            alphabet = positive["alphabet"]
            characters = split.alphabets[alphabet]
            drawer = int(positive["drawer"])
            candidate_indices = [characters[key][drawer] for key in sorted(characters)]
            indices = list(dict.fromkeys([record.anchor_index, *candidate_indices]))
            paths = [self.samples.paths[index] for index in indices]
            minibatch = self.samples.batch(paths, archive.image_size)
            with torch.no_grad():
                embeddings = model.encode(minibatch)
            rows = {image_index: row for row, image_index in enumerate(indices)}
            small_split = Split("train", {alphabet: characters}, {alphabet: (drawer,)})
            if margin is None:
                chosen_margin = archive.config["margin"]
            else:
                chosen_margin = margin
            mined, _, matched = mine_semi_hard_negatives(
                small_split, records, embeddings, rows, chosen_margin, 1, seed + 1,
            )
            record = mined[0]
            context["mining"] = {
                "candidateCount": len(candidate_indices) - 1,
                "matched": bool(matched),
                "changed": record.negative_index != original,
                "drawer": drawer,
            }
        paths = [
            self.samples.paths[record.anchor_index],
            self.samples.paths[record.positive_index],
            self.samples.paths[record.negative_index],
        ]
        return paths, context

    def _augmented(self, archive, images, seed, context) -> torch.Tensor:
        """展示归档对应的数据增强操作，记录所选操作类型。
        Args:
            archive (Run): 当前演示归档。
            images (torch.Tensor): 增强前的批量图像。
            seed (int): 增强采样的随机种子。
            context (dict): 用于回填增强说明的采样上下文。
        Returns:
            torch.Tensor: 增强后的批量图像。
        """
        if archive.task == "experiment":
            rng = random.Random(seed + 11)
            if archive.config.get("quarter_turns"):
                turn = rng.randrange(4)
            else:
                turn = 0
            angle = turn * torch.pi / 2
            rotations = torch.full((len(images),), angle)
            context["turn"] = turn
            context["augmentation"] = {
                "方向": f"{turn * 90}°",
                "仿射幅度": archive.config.get("affine", 1.0),
            }
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                augmented = augment(
                    images, archive.config.get("affine", 1.0), rotations, archive.config.get("elastic", 0.0),
                )
            return augmented
        translation = archive.config.get("augmentation", {}).get("max_translation_pixels")
        if translation:
            dataset = [(image, 0) for image in images]
            shifted = TranslatedTrainingDataset(dataset, translation, seed)
            context["augmentation"] = {"操作": f"每轴最多 {translation} 像素的整数平移"}
            shifted_images = torch.stack([shifted[index][0] for index in range(len(images))])
            return shifted_images
        rng = random.Random(seed + 11)
        context["augmentation"] = {"操作": "课程仿射配对，按种子取扰动参数"}
        distorted_images = torch.stack([distort_image(image, rng) for image in images])
        return distorted_images

    def _loss(self, archive, model, images, context, margin) -> tuple:
        """用原任务的训练损失计算这组训练样本的数值。
        Args:
            archive (Run): 当前演示归档。
            model (nn.Module): 已加载检查点的模型。
            images (torch.Tensor): 需要梯度的训练批次。
            context (dict): 训练样本构造阶段记录的上下文。
            margin (float | None): 预览用的间隔覆盖值。
        Returns:
            tuple: 损失张量及对应的损失展示节点。
        """
        task = archive.task
        if task == "task1":
            labels = torch.tensor([1.0, 0.0])
            logits = model(images[0::2], images[1::2])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss_node = step(
                "二元交叉熵",
                "用一正一负两个训练对计算 BCE 数据项。输入为评分 logit，标签为 1 和 0。",
                logits.unsqueeze(0),
                formula="L = −mean[y log σ(s) + (1−y) log(1−σ(s))]",
                values={
                    "正对 logit": float(logits[0].detach()),
                    "负对 logit": float(logits[1].detach()),
                },
            )
            return loss, loss_node
        if task == "task2":
            if margin is None:
                margin_value = archive.config["margin"]
            else:
                margin_value = margin
            distances = model(images[0::2], images[1::2])
            loss = contrastive_loss(distances, torch.tensor([1.0, 0.0]), margin_value)
            positive, negative = distances.detach().tolist()
            loss_node = step(
                "对比损失",
                "训练用欧氏距离。正对贡献距离平方，异类仅在距离小于间隔时产生损失。",
                distances.unsqueeze(0),
                formula="L = mean[y·d² + (1−y)·max(0, m−d)²]",
                values={"正对距离": positive, "负对距离": negative, "间隔 m": margin_value},
            )
            return loss, loss_node
        if task == "task3":
            if margin is None:
                margin_value = archive.config["margin"]
            else:
                margin_value = margin
            embeddings = model.encode(images)
            positive_squared_distances, negative_squared_distances = triplet_squared_distances(
                embeddings[:1], embeddings[1:2], embeddings[2:],
            )
            loss = triplet_losses(positive_squared_distances, negative_squared_distances, margin_value).mean()
            distances = torch.stack((positive_squared_distances[0], negative_squared_distances[0])).unsqueeze(0)
            loss_node = step(
                "三元组损失",
                "正负候选同书写编号。负例的距离优势足够大时，本条记录的梯度为零。",
                distances,
                formula="L = max(0, d²(a,p) − d²(a,n) + m)",
                values={
                    "正例平方距离": float(positive_squared_distances.detach()[0]),
                    "负例平方距离": float(negative_squared_distances.detach()[0]),
                    "间隔 m": margin_value,
                },
            )
            return loss, loss_node
        if task == "experiment":
            spatial_loss, spatial_node = self._spatial_loss(archive, model, images, context)
            return spatial_loss, spatial_node
        logits = model(images)
        target = context["target"]
        loss = F.cross_entropy(logits, torch.tensor([target]))
        probability = F.softmax(logits.detach(), dim=-1)[0, target]
        loss_node = step(
            "多类交叉熵",
            "训练使用已知字符的分类头。方式 1 测试时取编码器特征，训练时仍用分类头。",
            logits,
            formula="L = log(Σⱼ exp(zⱼ)) − z_y",
            values={
                "真类 logit": float(logits[0, target].detach()),
                "真类 Softmax": float(probability),
            },
        )
        return loss, loss_node

    def _spatial_loss(self, archive, model, images, context) -> tuple:
        """重现扩展的主度量损失及旋转类别辅助损失，使用一组训练 episode。
        Args:
            archive (Run): 当前演示归档。
            model (SpatialEncoder): 空间扩展模型。
            images (torch.Tensor): 需要梯度的训练批次。
            context (dict): 训练样本构造阶段记录的上下文。
        Returns:
            tuple: 总损失张量及对应的损失展示节点。
        """
        query_count = context["queryCount"]
        features, patches = model(images.contiguous(memory_format=torch.channels_last))
        grouped = features.reshape(1, WAYS, query_count + 1, -1)
        queries = grouped[:, :, 1:].flatten(1, 2)
        supports = grouped[:, :, 0]
        query_patches = None
        support_patches = None
        if patches is not None:
            grid = patches.reshape(1, WAYS, query_count + 1, *patches.shape[1:])
            query_patches = grid[:, :, 1:].flatten(1, 2)
            support_patches = grid[:, :, 0]
        scores = model.similarities(queries, supports, query_patches, support_patches)
        logits = 18.0 * scores.reshape(-1, WAYS)
        targets = torch.arange(WAYS).repeat_interleave(query_count)
        main = F.cross_entropy(logits, targets, label_smoothing=0.02)
        offset = context.get("turn", 0) * context["classCount"]
        labels = torch.as_tensor(context["labelIds"]).flatten() + offset
        labels = labels.repeat_interleave(query_count + 1)
        auxiliary = F.cross_entropy(model.training_logits(features), labels)
        weight = archive.config["aux_weight"]
        loss = main + weight * auxiliary
        loss_node = step(
            "情景分类与辅助损失",
            "一组训练情景内先进行 20-way 相似度分类，再加权叠加训练字符词表的分类损失。",
            logits.unsqueeze(0),
            formula="L = CE(18·s, y; ε=0.02) + λ_aux · CE(logits_aux, y_train)",
            values={
                "情景损失": float(main.detach()),
                "辅助损失": float(auxiliary.detach()),
                "辅助权重": weight,
            },
        )
        return loss, loss_node
