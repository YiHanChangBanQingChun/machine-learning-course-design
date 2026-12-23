"""汇总任务 4 两种协议、CNN 错例及闭集 Transformer 对照。"""

from collections import Counter
from pathlib import Path
from statistics import mean, median

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..common.data import read_image
from .archive import Run
from .style import BLUE as VALIDATION_COLOR
from .style import GREY as TRAIN_COLOR
from .style import ORANGE as TEST_COLOR
from .style import WIDTH, save_figure

SEEDS = (42, 43, 44)
WEIGHT_DECAYS = (1e-4, 5e-4)


def _read_cnn_runs(runs: dict[str, Run]) -> dict[tuple[str, int, float], Run]:
    """按协议、种子和权重衰减定位有完整结果的 28 像素 CNN 运行。
    Args:
        runs (dict[str, Run]): 运行记录字典。
    Returns:
        dict[tuple[str, int, float], Run]: 按协议、种子和权重衰减分组的 CNN 运行。
    """
    groups = {}
    for run in runs.values():
        config = run.config
        if config.get("architecture") != "spatial28" or not run.metrics:
            continue
        protocol = config.get("protocol")
        seed = config.get("seed")
        decay = config.get("training", {}).get("weight_decay")
        if protocol not in ("one-shot", "closed-set") or seed not in SEEDS or decay not in WEIGHT_DECAYS:
            continue
        # 同名验证协议也见于非任务 4 归档。这里以已归档的实验目录限定候选。
        if not run.key.startswith(("task4/", "task4-closed-set-repeat/", "course-seed-repeat/task4-")):
            continue
        key = (protocol, seed, decay)
        if key in groups:
            raise ValueError(f"任务 4 存在重复的 CNN 对照归档：{key}")
        groups[key] = run
    for protocol in ("one-shot", "closed-set"):
        fingerprints = set()
        for seed in SEEDS:
            for decay in WEIGHT_DECAYS:
                run = groups[protocol, seed, decay]
                fingerprints.add(run.split["sha256"])
        if len(fingerprints) != 1:
            raise ValueError(f"任务 4 的 {protocol} 对照归档使用了不同划分")
    return groups


def _run_metrics(run: Run) -> dict:
    """从验证权重对应的指标和逐轮日志读取识别结果与运行成本。
    Args:
        run (Run): 运行记录。
    Returns:
        dict: 运行指标。
    """
    selected = run.validation
    selected_epoch = selected["best_epoch"]
    selected_row = next(row for row in run.history if int(row["epoch"]) == selected_epoch)
    result = {
        "run": run.key,
        "seed": run.config["seed"],
        "best_epoch": selected_epoch,
        "completed_epochs": len(run.history),
        "training_accuracy_at_selected_epoch": float(selected_row["train_accuracy"]),
        "validation_correct": selected["correct"],
        "validation_count": selected["trial_count"],
        "validation_accuracy": selected["accuracy"],
        "test_correct": run.metrics["correct"],
        "test_count": run.metrics["trial_count"],
        "test_accuracy": run.metrics["accuracy"],
        "last_validation_accuracy": float(run.history[-1]["validation_accuracy"]),
        "parameter_count": run.environment["parameter_count"],
        "median_epoch_seconds": median(float(row["seconds"]) for row in run.history),
        "total_fit_seconds": sum(float(row["seconds"]) for row in run.history),
    }
    if "cross_entropy" in selected:
        result["validation_cross_entropy"] = selected["cross_entropy"]
        result["test_cross_entropy"] = run.metrics["cross_entropy"]
    return result


def _plot_cnn_learning(one_shot: Run, closed_set: Run, output_dir: Path) -> None:
    """分面绘制两套验证协议。只在线性头任务里显示同指标的训练曲线。
    Args:
        one_shot (Run): 一_shot 运行记录。
        closed_set (Run): 闭集运行记录。
        output_dir (Path): 输出目录。
    """
    figure = Figure(figsize=(WIDTH, 2.65), layout="constrained")
    axes = figure.subplots(1, 2)
    titles = ("(a) Unseen characters · 20-way 1-shot", "(b) Closed set · 1,623 classes")
    for run, axis, title in zip((one_shot, closed_set), axes, titles, strict=True):
        epochs = [int(row["epoch"]) for row in run.history]
        validation = [100 * float(row["validation_accuracy"]) for row in run.history]
        axis.plot(epochs, validation, color=VALIDATION_COLOR, label="Validation")
        if run.config["protocol"] == "closed-set":
            training = [100 * float(row["train_accuracy"]) for row in run.history]
            axis.plot(epochs, training, color=TRAIN_COLOR, linestyle="--", label="Training")
        selected_epoch = run.validation["best_epoch"]
        selected_accuracy = 100 * run.validation["accuracy"]
        axis.scatter(selected_epoch, selected_accuracy, marker="o", zorder=3, color=VALIDATION_COLOR, s=17)
        peak_text = f"{selected_accuracy:.2f}% at {selected_epoch}"
        if run.config["protocol"] == "closed-set":
            axis.annotate(
                peak_text, (selected_epoch, selected_accuracy),
                xytext=(-3, 9), textcoords="offset points", ha="right", color=VALIDATION_COLOR,
            )
        else:
            axis.annotate(
                peak_text, (selected_epoch, selected_accuracy),
                xytext=(0.68, 0.62), textcoords="axes fraction", ha="center", color=VALIDATION_COLOR,
                arrowprops={"arrowstyle": "-", "color": VALIDATION_COLOR, "linewidth": 0.75},
            )
        axis.set(xlabel="Epoch", title=title)
        axis.grid(axis="y", alpha=0.22)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("One-shot accuracy (%)")
    axes[1].set_ylabel("Classification accuracy (%)")
    save_figure(figure, output_dir, "fig11_task4_protocol_learning_curves")


def _weight_decay_results(cnns: dict[tuple[str, int, float], Run]) -> dict:
    """比较同种子的两档权重衰减，保留各次实际计数和配对差。
    Args:
        cnns (dict[tuple[str, int, float], Run]): 按协议、种子和权重衰减分组的 CNN 运行。
    Returns:
        dict: 权重衰减比较结果。
    """
    result = {}
    for protocol in ("one-shot", "closed-set"):
        comparisons = []
        for seed in SEEDS:
            baseline = _run_metrics(cnns[(protocol, seed, WEIGHT_DECAYS[0])])
            stronger = _run_metrics(cnns[(protocol, seed, WEIGHT_DECAYS[1])])
            comparison = {
                "seed": seed,
                "baseline": baseline,
                "stronger": stronger,
                "validation_accuracy_delta_pp": 100 * (
                    stronger["validation_accuracy"] - baseline["validation_accuracy"]
                ),
                "test_accuracy_delta_pp": 100 * (stronger["test_accuracy"] - baseline["test_accuracy"]),
            }
            if protocol == "closed-set":
                comparison["validation_cross_entropy_delta"] = (
                    stronger["validation_cross_entropy"] - baseline["validation_cross_entropy"]
                )
                comparison["test_cross_entropy_delta"] = stronger["test_cross_entropy"] - baseline["test_cross_entropy"]
            comparisons.append(comparison)
        result[protocol] = comparisons
    return result


def _plot_weight_decay(results: dict, output_dir: Path) -> None:
    """给出每种子的绝对变化及算术平均。正负方向保留在横轴上。
    Args:
        results (dict): 权重衰减比较结果。
        output_dir (Path): 输出目录。
    """
    figure = Figure(figsize=(WIDTH, 2.75), layout="constrained")
    figure.suptitle("Weight decay increased from 0.0001 to 0.0005")
    axes = figure.subplots(1, 3, sharey=True)
    panels = (
        ("(a) One-shot accuracy", "one-shot", "accuracy_delta_pp", "Change (pp)"),
        ("(b) Closed-set accuracy", "closed-set", "accuracy_delta_pp", "Change (pp)"),
        ("(c) Closed-set cross-entropy", "closed-set", "cross_entropy_delta", "Change (nats / image)"),
    )
    for axis, (title, protocol, field, xlabel) in zip(axes, panels, strict=True):
        for split, color, marker, offset in (
            ("validation", VALIDATION_COLOR, "o", -0.13),
            ("test", TEST_COLOR, "D", 0.13),
        ):
            values = [row[f"{split}_{field}"] for row in results[protocol]]
            values.append(mean(values))
            positions = [index + offset for index in range(len(values))]
            axis.scatter(values, positions, color=color, marker=marker, s=20, zorder=3)
        axis.axvline(0, color="#59656b", linewidth=0.75)
        axis.axhline(2.5, color="#c3c7ca", linewidth=0.65)
        axis.grid(axis="x", alpha=0.18)
        axis.set(xlabel=xlabel, title=title, ylim=(3.5, -0.5))
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].set_xlim(-2.9, 2.9)
    axes[1].set_xlim(-2.9, 2.9)
    axes[2].set_xlim(-0.65, 0.06)
    axes[0].set_yticks(range(4), ["Seed 42", "Seed 43", "Seed 44", "Mean"])
    handles = [
        Line2D([], [], color=VALIDATION_COLOR, marker="o", linestyle="none", label="Validation"),
        Line2D([], [], color=TEST_COLOR, marker="D", linestyle="none", label="Test"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save_figure(figure, output_dir, "fig12_task4_weight_decay")


def _closed_set_errors(run: Run) -> dict:
    """按真实字母表归并错分，按真实类到预测类记录有向混淆。
    Args:
        run (Run): 运行记录。
    Returns:
        dict: 闭集错误统计。
    """
    trials = run.read_predictions()["trials"]
    support = Counter()
    errors = Counter()
    pair_counts = Counter()
    first_errors = {}
    references = {}
    correct_references = {}
    between_alphabets = 0
    for row in trials:
        target = row["target_class"]
        predicted = row["predicted_class"]
        true_alphabet = target.split("/")[0]
        predicted_alphabet = predicted.split("/")[0]
        support[true_alphabet] += 1
        references.setdefault(target, row["image_path"])
        if row["correct"]:
            correct_references.setdefault(target, row["image_path"])
            continue
        errors[true_alphabet] += 1
        pair = (target, predicted)
        pair_counts[pair] += 1
        first_errors.setdefault(pair, row["image_path"])
        if true_alphabet != predicted_alphabet:
            between_alphabets += 1
    error_count = sum(errors.values())
    if len(trials) != run.metrics["trial_count"] or len(trials) - error_count != run.metrics["correct"]:
        raise ValueError(f"闭集逐样本预测与汇总的分母或正确数不一致：{run.key}")
    alphabet_rows = [
        {"alphabet": alphabet, "errors": errors[alphabet], "count": count, "error_rate": errors[alphabet] / count}
        for alphabet, count in support.items()
    ]
    alphabet_rows.sort(key=lambda row: (-row["error_rate"], row["alphabet"]))
    class_sizes = Counter(row["target_class"] for row in trials)
    example_rows = []
    top_pairs = sorted(pair_counts.items(), key=lambda item: (-item[1], item[0]))
    for (target, predicted), count in top_pairs[:2]:
        example = {
            "target_class": target,
            "predicted_class": predicted,
            "errors": count,
            "target_test_count": class_sizes[target],
            "query_path": first_errors[(target, predicted)],
            "reference_path": correct_references.get(predicted, references[predicted]),
        }
        example_rows.append(example)
    result = {
        "run": run.key,
        "test_count": len(trials),
        "errors": error_count,
        "within_alphabet_errors": error_count - between_alphabets,
        "between_alphabet_errors": between_alphabets,
        "per_alphabet": alphabet_rows,
        "examples": example_rows,
    }
    return result


def _alphabet_label(alphabet: str) -> str:
    """缩短目录名。完整名称和分母保留在归档摘要。
    Args:
        alphabet (str): 字母表目录名。
    Returns:
        str: 可读的图注。
    """
    if alphabet == "Ge_ez":
        return "Ge'ez"
    if alphabet == "Malay_(Jawi_-_Arabic)":
        return "Malay (Jawi)"
    name = alphabet.split("_(")[0]
    label = name.replace("_", " ")
    return label


def _class_label(class_name: str) -> str:
    """把字母表和字符编号组织成可读的图注。
    Args:
        class_name (str): 类名，形如 "alphabet/characterNN"。
    Returns:
        str: 可读的图注。
    """
    alphabet, character = class_name.split("/")
    short_character = character.removeprefix("character")
    label = f"{_alphabet_label(alphabet)} {short_character}"
    return label


def _plot_closed_set_errors(result: dict, run: Run, data_dir: Path, output_dir: Path) -> None:
    """将高错误率字母表、全体错误流向和真实错例图像放在同一图件中。
    Args:
        result (dict): 闭集错误统计结果。
        run (Run): 运行记录。
        data_dir (Path): 数据目录。
        output_dir (Path): 输出目录。
    """
    figure = Figure(figsize=(WIDTH, 4.15), layout="constrained")
    grid = figure.add_gridspec(2, 2, width_ratios=(1.45, 1.0), height_ratios=(0.70, 2.30))
    alphabet_axis = figure.add_subplot(grid[:, 0])
    share_axis = figure.add_subplot(grid[0, 1])
    top_alphabets = result["per_alphabet"][:8]
    percentages = [100 * row["error_rate"] for row in top_alphabets]
    alphabet_axis.barh(range(len(top_alphabets)), percentages, height=0.55, color=VALIDATION_COLOR)
    alphabet_axis.set_yticks(range(len(top_alphabets)), [_alphabet_label(row["alphabet"]) for row in top_alphabets])
    alphabet_axis.invert_yaxis()
    alphabet_axis.set(xlim=(0, 73), xlabel="Test error rate (%)", title="(a) Eight highest alphabet error rates")
    overall = 100 * result["errors"] / result["test_count"]
    alphabet_axis.axvline(overall, color=TRAIN_COLOR, linestyle="--", linewidth=1, label=f"Overall {overall:.1f}%")
    for index, row in enumerate(top_alphabets):
        alphabet_axis.text(percentages[index] + 1.1, index, f"{row['errors']}/{row['count']}", va="center")
    alphabet_axis.legend(loc="lower right", frameon=False)
    alphabet_axis.grid(axis="x", alpha=0.2)
    within = result["within_alphabet_errors"]
    between = result["between_alphabet_errors"]
    share_axis.barh([0], [within], color=VALIDATION_COLOR, height=0.48)
    share_axis.barh([0], [between], left=[within], color=TEST_COLOR, height=0.48)
    share_axis.text(within / 2, 0, f"Within\n{within:,}", va="center", ha="center", color="white")
    share_axis.text(within + between / 2, 0, f"Across\n{between:,}", va="center", ha="center", color="white")
    share_axis.set(
        title="(b) Errors by alphabet", xlim=(0, result["errors"]), ylim=(-0.30, 0.30), yticks=[], xticks=[],
    )
    share_axis.spines[:].set_visible(False)
    # 逐图记录保存的是相对于数据根的路径。读取本次 CLI 指定的原图目录。
    image_size = run.split["image_shape"][-1]
    example_grid = grid[1, 1].subgridspec(3, 2, height_ratios=(0.25, 1.0, 1.0))
    example_heading = figure.add_subplot(example_grid[0, :])
    example_heading.axis("off")
    example_heading.set_title("(c) Two frequent directed errors")
    for index, example in enumerate(result["examples"]):
        query_axis = figure.add_subplot(example_grid[index + 1, 0])
        reference_axis = figure.add_subplot(example_grid[index + 1, 1])
        for axis, path_kind in ((query_axis, "query_path"), (reference_axis, "reference_path")):
            image_path = data_dir / example[path_kind]
            pixels = read_image(image_path, image_size)
            axis.imshow(pixels, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)
        count = f"{example['errors']}/{example['target_test_count']}"
        query_axis.set_xlabel(f"{_class_label(example['target_class'])}\n{count} sent to predicted class")
        reference_axis.set_xlabel(_class_label(example["predicted_class"]))
        if index == 0:
            query_axis.set_title("Query")
            reference_axis.set_title("Predicted class example", fontsize=8)
    save_figure(figure, output_dir, "fig13_task4_closed_set_errors")


def _read_transformer_runs(runs: dict[str, Run], cnn: Run) -> dict[str, Run]:
    """保留闭集 Transformer 的十个既定设置，核对与 CNN 共用的划分指纹。
    Args:
        runs (dict[str, Run]): 运行记录字典。
        cnn (Run): CNN 对照运行。
    Returns:
        dict[str, Run]: Transformer 对照运行。
    """
    selected = {"cnn": cnn}
    for run in runs.values():
        if not run.key.startswith("task-t/") or not run.metrics:
            continue
        name = Path(run.key).parent.name
        if name in selected:
            raise ValueError(f"Transformer 存在重复的对照归档：{name}")
        if run.config["protocol"] != "closed-set" or run.config["seed"] != cnn.config["seed"]:
            raise ValueError(f"Transformer 比较的协议或种子不一致：{run.key}")
        if run.split["sha256"] != cnn.split["sha256"]:
            raise ValueError(f"Transformer 与 CNN 的数据划分不一致：{run.key}")
        selected[name] = run
    return selected


TRANSFORMER_PANELS = (
    ("(a) Tokenizer and readout", (
        ("transformer", "Patch · CLS"),
        ("transformer_conv_stem", "Conv · CLS"),
        ("transformer_mean_pool", "Patch · mean"),
        ("transformer_conv_mean_pool", "Conv · mean"),
    )),
    ("(b) Readout with a convolutional stem", (
        ("transformer_conv_stem", "CLS"),
        ("transformer_conv_mean_pool", "Mean"),
        ("transformer_conv_seq_pool", "SeqPool"),
    )),
    ("(c) Training recipe for Conv · mean", (
        ("transformer_conv_mean_pool", "SGD"),
        ("transformer_conv_mean_pool-translation", "SGD + shift"),
        ("transformer_conv_mean_pool-adamw", "AdamW recipe"),
    )),
    ("(d) Scaling with training shifts", (
        ("transformer_conv_mean_pool-translation", "4 layers · 7×7 · 200"),
        ("transformer_conv_mean_pool_300epochs-translation", "4 layers · 7×7 · continued"),
        ("transformer_conv_mean_pool_depth6-translation", "6 layers · 7×7 · 200"),
        ("transformer_conv_mean_pool_grid14-translation", "4 layers · 14×14 · 200"),
    )),
)


def _plot_transformer_ablations(results: dict, output_dir: Path) -> None:
    """并列显示四个比较阶段。相同设置可出现在多个阶段作为共同基线。
    Args:
        results (dict): Transformer 对照运行指标。
        output_dir (Path): 输出目录。
    Returns:
        None
    """
    figure = Figure(figsize=(WIDTH, 4.45), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True)
    for axis, (title, rows) in zip(axes.flat, TRANSFORMER_PANELS, strict=True):
        for index, (key, _) in enumerate(rows):
            values = results[key]
            validation = 100 * values["validation_accuracy"]
            test = 100 * values["test_accuracy"]
            axis.plot([validation, test], [index, index], color="#bbc2c5", linewidth=1.0)
            axis.scatter(validation, index, marker="o", s=20, color=VALIDATION_COLOR, zorder=3)
            axis.scatter(test, index, marker="D", s=20, facecolor="white", edgecolor=TEST_COLOR, zorder=4)
        positions = range(len(rows))
        labels = [label for _, label in rows]
        axis.set_yticks(positions, labels)
        axis.set(title=title, xlim=(39, 87), ylim=(len(rows) - 0.5, -0.5))
        axis.set_xticks([40, 50, 60, 70, 80])
        axis.grid(axis="x", alpha=0.2)
    for axis in axes[1, :]:
        axis.set_xlabel("Closed-set accuracy (%)")
    handles = [
        Line2D([], [], color=VALIDATION_COLOR, marker="o", linestyle="none", label="Validation at selected epoch"),
        Line2D([], [], color=TEST_COLOR, marker="D", markerfacecolor="white", linestyle="none", label="Test"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save_figure(figure, output_dir, "fig14_transformer_ablations")


def _plot_transformer_tradeoffs(results: dict, output_dir: Path) -> None:
    """给出通用基线和较强设置的准确率、参数量及实际训练成本。
    Args:
        results (dict): Transformer 对照运行指标。
        output_dir (Path): 输出目录。
    Returns:
        None
    """
    settings = (
        ("cnn", "CNN"),
        ("transformer", "Patch ViT · CLS"),
        ("transformer_conv_mean_pool", "Conv · mean"),
        ("transformer_conv_mean_pool-translation", "Shift · 200"),
        ("transformer_conv_mean_pool_300epochs-translation", "Shift · continued"),
        ("transformer_conv_mean_pool_depth6-translation", "Shift · 6 layers"),
        ("transformer_conv_mean_pool_grid14-translation", "Shift · 14×14"),
    )
    figure = Figure(figsize=(WIDTH, 2.75), layout="constrained")
    axes = figure.subplots(1, 4, sharey=True, gridspec_kw={"width_ratios": (1.3, 1.0, 1.0, 1.0)})
    for index, (key, _) in enumerate(settings):
        row = results[key]
        validation = 100 * row["validation_accuracy"]
        test = 100 * row["test_accuracy"]
        axes[0].plot([validation, test], [index, index], color="#bbc2c5", linewidth=1.0)
        axes[0].scatter(validation, index, marker="o", s=20, color=VALIDATION_COLOR, zorder=3)
        axes[0].scatter(test, index, marker="D", s=20, facecolor="white", edgecolor=TEST_COLOR, zorder=4)
        axes[1].scatter(row["parameter_count"] / 1e6, index, marker="s", s=17, color=TRAIN_COLOR)
        axes[2].scatter(row["median_epoch_seconds"], index, marker="s", s=17, color=TRAIN_COLOR)
        axes[3].scatter(row["total_fit_seconds"] / 60, index, marker="s", s=17, color=TRAIN_COLOR)
    axes[0].set_yticks(range(len(settings)), [label for _, label in settings])
    for axis in axes:
        axis.set_ylim(len(settings) - 0.5, -0.5)
        axis.grid(axis="y", alpha=0.18)
    axes[0].set(title="(a) Accuracy", xlabel="Percent", xlim=(61, 86), xticks=[65, 75, 85])
    axes[1].set(title="(b) Parameters", xlabel="Millions", xlim=(0.95, 1.50), xticks=[1.0, 1.2, 1.4])
    for axis, title, xlabel, ticks, limits in (
        (axes[2], "(c) Median epoch", "Seconds (log)", [3, 10, 40], (2.6, 55)),
        (axes[3], "(d) Total fit", "Minutes (log)", [7, 30, 140], (6, 180)),
    ):
        axis.set_xscale("log")
        axis.set(title=title, xlabel=xlabel, xlim=limits)
        axis.set_xticks(ticks, [str(tick) for tick in ticks])
        axis.minorticks_off()
    handles = [
        Line2D([], [], color=VALIDATION_COLOR, marker="o", linestyle="none", label="Validation"),
        Line2D([], [], color=TEST_COLOR, marker="D", markerfacecolor="white", linestyle="none", label="Test"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save_figure(figure, output_dir, "fig15_transformer_tradeoffs")


def render(runs: dict[str, Run], data_dir: Path, output_dir: Path) -> dict:
    """绘制图 11—15，并返回可逐项追溯到原运行目录的报告数据。
    Args:
        runs (dict[str, Run]): 运行记录字典。
        data_dir (Path): 数据目录。
        output_dir (Path): 输出目录。
    Returns:
        dict: 汇总报告数据。
    """
    cnns = _read_cnn_runs(runs)
    one_shot = cnns[("one-shot", 42, 5e-4)]
    closed = cnns[("closed-set", 42, 5e-4)]
    weights = _weight_decay_results(cnns)
    errors = _closed_set_errors(closed)
    transformer_runs = _read_transformer_runs(runs, closed)
    transformer_results = {name: _run_metrics(run) for name, run in transformer_runs.items()}

    _plot_cnn_learning(one_shot, closed, output_dir)
    _plot_weight_decay(weights, output_dir)
    _plot_closed_set_errors(errors, closed, data_dir, output_dir)
    _plot_transformer_ablations(transformer_results, output_dir)
    _plot_transformer_tradeoffs(transformer_results, output_dir)
    result = {
        "representative_cnns": {"one-shot": _run_metrics(one_shot), "closed-set": _run_metrics(closed)},
        "weight_decay": weights,
        "closed_set_errors": errors,
        "transformer": transformer_results,
    }
    return result
