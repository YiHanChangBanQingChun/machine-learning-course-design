"""绘制课程评测协议、主结果、训练成本与逐题错例。"""

from collections import Counter
from importlib.resources import files
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from PIL import Image

from ..common.prediction_statistics import compare_runs, wilson_interval
from .archive import Run
from .style import BLUE, GREEN, GREY, INK, ORANGE, WIDTH, save_figure


MAIN_RUNS = {
    "Task 1": ("task1_course_90k_20261119-000245", "task1/course-90k"),
    "Task 2": ("task2_course_90k-margin-1.5_20261121-090927", "task2/90k-seed42-margin-1.5"),
    "Task 3 B": ("task3_course_seed42_epoch_random-margin-0.5_20261122-215107", "task3/epoch_random-seed42-margin-0.5"),
    "Task 4-I": ("task4/course-wd-5e-4/one-shot_20261121-133119", "task4/one-shot-seed42-wd-5e-4"),
    "Task 4-II": ("task4/course-wd-5e-4/closed-set_20261121-133337", "task4/closed-set-seed42-wd-5e-4"),
}
PAIRED_RUNS = {
    (42, "A"): ("task3_course-margin-0.5_20261120-191406", "task3/fixed-seed42-margin-0.5"),
    (42, "B"): MAIN_RUNS["Task 3 B"],
    (43, "A"): ("task3_course_seed43-margin-0.5_20261121-112718", "task3/fixed-seed43-margin-0.5"),
    (43, "B"): ("task3_course_seed43_epoch_random-margin-0.5_20261122-221922", "task3/epoch_random-seed43-margin-0.5"),
}
T2_43 = ("course-seed-repeat/task2-seed43-90k/model-margin-1.5_20261123-091028", "task2/90k-seed43-margin-1.5")


def _find_report_run(runs: dict[str, Run], historical_key: str, batch_job: str) -> Run:
    """为主表和逐题对照选择已归档的报告组，或独立批次中的对应组。
    Args:
        runs (dict[str, Run]): 加载的运行记录。
        historical_key (str): 历史归档的键。
        batch_job (str): 批次任务的路径。
    Returns:
        Run: 选中的运行记录。
    """
    if historical_key in runs:
        return runs[historical_key]
    matches = []
    for run in runs.values():
        if Path(run.key).parent.as_posix() == batch_job and run.metrics and run.history:
            matches.append(run)
    if len(matches) != 1:
        raise ValueError(f"需要一份已完成的归档：{historical_key} 或批次组 {batch_job}，找到 {len(matches)} 份")
    selected = matches[0]
    return selected


def describe_dataset(data_dir: Path) -> dict:
    """按原始 PNG 目录计数字母表、字符和手写版本。
    Args:
        data_dir (Path): 包含原始图片的目录。
    Returns:
        dict: 数据集的统计信息。
    """
    images_by_source = {}
    alphabets = 0
    class_sizes = []
    alphabet_sizes = []
    for folder in ("images_background", "images_evaluation"):
        source = data_dir / folder
        if not source.is_dir():
            raise ValueError(f"缺少已解压的数据目录：{source}")
        source_image_count = 0
        for alphabet in sorted(source.iterdir()):
            if not alphabet.is_dir() or alphabet.name.startswith("."):
                continue
            class_count = 0
            for character in sorted(alphabet.iterdir()):
                if not character.is_dir() or not character.name.startswith("character"):
                    continue
                image_count = len(list(character.glob("*.png")))
                class_sizes.append(image_count)
                source_image_count += image_count
                class_count += 1
            alphabet_sizes.append(class_count)
            alphabets += 1
        images_by_source[folder] = source_image_count
    result = {
        "alphabets": alphabets,
        "classes": len(class_sizes),
        "images": sum(class_sizes),
        "images_per_class": dict(sorted(Counter(class_sizes).items())),
        "minimum_classes_per_alphabet": min(alphabet_sizes),
        "maximum_classes_per_alphabet": max(alphabet_sizes),
        "images_by_source": images_by_source,
    }
    return result


def plot_protocols(one_shot: Run, closed_set: Run, dataset: dict, output_dir: Path) -> dict:
    """按图像计数画出两种可用范围及各划分涉及的类别数。
    Args:
        one_shot (Run): 任务 2 的归档。
        closed_set (Run): 任务 4-II 的归档。
        dataset (dict): 数据集的统计信息。
        output_dir (Path): 输出目录。
    Returns:
        dict: 绘图结果。
    """
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.45), layout="constrained")
    image_axis, class_axis = axes
    labels = ("Unseen-character split", "Closed-set split")
    split_names = ("train", "validation", "test")
    colors = (BLUE, GREEN, ORANGE, "#e2e6e9")
    splits = {}
    for index, run in enumerate((one_shot, closed_set)):
        label = labels[index]
        split = run.split["splits"]
        image_counts = []
        class_counts = []
        for name in split_names:
            image_counts.append(split[name]["image_count"])
            class_counts.append(split[name]["character_count"])
        unused = dataset["images"] - sum(image_counts)
        image_counts.append(unused)
        splits[label] = {"images": dict(zip((*split_names, "unused"), image_counts, strict=True)),
                         "class_counts": dict(zip(split_names, class_counts, strict=True))}
        left = 0
        for stage, count in enumerate(image_counts):
            if count == 0:
                continue
            image_axis.barh(index, count, left=left, color=colors[stage], height=0.46,
                            edgecolor="white", linewidth=0.7)
            # 较窄的验证及测试区段用统一图例标识，准确计数在下方表格和 JSON 中提供。
            if count >= 2500:
                if stage < 3:
                    color = "white"
                else:
                    color = INK
                image_axis.text(left + count / 2, index, f"{count:,}", va="center", ha="center", color=color)
            left += count
        for stage, count in enumerate(class_counts):
            xpos = stage + index * 0.36 - 0.18
            if index == 0:
                alpha = 1.0
                hatch = ""
            else:
                alpha = 0.55
                hatch = "///"
            class_axis.bar(
                xpos, count, width=0.30, color=colors[stage],
                alpha=alpha, hatch=hatch, edgecolor=INK, linewidth=0.4,
            )
            class_axis.text(xpos, count + 50, f"{count:,}", ha="center", fontsize=8)

    names = ("Training", "Validation", "Test", "Unused")
    handles = []
    for stage, name in enumerate(names):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor=colors[stage], edgecolor=GREY, label=name))
    image_axis.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    image_axis.set_yticks([0, 1], labels)
    image_axis.invert_yaxis()
    image_axis.set_xlabel("Number of images")
    image_axis.set_xlim(0, dataset["images"])
    image_axis.set_title("(a) Image allocation", loc="left", y=1.28)
    class_axis.set_title("(b) Character classes represented in each split", loc="left")
    class_axis.set_xticks([0, 1, 2], names[:3])
    class_axis.set_ylim(0, 2350)
    class_axis.set_ylabel("Number of classes")
    class_axis.grid(axis="y")
    class_axis.set_axisbelow(True)
    class_handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREY, label=labels[0]),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GREY, hatch="///", label=labels[1]),
    ]
    class_axis.legend(handles=class_handles, ncol=2, loc="upper left")
    save_figure(figure, output_dir, "fig01_data_protocols")
    return splits


def plot_main_comparison(runs: dict[str, Run], output_dir: Path) -> list[dict]:
    """绘出共同 400 题的精度区间和 MPS 代表运行的实测成本。
    Args:
        runs (dict[str, Run]): 加载的运行记录。
        output_dir (Path): 输出目录。

    Returns:
        list[dict]: 绘图结果。
    """
    figure, (accuracy_axis, time_axis) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.05), width_ratios=(1, 1.2), layout="constrained",
    )
    results = []
    for index, (label, run) in enumerate(runs.items()):
        metrics = run.metrics
        count = metrics["correct"]
        total = metrics["trial_count"]
        accuracy = 100 * count / total
        bounds = wilson_interval(count, total)
        best_epoch = metrics["best_epoch"]
        epoch_times = []
        for row in run.history:
            epoch_times.append(float(row["seconds"]))
        best_minutes = sum(epoch_times[:best_epoch]) / 60
        total_minutes = sum(epoch_times) / 60
        result = {
            "label": label, "archive": run.key, "test_correct": count, "test_count": total,
            "validation_accuracy": metrics.get("validation_one_shot_accuracy", metrics.get("validation_accuracy")),
            "test_accuracy": count / total, "wilson_95": list(bounds),
            "best_epoch": best_epoch, "epochs": len(epoch_times),
            "median_epoch_seconds": median(epoch_times),
            "minutes_to_best": best_minutes, "minutes_to_stop": total_minutes,
        }
        results.append(result)
        if total == 400:
            error = [[accuracy - 100 * bounds[0]], [100 * bounds[1] - accuracy]]
            accuracy_axis.errorbar(accuracy, index, xerr=error, fmt="o", capsize=3, color=BLUE)
            accuracy_axis.text(100 * bounds[1] + 0.6, index, f"{accuracy:.2f}%", va="center", fontsize=8)
        time_axis.plot([best_minutes, total_minutes], [index, index], color=GREY, linewidth=1.1)
        if index == 0:
            best_label = "Best checkpoint"
            stop_label = "Training stopped"
        else:
            best_label = None
            stop_label = None
        time_axis.plot(best_minutes, index, "o", color=BLUE, markersize=5, label=best_label)
        time_axis.plot(total_minutes, index, "s", color=ORANGE, markersize=5, label=stop_label)

    labels = list(runs)
    accuracy_axis.set_yticks(range(4), labels[:4])
    accuracy_axis.set_ylim(3.55, -0.55)
    accuracy_axis.set_xlim(54, 96)
    accuracy_axis.set_xlabel("Lake test accuracy (%)")
    accuracy_axis.set_title("(a) Shared one-shot test", loc="left")
    time_axis.set_yticks(range(5), labels)
    time_axis.invert_yaxis()
    time_axis.set_xscale("log")
    time_axis.set_xlim(0.8, 40)
    time_axis.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    time_axis.set_xlabel("Elapsed time (min, log scale)")
    time_axis.set_title("(b) Recorded training cost", loc="left")
    time_axis.legend(loc="upper right", bbox_to_anchor=(1.0, -0.18), ncol=1)
    for axis in (accuracy_axis, time_axis):
        axis.grid(axis="x")
        axis.set_axisbelow(True)
    save_figure(figure, output_dir, "fig02_main_accuracy_cost")
    return results


def plot_paired_results(rows: list[tuple[int, str, Run, Run]], output_dir: Path) -> list[dict]:
    """核对测试身份后，画出任务 2 到任务 3 的逐题变化及分字母表差异。
    Args:
        rows (list[tuple[int, str, Run, Run]]): 逐题对比数据。
        output_dir (Path): 输出目录。
    Returns:
        list[dict]: 绘图结果。
    """
    figure, (changes, heatmap) = plt.subplots(
        2, 1, figsize=(WIDTH, 4.45), height_ratios=(1.12, 1), layout="constrained",
    )
    comparisons = []
    labels = []
    deltas = []
    alphabet_names = []
    for row_number, (seed, sampling, baseline, candidate) in enumerate(rows):
        stats = compare_runs(baseline.path, candidate.path)
        stats["seed"] = seed
        stats["task3_sampling"] = sampling
        stats["baseline"] = baseline.key
        stats["candidate"] = candidate.key
        comparisons.append(stats)
        alphabet_names = list(stats["delta_correct_by_alphabet"])
        deltas.append(list(stats["delta_correct_by_alphabet"].values()))
        labels.append(f"Seed {seed}, {sampling}")
        gains = stats["wrong_to_right"]
        losses = stats["right_to_wrong"]
        if row_number == 0:
            gain_label = "Wrong to right"
            loss_label = "Right to wrong"
        else:
            gain_label = None
            loss_label = None
        changes.barh(row_number, gains, color=BLUE, height=0.52, label=gain_label)
        changes.barh(row_number, -losses, color=ORANGE, height=0.52, label=loss_label)
        changes.text(gains + 1.2, row_number, f"+{gains - losses}", va="center")
    changes.set_yticks(range(len(labels)), labels)
    # 留出独立的图例空间，避免遮挡首行条形与净增数字。
    changes.set_ylim(3.6, -1.15)
    changes.axvline(0, color=INK, linewidth=0.7)
    changes.set_xlim(-45, 77)
    changes.set_xlabel("Number of trials that changed")
    changes.set_title("(a) Task 2 to Task 3 on the same queries", loc="left")
    changes.legend(ncol=2, loc="upper right")
    # 使用矩形色块保留 SVG 中可编辑的网格，不将统计数据栅格化。
    heat = heatmap.pcolormesh(deltas, cmap="PuOr", vmin=-15, vmax=15)
    heatmap.invert_yaxis()
    for row_index, values in enumerate(deltas):
        for column, value in enumerate(values):
            if abs(value) >= 10:
                color = "white"
            else:
                color = INK
            heatmap.text(column + 0.5, row_index + 0.5, f"{value:+d}", color=color, ha="center", va="center")
    short_names = []
    for alphabet in alphabet_names:
        short = alphabet.replace("_", " ")
        if alphabet.startswith("Old_Church"):
            short = "Old Church Slavonic"
        short_names.append(short)
    alphabet_centers = [index + 0.5 for index in range(len(short_names))]
    row_centers = [index + 0.5 for index in range(len(labels))]
    heatmap.set_xticks(alphabet_centers, short_names, rotation=30, ha="right")
    heatmap.set_yticks(row_centers, labels)
    heatmap.set_title("(b) Net correct by alphabet (40 queries each)", loc="left")
    colorbar = figure.colorbar(heat, ax=heatmap, shrink=0.83, label="Net correct")
    colorbar.solids.set_rasterized(False)
    save_figure(figure, output_dir, "fig16_paired_lake_results")
    return comparisons


def render_error_examples(runs: dict[str, Run], data_dir: Path, output_dir: Path) -> list[dict]:
    """用原始 PNG 展示改对、改错及共同错误各一题，按测试顺序选例。
    Args:
        runs (dict[str, Run]): 加载的运行记录。
        data_dir (Path): 包含原始图片的目录。
        output_dir (Path): 输出目录。
    Returns:
        list[dict]: 绘图结果。
    """
    trials_task2 = runs["Task 2"].read_predictions()["trials"]
    trials_task3 = runs["Task 3 B"].read_predictions()["trials"]
    episode_file = files("omniglot_learning.common").joinpath("lake_test_episodes.json")
    episode_data = json.loads(episode_file.read_text(encoding="utf-8"))
    episodes = {}
    for episode in episode_data["runs"]:
        episodes[episode["run"]] = episode

    # 从发生该变化最多的字母表取第一道题，三行均使用相同的选择规则。
    categories = ((False, True, "Recovered"), (True, False, "Regressed"), (False, False, "Both wrong"))
    figure, axes = plt.subplots(3, 4, figsize=(WIDTH, 4.65), layout="constrained")
    results = []
    for row, (correct_task2, correct_task3, status) in enumerate(categories):
        matching = []
        for trial2, trial3 in zip(trials_task2, trials_task3, strict=True):
            if (trial2["correct"], trial3["correct"]) == (correct_task2, correct_task3):
                matching.append((trial2, trial3))
        counts = Counter()
        for trial2, _ in matching:
            counts[trial2["alphabet"]] += 1
        if not counts:
            # 新训练可能没有某类逐题变化，图中直接标明该类计数为零。
            for axis in axes[row]:
                axis.axis("off")
            axes[row, 1].text(0.5, 0.5, f"{status} · 0 queries", ha="center")
            continue
        alphabet = counts.most_common(1)[0][0]
        trial2, trial3 = next(pair for pair in matching if pair[0]["alphabet"] == alphabet)
        episode = episodes[trial2["run"]]
        support_paths = episode["support_paths"]
        if Path(support_paths[trial2["target"]]).parent.name != Path(trial2["query_path"]).parent.name:
            raise ValueError(f"参考图与查询类别不符：{trial2['query_path']}")
        paths = [trial2["query_path"], support_paths[trial2["target"]],
                 support_paths[trial2["prediction"]], support_paths[trial3["prediction"]]]
        labels = ["Query", "True support", "Task 2 prediction", "Task 3 B prediction"]
        for column, (relative, title) in enumerate(zip(paths, labels, strict=True)):
            axis = axes[row, column]
            with Image.open(data_dir / relative) as image:
                axis.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#b6bfc5")
            if row == 0:
                axis.set_title(title, fontsize=8.5)
            character = Path(relative).parent.name.replace("character", "Class ")
            axis.set_xlabel(character, labelpad=2)
            if column == 0:
                label = f"{status}\n{alphabet.replace('_', ' ')}"
                axis.set_ylabel(label, fontsize=8, rotation=90)
        results.append({
            "status": status, "alphabet": alphabet, "episode": trial2["run"],
            "paths": paths,
            "task2_true_distance": trial2["distances"][trial2["target"]],
            "task2_choice_distance": trial2["distances"][trial2["prediction"]],
            "task3_true_distance": trial3["distances"][trial3["target"]],
            "task3_choice_distance": trial3["distances"][trial3["prediction"]],
        })
    save_figure(figure, output_dir, "fig17_original_glyph_errors")
    return results


def render(runs: dict[str, Run], data_dir: Path, output_dir: Path) -> dict:
    """生成主结果与代表错例，并返回可审计的原始计数。
    Args:
        runs (dict[str, Run]): 加载的运行记录。
        data_dir (Path): 包含原始图片的目录。
        output_dir (Path): 输出目录。
    Returns:
        dict: 绘图结果。
    """
    dataset = describe_dataset(data_dir)
    main_runs = {}
    for label, keys in MAIN_RUNS.items():
        main_runs[label] = _find_report_run(runs, *keys)
    baselines = {42: main_runs["Task 2"], 43: _find_report_run(runs, *T2_43)}
    paired = []
    for (seed, sampling), keys in PAIRED_RUNS.items():
        candidate = _find_report_run(runs, *keys)
        paired.append((seed, sampling, baselines[seed], candidate))
    return_value = {
        "dataset": dataset,
        "splits": plot_protocols(main_runs["Task 4-I"], main_runs["Task 4-II"], dataset, output_dir),
        "main_runs": plot_main_comparison(main_runs, output_dir),
        "paired_task2_task3": plot_paired_results(paired, output_dir),
        "glyph_cases": render_error_examples(main_runs, data_dir, output_dir),
    }
    return return_value
