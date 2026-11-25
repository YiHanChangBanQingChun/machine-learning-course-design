"""从正式测试归档计算准确率区间和配对检验，无需重新评估模型。"""

from collections import Counter
import json
import math
from pathlib import Path
from statistics import NormalDist


def wilson_interval(correct: int, total: int) -> tuple[float, float]:
    """用二项比例的 Wilson 得分公式计算 95% 区间。
    
    Args:
        correct (int): 正确预测的数量。
        total (int): 测试样本总数。

    Returns:
        tuple[float, float]: 置信区间的下限和上限，
            取值范围为 [0.0, 1.0]。
    
    """
    z = NormalDist().inv_cdf(0.975)
    proportion = correct / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    variance = proportion * (1 - proportion) / total
    half_width = z * math.sqrt(variance + z_squared / (4 * total * total)) / denominator
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return lower, upper


def exact_mcnemar(gains: int, losses: int) -> tuple[float | None, float]:
    """对判定变化的样本施加二项零假设，计算双侧精确 p 值。
    
    Args:
        gains (int): 从错误到正确的样本数。
        losses (int): 从正确到错误的样本数。

    Returns:
        tuple[float | None, float]: 双侧精确 p 值和它的以 10 为底的对数。
        当 p 值小于浮点数表示范围时，返回 None 作为 p 值，并保留它的数量级。
    """
    discordant = gains + losses
    tail = sum(math.comb(discordant, count) for count in range(min(gains, losses) + 1))
    numerator = 2 * tail
    denominator = 2 ** discordant
    p_value = min(1.0, numerator / denominator)
    if p_value > 0:
        log10_p = math.log10(p_value)
        return p_value, log10_p
    # 闭集样本较多时，极小 p 值可能超过浮点数表示范围，保留它的数量级。
    log10_p = math.log10(numerator) - discordant * math.log10(2)
    return None, log10_p


def alphabet_permutation(deltas: list[int]) -> float:
    """以字母表为单位互换两模型，计算总正确数差异的双侧 p 值。

    同字母表内的差值一起翻转。累计每个可能总差值出现的次数，
    与直接枚举所有符号组合等价，也适用于有 50 个字母表的闭集。

    Args:
        deltas (list[int]): 每个字母表的正确数差值，正数表示候选模型比基线模型更好。

    Returns:
        float: 双侧精确 p 值。
    """
    observed = abs(sum(deltas))
    frequencies = Counter({0: 1})
    for delta in deltas:
        updated = Counter()
        for total, count in frequencies.items():
            updated[total + delta] += count
            updated[total - delta] += count
        frequencies = updated
    tail = sum(count for total, count in frequencies.items() if abs(total) >= observed)
    sign_combinations = 2 ** len(deltas)
    p_value = tail / sign_combinations
    return p_value


def read_trials(run_dir: Path) -> tuple[str, list[tuple[tuple, str, bool]]]:
    """检查归档计数，保留逐题匹配键、字母表及答对状态。
    
    Args:
        run_dir (Path): 测试归档的路径。

    Returns:
        tuple[str, list[tuple[tuple, str, bool]]]: 测试协议（one-shot 或 closed-set）和逐题结果列表，
            每题包含唯一标识符、字母表和答对状态。
    """
    prediction_file = run_dir / "predictions.json"
    predictions = json.loads(prediction_file.read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    trials = predictions["trials"]
    if len(trials) != metrics["trial_count"] or not trials:
        raise ValueError(f"测试条数与指标记录不符：{run_dir}")

    closed_set = "image_path" in trials[0]
    protocol = "one-shot"
    accuracy_key = "one_shot_accuracy"
    if closed_set:
        protocol = "closed-set"
        accuracy_key = "accuracy"
    results = []
    image_paths = set()
    for trial in trials:
        target = trial["target"]
        prediction = trial["prediction"]
        if closed_set:
            image_path = trial["image_path"]
            alphabet = trial["target_class"].split("/", 1)[0]
            identity = (image_path, target, trial["target_class"])
            predicted_correct = trial["predicted_class"] == trial["target_class"]
            if (target == prediction) != predicted_correct:
                raise ValueError(f"类别编号与名称的判定不一致：{image_path}")
        else:
            image_path = trial["query_path"]
            alphabet = trial["alphabet"]
            identity = (
                trial["run"], alphabet, image_path, trial["query_drawer"], trial["support_drawer"],
                tuple(trial["support_indices"]), tuple(trial["support_classes"]), target,
            )
            if "distances" in trial:
                distances = trial["distances"]
                chosen_index = min(range(len(distances)), key=distances.__getitem__)
            else:
                probabilities = trial["probabilities"]
                chosen_index = max(range(len(probabilities)), key=probabilities.__getitem__)
            if prediction != chosen_index:
                raise ValueError(f"预测位置与候选分数不一致：{image_path}")
        correct = trial["correct"]
        if image_path in image_paths or not isinstance(correct, bool) or correct != (prediction == target):
            raise ValueError(f"测试图重复或答对标志不一致：{image_path}")
        image_paths.add(image_path)
        results.append((identity, alphabet, correct))

    correct = sum(trial[2] for trial in results)
    if correct != metrics["correct"] or not math.isclose(correct / len(results), metrics[accuracy_key]):
        raise ValueError(f"逐题答对数或准确率与汇总记录不符：{run_dir}")
    return protocol, results


def compare_runs(baseline: Path, candidate: Path) -> dict:
    """逐题核对测试身份与顺序，再报告同题的变化和分字母表检验。
    
    Args:
        baseline (Path): 基线模型的测试归档。
        candidate (Path): 候选模型的测试归档。

    Returns:
        dict: 两组归档的比较结果，包括总体准确率、Wilson 区间、McNemar 检验和字母表置换检验。
    """
    base_protocol, base_trials = read_trials(baseline)
    new_protocol, new_trials = read_trials(candidate)
    if base_protocol != new_protocol or len(base_trials) != len(new_trials):
        raise ValueError("两组归档必须使用相同的测试协议和题数")

    gains = 0
    losses = 0
    deltas = Counter()
    for base_trial, new_trial in zip(base_trials, new_trials):
        base_identity, alphabet, base_correct = base_trial
        new_identity, _, new_correct = new_trial
        if base_identity != new_identity:
            raise ValueError(f"查询、候选顺序或正确类别不同：{base_identity}")
        gains += int(new_correct and not base_correct)
        losses += int(base_correct and not new_correct)
        deltas[alphabet] += int(new_correct) - int(base_correct)

    total = len(base_trials)
    base_correct = sum(trial[2] for trial in base_trials)
    new_correct = sum(trial[2] for trial in new_trials)
    mcnemar_p, mcnemar_log10_p = exact_mcnemar(gains, losses)
    baseline_interval = wilson_interval(base_correct, total)
    candidate_interval = wilson_interval(new_correct, total)
    delta_percentage_points = 100 * (gains - losses) / total
    alphabet_p = alphabet_permutation(list(deltas.values()))
    sorted_deltas = dict(sorted(deltas.items()))
    comparison = {
        "protocol": base_protocol,
        "total": total,
        "baseline_correct": base_correct,
        "candidate_correct": new_correct,
        "baseline_wilson_95": baseline_interval,
        "candidate_wilson_95": candidate_interval,
        "delta_percentage_points": delta_percentage_points,
        "wrong_to_right": gains,
        "right_to_wrong": losses,
        "mcnemar_exact_p": mcnemar_p,
        "mcnemar_exact_log10_p": mcnemar_log10_p,
        "alphabet_permutation_p": alphabet_p,
        "delta_correct_by_alphabet": sorted_deltas,
    }
    return comparison
