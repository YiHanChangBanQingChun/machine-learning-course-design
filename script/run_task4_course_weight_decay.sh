#!/bin/bash
# 顺序执行任务 4 的两个正则化对照。每次训练结束后立即测试和制图。
set -e -o pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$script_dir/.." && pwd)"
config_dir="$script_dir/script-cfg"
cd "$project_root"

default_python="$HOME/miniconda3/envs/omniglot/bin/python"
if [ ! -x "$default_python" ]; then
    default_python=python
fi
experiment_python="${OMNIGLOT_PYTHON:-$default_python}"
if ! command -v "$experiment_python" >/dev/null; then
    printf '找不到 Omniglot 的 Python %s\n' "$experiment_python" >&2
    exit 1
fi

unset PYTHONHOME
export PYTHONPATH="$project_root/src"

# 将两个已完成的 weight_decay=1e-4 归档加入各自的对照。
run_dirs=(
    "runs/task4/course/one-shot_20261120-194249"
    "runs/task4/course/closed-set_20261120-194248"
)

# 临时日志用于提取训练实际创建的目录。退出脚本时移除此临时文件。
train_log="$(mktemp "${TMPDIR:-/tmp}/omniglot-task4-weight-decay.XXXXXX")"
trap 'rm -f "$train_log"' EXIT

# 参数 1 为训练 TOML，参数 2 为划分协议。三阶段共用同一归档。
run_classifier() {
    local config_path="$1"
    local protocol="$2"
    local run_dir

    printf '\n开始训练  %s  protocol=%s\n' "$(basename "$config_path")" "$protocol"
    "$experiment_python" -u -m omniglot_learning.task4.cli \
        --config "$config_path" --protocol "$protocol" train 2>&1 | tee "$train_log"
    run_dir="$(sed -n 's/^run_dir=//p' "$train_log")"
    if [ -z "$run_dir" ] || [ ! -f "$run_dir/validation.json" ]; then
        printf '未找到本次运行的验证结果 %s\n' "$run_dir" >&2
        exit 1
    fi

    printf '\n开始测试  %s\n' "$run_dir"
    "$experiment_python" -u -m omniglot_learning.task4.cli \
        --config "$config_path" --protocol "$protocol" --run-dir "$run_dir" evaluate
    printf '\n开始制图  %s\n' "$run_dir"
    "$experiment_python" -u -m omniglot_learning.task4.cli \
        --config "$config_path" --protocol "$protocol" --run-dir "$run_dir" figures
    run_dirs+=("$run_dir")
}

# 如需重跑两个 1e-4 基线，取消下面三行的注释，用新运行参与汇总。
# run_dirs=()
# run_classifier "$project_root/configs/task4/course.toml" one-shot
# run_classifier "$project_root/configs/task4/course.toml" closed-set
for run_dir in "${run_dirs[@]}"; do
    for filename in config.json validation.json metrics.json; do
        if [ ! -f "$run_dir/$filename" ]; then
            printf '缺少基线记录 %s\n' "$run_dir/$filename" >&2
            exit 1
        fi
    done
done

regularized_config="$config_dir/task4_course_wd_5e-4.toml"
run_classifier "$regularized_config" one-shot
run_classifier "$regularized_config" closed-set

# 在各自的划分内比较权重衰减。闭集同时列出准确率最佳轮次的验证交叉熵。
"$experiment_python" -u - "${run_dirs[@]}" <<'PY'
import json
from pathlib import Path
import sys

runs_by_protocol = {"one-shot": [], "closed-set": []}
for path in sys.argv[1:]:
    run_dir = Path(path)
    config = json.loads((run_dir / "config.json").read_text())
    validation = json.loads((run_dir / "validation.json").read_text())
    test = json.loads((run_dir / "metrics.json").read_text())
    weight_decay = config["training"]["weight_decay"]
    runs_by_protocol[config["protocol"]].append((run_dir, weight_decay, validation, test))

for protocol, runs in runs_by_protocol.items():
    print(f"\n{protocol} 权重衰减对照")
    best_correct = -1
    for run_dir, weight_decay, validation, test in runs:
        validation_correct = validation["correct"]
        print(
            f"weight_decay={weight_decay:g}  epoch={validation['best_epoch']}  "
            f"val={validation_correct}/{validation['trial_count']} ({validation['accuracy']:.2%})  "
            f"test={test['correct']}/{test['trial_count']} ({test['accuracy']:.2%})  {run_dir}"
        )
        if protocol == "closed-set":
            print(f"该最佳轮次的验证交叉熵 {validation['cross_entropy']:.5f}")
        if validation_correct > best_correct:
            best_correct = validation_correct
            best_weight_decay = weight_decay
            best_run_dir = run_dir
    # 验证答对数并列时保留列表中先出现的基线。
    print(f"按验证准确率选择 weight_decay={best_weight_decay:g}  {best_run_dir}")
PY

# 在项目根目录的 macOS 终端运行。
# chmod +x script/run_task4_course_weight_decay.sh
# ./script/run_task4_course_weight_decay.sh
# 也可直接运行 bash script/run_task4_course_weight_decay.sh
