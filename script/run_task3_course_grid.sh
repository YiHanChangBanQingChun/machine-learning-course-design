#!/bin/bash
# 顺序运行任务 3 的课程版间隔对照。每组完成训练、测试和制图后再继续。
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

# 复用 seed 42 已完成的两组，只补跑第三个间隔。
run_dirs=(
    "runs/task3_course_20261120-190435"
    "runs/task3_course-margin-0.5_20261120-191406"
)

# 临时日志用于提取训练实际创建的目录。退出脚本时移除此临时文件。
train_log="$(mktemp "${TMPDIR:-/tmp}/omniglot-task3-grid.XXXXXX")"
trap 'rm -f "$train_log"' EXIT

# 参数 1 为种子对应的 TOML，参数 2 为三元组间隔。三阶段共用同一归档。
run_triplet() {
    local config_path="$1"
    local margin="$2"
    local run_dir

    printf '\n开始训练  %s  margin=%s\n' "$(basename "$config_path")" "$margin"
    "$experiment_python" -u -m omniglot_learning.task3.cli \
        --config "$config_path" --margin "$margin" train 2>&1 | tee "$train_log"
    run_dir="$(sed -n 's/^run_dir=//p' "$train_log")"
    if [ -z "$run_dir" ] || [ ! -f "$run_dir/validation.json" ]; then
        printf '未找到本次运行的验证结果 %s\n' "$run_dir" >&2
        exit 1
    fi

    printf '\n开始测试  %s\n' "$run_dir"
    "$experiment_python" -u -m omniglot_learning.task3.cli \
        --config "$config_path" --margin "$margin" --run-dir "$run_dir" evaluate
    printf '\n开始制图  %s\n' "$run_dir"
    "$experiment_python" -u -m omniglot_learning.task3.cli \
        --config "$config_path" --margin "$margin" --run-dir "$run_dir" figures
    run_dirs+=("$run_dir")
}

seed42_config="$config_dir/task3_course_seed42.toml"
seed43_config="$config_dir/task3_course_seed43.toml"

# 如需重跑两组 seed 42 基线，取消下面三行的注释，使用新运行参与汇总。
# run_dirs=()
# run_triplet "$seed42_config" 0.2
# run_triplet "$seed42_config" 0.5
for run_dir in "${run_dirs[@]}"; do
    for filename in config.json validation.json metrics.json; do
        if [ ! -f "$run_dir/$filename" ]; then
            printf '缺少 seed 42 基线记录 %s\n' "$run_dir/$filename" >&2
            exit 1
        fi
    done
done

run_triplet "$seed42_config" 0.75
run_triplet "$seed43_config" 0.2
run_triplet "$seed43_config" 0.5
run_triplet "$seed43_config" 0.75

# 训练和验证采样随 seed 变化，汇总时在各个种子内比较间隔。
"$experiment_python" -u - "${run_dirs[@]}" <<'PY'
import json
from pathlib import Path
import sys

validation_by_seed = {}
print("\n任务 3 间隔对照")
for path in sys.argv[1:]:
    run_dir = Path(path)
    config = json.loads((run_dir / "config.json").read_text())
    validation = json.loads((run_dir / "validation.json").read_text())
    test = json.loads((run_dir / "metrics.json").read_text())
    seed = config["seed"]
    margin = config["margin"]
    validation_correct = validation["correct"]
    validation_by_margin = validation_by_seed.setdefault(seed, {})
    validation_by_margin[margin] = validation_correct
    print(
        f"seed={seed} margin={margin:g} epoch={validation['best_epoch']} "
        f"val={validation_correct}/{validation['trial_count']} "
        f"test={test['correct']}/{test['trial_count']}  {run_dir}"
    )

print("\n同一种子内的验证答对数变化")
for seed, correct in sorted(validation_by_seed.items()):
    first_difference = correct[0.5] - correct[0.2]
    second_difference = correct[0.75] - correct[0.5]
    print(f"seed={seed}  0.2→0.5 {first_difference:+d}  0.5→0.75 {second_difference:+d}")
PY

# 在项目根目录的 macOS 终端运行。
# chmod +x script/run_task3_course_grid.sh
# ./script/run_task3_course_grid.sh
# 也可直接运行 bash script/run_task3_course_grid.sh
