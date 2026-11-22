#!/bin/bash
# 顺序运行任务 2 的 28×28 网格搜索。每个组合依次训练、测试和制图。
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

# 已完成的 30k 训练归档。以它们的验证结果参与选优。
run_dirs=(
    "runs/task2_course-margin-0.5_20261120-181014"
    "runs/task2_course_20261120-181828"
    "runs/task2_course-margin-1.5_20261120-182519"
)
# 临时日志用于提取训练实际创建的目录。退出脚本时移除此临时文件。
train_log="$(mktemp "${TMPDIR:-/tmp}/omniglot-task2-grid.XXXXXX")"
trap 'rm -f "$train_log"' EXIT

# 参数 1 为方案 TOML。每个间隔依次训练、评估和制图，归档从 train 的输出定位。
train_group() {
    local config_path="$1"
    local margin
    local run_dir
    for margin in 0.5 1.0 1.5; do
        printf '\n开始训练  %s  margin=%s\n' "$(basename "$config_path")" "$margin"
        "$experiment_python" -u -m omniglot_learning.task2.cli \
            --config "$config_path" --margin "$margin" train 2>&1 | tee "$train_log"
        run_dir="$(sed -n 's/^run_dir=//p' "$train_log")"
        if [ -z "$run_dir" ] || [ ! -f "$run_dir/validation.json" ]; then
            printf '未找到本次运行的验证结果 %s\n' "$run_dir" >&2
            exit 1
        fi
        printf '\n开始测试  %s\n' "$run_dir"
        "$experiment_python" -u -m omniglot_learning.task2.cli \
            --config "$config_path" --margin "$margin" --run-dir "$run_dir" evaluate
        printf '\n开始制图  %s\n' "$run_dir"
        "$experiment_python" -u -m omniglot_learning.task2.cli \
            --config "$config_path" --margin "$margin" --run-dir "$run_dir" figures
        run_dirs+=("$run_dir")
    done
}

# 30k 已完成。如需重跑，可取消下方两行的注释，用新运行替换旧基线参与比较。
# run_dirs=()
# train_group "$config_dir/task2_course_30k.toml"
for run_dir in "${run_dirs[@]}"; do
    if [ ! -f "$run_dir/validation.json" ] || [ ! -f "$run_dir/config.json" ]; then
        printf '缺少 30k 基线记录 %s\n' "$run_dir" >&2
        exit 1
    fi
done
train_group "$config_dir/task2_course_90k.toml"
train_group "$config_dir/task2_course_30k_affine.toml"

# 汇总最佳轮的两个验证距离。按答对数选优，平手保留列表中先出现的配置。
"$experiment_python" -u - "${run_dirs[@]}" <<'PY'
import json
from pathlib import Path
import sys

best_correct = -1
print("\n验证汇总（同一最佳轮次的 L2 和 L1）")
for path in sys.argv[1:]:
    run_dir = Path(path).resolve()
    validation = json.loads((run_dir / "validation.json").read_text())
    distances = validation["metrics_by_distance"]
    l2_correct = distances["euclidean"]["correct"]
    l1_correct = distances["manhattan"]["correct"]
    total = validation["trial_count"]
    print(
        f"{run_dir.name}  margin={validation['margin']}  epoch={validation['best_epoch']}  "
        f"L2={l2_correct}/{total}  L1={l1_correct}/{total}"
    )
    if validation["correct"] > best_correct:
        best_correct = validation["correct"]
        best_run_dir = run_dir

print(f"\n验证优胜组 {best_run_dir}")
PY

# 在项目根目录的 macOS 终端运行。
# chmod +x script/run_task2_course_grid.sh
# ./script/run_task2_course_grid.sh
# 也可直接运行 bash script/run_task2_course_grid.sh
