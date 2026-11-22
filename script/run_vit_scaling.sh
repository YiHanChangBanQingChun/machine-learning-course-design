#!/bin/bash
# 依次比较更深的编码器、延长训练和更密的 token 网格。
set -e -o pipefail

usage() {
    printf '%s\n' \
        '用法：bash script/run_vit_scaling.sh [--baseline-run 目录] [--evaluate]' \
        '默认复用已完成 200 轮的卷积入口＋平均读出＋平移归档，运行三组验证对照。' \
        '--evaluate 仅对验证优选组执行正式测试和制图。' \
        '可通过 OMNIGLOT_PYTHON 指定已安装项目依赖的 Python。'
}

script_dir="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$script_dir/.." && pwd)"
baseline_run="runs/task-cnn/transformer_conv_mean_pool-translation/closed-set_20261121-235025"
evaluate_winner=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --baseline-run)
            if [ "$#" -lt 2 ] || [ -z "$2" ] || [[ "$2" == --* ]]; then
                usage >&2
                exit 2
            fi
            baseline_run="$2"
            shift 2
            ;;
        --evaluate)
            evaluate_winner=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf '未知参数 %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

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

# 从当前项目加载源码，四组均使用已有的 ±1 像素训练平移方案。
unset PYTHONHOME
export PYTHONPATH="$project_root/src"
config_dir="configs/task-cnn"
configs=(
    "$config_dir/transformer_conv_mean_pool.toml"
    "$config_dir/transformer_conv_mean_pool_depth6.toml"
    "$config_dir/transformer_conv_mean_pool_300epochs.toml"
    "$config_dir/transformer_conv_mean_pool_grid14.toml"
)
changes=("" architecture training_budget architecture)

run_vit() {
    "$experiment_python" -u -m omniglot_learning.task_cnn.cli "$@"
}

# 起跑前检查已有基线、延长训练所需检查点和三份候选配置。
"$experiment_python" - "$baseline_run" "${configs[@]}" <<'PY'
import json
from pathlib import Path
import sys

import torch

from omniglot_learning.task_cnn.comparison import compare_validation
from omniglot_learning.task_cnn.config import load_backbone_comparison_config

project_root = Path.cwd()
baseline = Path(sys.argv[1])
expected = load_backbone_comparison_config(Path(sys.argv[2]), project_root, recipe="translation").snapshot()
archived = json.loads((baseline / "config.json").read_text(encoding="utf-8"))
fields = ("architecture", "protocol", "embedding_dim", "seed", "training", "amp", "augmentation", "optimizer")
for name in fields:
    if archived.get(name) != expected.get(name):
        raise SystemExit(f"基线归档与预设不匹配：{name}")
compare_validation(baseline, baseline)
state = torch.load(baseline / "checkpoint.pt", map_location="cpu", weights_only=True)
max_epochs = expected["training"]["max_epochs"]
if state.get("stop_reason") != "max_epochs" or len(state.get("history", [])) != max_epochs:
    raise SystemExit("延长训练的基线需要跑满原轮次上限")

# 除预设声明的对照变量外，各组保留相同设置。运行目录由各预设单独指定。
allowed_changes = ("architecture", "training", "architecture")
for config_name, allowed in zip(sys.argv[3:], allowed_changes, strict=True):
    config = load_backbone_comparison_config(Path(config_name), project_root, recipe="translation").snapshot()
    expected_variant = expected.copy()
    if allowed == "training":
        expected_variant["training"] = expected["training"].copy()
        expected_variant["training"]["max_epochs"] = 300
    elif config["architecture"] == expected["architecture"]:
        raise SystemExit(f"结构候选需要指定不同架构：{config_name}")
    else:
        expected_variant["architecture"] = config["architecture"]
    for name in fields:
        if config.get(name) != expected_variant.get(name):
            raise SystemExit(f"候选配置存在非预期差异：{config_name}，{name}")
PY

train_log="$(mktemp "${TMPDIR:-/tmp}/omniglot-vit-scaling.XXXXXX")"
trap 'rm -f "$train_log"' EXIT

train_variant() {
    local config_path="$1"
    shift
    local run_dir

    printf '\n开始训练  %s\n' "$config_path" >&2
    # 逐轮输出保留在终端，验证只取本次训练打印的目录。
    if ! run_vit --config "$config_path" --recipe translation train "$@" 2>&1 | tee "$train_log" >&2; then
        return 1
    fi
    run_dir="$(sed -n 's/^run_dir=//p' "$train_log")"
    if [ -z "$run_dir" ] || [[ "$run_dir" == *$'\n'* ]] || [ ! -f "$run_dir/validation.json" ]; then
        printf '无法确认本次训练的唯一验证归档 %s\n' "$run_dir" >&2
        return 1
    fi
    printf '%s\n' "$run_dir"
}

run_dirs=("$baseline_run")
for index in 1 2 3; do
    # 延长训练从基线的第 200 轮接续，写入新的带时间戳目录。
    if [ "${changes[$index]}" = training_budget ]; then
        run_dir="$(train_variant "${configs[$index]}" --extend-from "$baseline_run")"
    else
        run_dir="$(train_variant "${configs[$index]}")"
    fi
    run_vit --run-dir "$run_dir" compare-validation --baseline-run "$baseline_run" --change "${changes[$index]}"
    run_dirs+=("$run_dir")
done

# 依据验证正确数选择优胜组，并列时优先保留列表中靠前的组。
winner_index="$("$experiment_python" - "${run_dirs[@]}" <<'PY'
import json
from pathlib import Path
import sys

best_index = 0
best_correct = -1
for index, run_path in enumerate(sys.argv[1:]):
    path = Path(run_path) / "validation.json"
    correct = json.loads(path.read_text(encoding="utf-8"))["correct"]
    if correct > best_correct:
        best_index = index
        best_correct = correct
print(best_index)
PY
)"
winner_run="${run_dirs[$winner_index]}"
printf '\n验证优选  %s\n' "$winner_run"
if [ "$evaluate_winner" = true ]; then
    run_vit --config "${configs[$winner_index]}" --recipe translation --run-dir "$winner_run" evaluate
    run_vit --config "${configs[$winner_index]}" --recipe translation --run-dir "$winner_run" figures
fi
