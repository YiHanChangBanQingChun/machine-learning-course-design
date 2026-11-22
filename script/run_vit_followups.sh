#!/bin/bash
# 依次对照卷积入口的三种读出，再在同一个优选结构上比较两种独立训练方案。
set -e -o pipefail

usage() {
    printf '%s\n' \
        '用法：bash script/run_vit_followups.sh [--baseline-run 目录] [--evaluate]' \
        '默认复用已有卷积入口＋CLS 归档，完成四组训练与验证对照。' \
        '--evaluate 仅给验证优选组做正式测试并制图。' \
        '可用 OMNIGLOT_PYTHON 指定已安装项目依赖的 Python。'
}

script_dir="$(cd "$(dirname "$0")" && pwd)"
project_root="$(cd "$script_dir/.." && pwd)"
baseline_run="runs/task-cnn/transformer_conv_stem/closed-set_20261121-212134"
evaluate_winner=false
while [ "$#" -gt 0 ]; do
    case "$1" in
        --baseline-run)
            if [ "$#" -lt 2 ] || [[ "$2" == --* ]]; then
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

# 直接使用指定环境的解释器，同时从当前项目的 src 加载代码。
unset PYTHONHOME
export PYTHONPATH="$project_root/src"
config_dir="configs/task-cnn"
cls_config="$config_dir/transformer_conv_stem.toml"
mean_config="$config_dir/transformer_conv_mean_pool.toml"
seq_config="$config_dir/transformer_conv_seq_pool.toml"

run_vit() {
    "$experiment_python" -u -m omniglot_learning.task_cnn.cli "$@"
}

# 起跑前核对基线身份和验证归档，避免训练结束才发现基线协议或配置不匹配。
"$experiment_python" - "$baseline_run" "$cls_config" <<'PY'
import json
from pathlib import Path
import sys

from omniglot_learning.task_cnn.comparison import compare_validation
from omniglot_learning.task_cnn.config import load_backbone_comparison_config

run_dir = Path(sys.argv[1])
config_path = Path(sys.argv[2])
archived_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
expected_config = load_backbone_comparison_config(config_path, Path.cwd()).snapshot()
for name in ("architecture", "protocol", "embedding_dim", "seed", "training", "amp"):
    if archived_config.get(name) != expected_config[name]:
        raise SystemExit(f"卷积入口＋CLS 基线与预设不匹配：{name}")
if "augmentation" in archived_config or "optimizer" in archived_config:
    raise SystemExit("卷积入口＋CLS 基线需要使用无增强的原 SGD 方案")
compare_validation(run_dir, run_dir)
PY

train_log="$(mktemp "${TMPDIR:-/tmp}/omniglot-vit-followups.XXXXXX")"
trap 'rm -f "$train_log"' EXIT

train_variant() {
    local config_path="$1"
    local recipe="${2:-}"
    local run_dir
    local -a options=(--config "$config_path")
    if [ -n "$recipe" ]; then
        options+=(--recipe "$recipe")
    fi

    printf '\n开始训练  %s  %s\n' "$config_path" "${recipe:-SGD}" >&2
    # 保持终端实时显示；将本次 CLI 打印的目录交给后续命令，避免取到其他运行。
    if ! run_vit "${options[@]}" train 2>&1 | tee "$train_log" >&2; then
        return 1
    fi
    run_dir="$(sed -n 's/^run_dir=//p' "$train_log")"
    if [ -z "$run_dir" ] || [[ "$run_dir" == *$'\n'* ]] || [ ! -f "$run_dir/validation.json" ]; then
        printf '无法确认本次训练的唯一验证归档 %s\n' "$run_dir" >&2
        return 1
    fi
    printf '%s\n' "$run_dir"
}

compare_validation() {
    local candidate_run="$1"
    local control_run="$2"
    local change="$3"
    run_vit --run-dir "$candidate_run" compare-validation --baseline-run "$control_run" --change "$change"
}

pick_best() {
    # 择优只用验证正确数。并列时保留参数列表中较早的组，优先采用已有方案。
    "$experiment_python" - "$@" <<'PY'
import json
from pathlib import Path
import sys

best_run = None
best_correct = -1
for run_path in sys.argv[1:]:
    validation_path = Path(run_path) / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    correct = validation["correct"]
    if correct > best_correct:
        best_run = run_path
        best_correct = correct
print(best_run)
PY
}

mean_run="$(train_variant "$mean_config")"
compare_validation "$mean_run" "$baseline_run" architecture
seq_run="$(train_variant "$seq_config")"
compare_validation "$seq_run" "$mean_run" architecture

# 在三种卷积入口结构中选一个。两种训练方案都使用这一份干净 SGD 归档作基线。
clean_run="$(pick_best "$baseline_run" "$mean_run" "$seq_run")"
case "$clean_run" in
    "$baseline_run") winner_config="$cls_config" ;;
    "$mean_run") winner_config="$mean_config" ;;
    "$seq_run") winner_config="$seq_config" ;;
esac
printf '\n验证选中的结构  %s\n' "$clean_run"

translation_run="$(train_variant "$winner_config" translation)"
compare_validation "$translation_run" "$clean_run" translation
adamw_run="$(train_variant "$winner_config" adamw)"
compare_validation "$adamw_run" "$clean_run" optimizer

winner_run="$(pick_best "$clean_run" "$translation_run" "$adamw_run")"
printf '\n最终验证优选  %s\n' "$winner_run"
if [ "$evaluate_winner" = true ]; then
    options=(--config "$winner_config" --run-dir "$winner_run")
    case "$winner_run" in
        "$translation_run") options+=(--recipe translation) ;;
        "$adamw_run") options+=(--recipe adamw) ;;
    esac
    run_vit "${options[@]}" evaluate
    run_vit "${options[@]}" figures
fi

# 在项目根目录运行。用 bash 启动时无需修改文件权限。
# bash script/run_vit_followups.sh
# bash script/run_vit_followups.sh --evaluate
# 如需直接运行，可先执行 chmod +x script/run_vit_followups.sh。
