#!/bin/bash
# 补齐课程版种子对照，每组依次训练、正式测试和制图。
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
default_python="$HOME/miniconda3/envs/omniglot/bin/python"
if [ ! -x "$default_python" ]; then
    default_python=python
fi
experiment_python="${OMNIGLOT_PYTHON:-$default_python}"

unset PYTHONHOME
export PYTHONPATH="$project_root/src"
export MPLBACKEND=Agg

mode="${1:-}"
case "$mode" in
    "") batch_dir="runs/course-seed-repeat" ;;
    task2-cross-drawer) batch_dir="runs/task2-cross-drawer-repeat" ;;
    task2-margin-grid) batch_dir="runs/task2-margin-grid-repeat" ;;
    task4-closed-set) batch_dir="runs/task4-closed-set-repeat" ;;
    *) printf '未知复测模式 %s\n' "$mode" >&2; exit 2 ;;
esac
mkdir -p "$batch_dir"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$project_root/$batch_dir/matplotlib}"
mkdir -p "$MPLCONFIGDIR"
if ! mkdir "$batch_dir/.running"; then
    printf '该批实验已有运行锁，请先确认没有正在执行的批次。\n' >&2
    exit 1
fi
trap 'rmdir "$batch_dir/.running"' EXIT

# 历史基线在 Mac MPS FP32 上训练，复测沿用同一设备和精度。
"$experiment_python" -c 'import torch; torch.zeros(1, device="mps")'

# 配置保留既有基线的训练参数，仅覆盖种子、归档位置和明确指定 MPS。
# 同一组合的日志用于定位检查点，重新运行脚本可继续中断的批次。
run_one() {
    local job_name="$1"
    local task="$2"
    local template="$3"
    local seed="$4"
    shift 4

    local job_dir="$batch_dir/$job_name"
    local config_path="$job_dir/config.toml"
    local run_dir=''
    local module="omniglot_learning.$task.cli"
    mkdir -p "$job_dir"
    sed \
        -e "s|^run_dir = .*|run_dir = \"$job_dir/model\"|" \
        -e "s/^seed = .*/seed = $seed/" \
        -e 's/^device = .*/device = "mps"/' \
        "$template" > "$config_path"

    if [ -f "$job_dir/train.log" ]; then
        run_dir="$(sed -n 's/^run_dir=//p' "$job_dir/train.log" | tail -n 1)"
    fi
    if [ -f "$job_dir/complete" ]; then
        test -s "$run_dir/metrics.json"
        test -s "$run_dir/predictions.json"
        test -s "$run_dir/figures/training_curves.svg"
        printf '已完成  %s  %s\n' "$job_name" "$run_dir"
        return
    fi

    printf '\n开始  %s  seed=%s\n' "$job_name" "$seed"
    if [ -n "$run_dir" ] && [ -f "$run_dir/checkpoint.pt" ]; then
        # 已达到停止条件的检查点在 resume 时会立即返回。
        "$experiment_python" -u -m "$module" --config "$config_path" "$@" \
            --run-dir "$run_dir" train --resume 2>&1 | tee -a "$job_dir/train.log"
    else
        "$experiment_python" -u -m "$module" --config "$config_path" "$@" \
            train 2>&1 | tee -a "$job_dir/train.log"
    fi
    run_dir="$(sed -n 's/^run_dir=//p' "$job_dir/train.log" | tail -n 1)"
    test -n "$run_dir"
    test -s "$run_dir/validation.json"

    "$experiment_python" -u -m "$module" --config "$config_path" "$@" \
        --run-dir "$run_dir" evaluate 2>&1 | tee "$job_dir/evaluate.log"
    "$experiment_python" -u -m "$module" --config "$config_path" "$@" \
        --run-dir "$run_dir" figures 2>&1 | tee "$job_dir/figures.log"
    touch "$job_dir/complete"
}

# 方式 2 的 seed 42 两档归档已完成，这里成对补齐另两个种子。
if [ "$mode" = task4-closed-set ]; then
    for seed in 43 44; do
        run_one "seed$seed-wd-1e-4" task4 configs/task4/course.toml "$seed" --protocol closed-set
        run_one "seed$seed-wd-5e-4" task4 script/script-cfg/task4_course_wd_5e-4.toml "$seed" --protocol closed-set
    done
    exit 0
fi

# seed 42 的完整网格及 seed 43、44 的两个无增强 1.5 间隔已归档。
# 此模式只补齐剩余 14 组，沿用原预设中的采样预算、增强与优化参数。
if [ "$mode" = task2-margin-grid ]; then
    for scheme in 30k 90k 30k_affine; do
        config_path="script/script-cfg/task2_course_${scheme}.toml"
        for seed in 43 44; do
            for margin in 0.5 1.0 1.5; do
                if [ "$scheme" != 30k_affine ] && [ "$margin" = 1.5 ]; then
                    continue
                fi
                run_one "${scheme}-seed${seed}-margin-${margin}" task2 "$config_path" "$seed" --margin "$margin"
            done
        done
    done
    exit 0
fi

# 跨编号对照沿用三个已归档的 30k、间隔 1.5 基线。
if [ "$mode" = task2-cross-drawer ]; then
    for seed in 42 43 44; do
        run_one "seed$seed" task2 script/script-cfg/task2_course_30k.toml "$seed" \
            --margin 1.5 --train-cross-drawer-negatives
    done
    exit 0
fi

# seed 42 三个对照均已归档，任务 3 的 seed 43 两个间隔也已归档。
# 新增种子在固定的 Lake 400 题上测试，训练及验证采样按已有接口取各自种子。
for seed in 43 44; do
    run_one "task2-seed$seed-30k" task2 script/script-cfg/task2_course_30k.toml "$seed" --margin 1.5
    run_one "task2-seed$seed-90k" task2 script/script-cfg/task2_course_90k.toml "$seed" --margin 1.5
done

run_one task3-seed44-margin-0.2 task3 configs/task3/course.toml 44 --margin 0.2
run_one task3-seed44-margin-0.5 task3 configs/task3/course.toml 44 --margin 0.5

for seed in 43 44; do
    run_one "task4-seed$seed-wd-1e-4" task4 configs/task4/course.toml "$seed" --protocol one-shot
    run_one "task4-seed$seed-wd-5e-4" task4 script/script-cfg/task4_course_wd_5e-4.toml "$seed" --protocol one-shot
done

# 在项目根目录运行 bash script/run_course_seed_repeat.sh。
# 补跑任务 2 跨编号组用 bash script/run_course_seed_repeat.sh task2-cross-drawer。
# 补齐任务 2 间隔网格用 bash script/run_course_seed_repeat.sh task2-margin-grid。
# 补齐任务 4 方式 2 用 bash script/run_course_seed_repeat.sh task4-closed-set。
# 若已激活其它环境，可用 OMNIGLOT_PYTHON 指向该环境的 Python。
