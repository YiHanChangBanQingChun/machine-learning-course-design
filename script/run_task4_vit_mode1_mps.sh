#!/bin/bash
# 任务 4 方式 1：81×81 ViT 分类训练 + 新字符最近邻评估（Mac M5）。
set -e -o pipefail

usage() {
    printf '%s\n' \
        '用法：bash script/run_task4_vit_mode1_mps.sh [stage]' \
        'stage：all（默认，训练→测试→制图）、train、evaluate、figures、resume。' \
        '配置：configs/task-t/one-shot_vit81_unshuffle_affine.toml。' \
        '归档：runs/task4/vit81-one-shot-unshuffle-affine/one-shot_*/。' \
        '可用 OMNIGLOT_PYTHON 指定解释器，OMNIGLOT_DEVICE 覆盖设备（默认 mps）。'
}

script_dir="$(cd "$(dirname "$0")" && pwd)"
source "$script_dir/experiment_lib.sh"
init_experiment_environment
stage="${1:-all}"
device="${OMNIGLOT_DEVICE:-mps}"
config="configs/task-t/one-shot_vit81_unshuffle_affine.toml"

case "$stage" in
    -h|--help) usage; exit 0 ;;
    all|train|evaluate|figures|resume) ;;
    *) printf '未知阶段 %s\n' "$stage" >&2; usage >&2; exit 2 ;;
esac

run_cli() {
    "$experiment_python" -m omniglot_learning.task_t.one_shot_cli \
        --config "$config" --device "$device" "$@"
}

case "$stage" in
    train) run_cli train ;;
    resume) run_cli train --resume ;;
    evaluate) run_cli evaluate ;;
    figures) run_cli figures ;;
    all)
        run_cli train
        run_cli evaluate
        run_cli figures
        ;;
esac
