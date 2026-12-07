#!/bin/bash
# 81×81 ViT 优化对照：重排列入口、Kaiming 初始化、随机仿射与更密 token 网格。
set -e -o pipefail

usage() {
    printf '%s\n' \
        '用法：bash script/run_vit81_optimization_mps.sh [--list] [组合 ...]' \
        '默认依次训练、正式测试并出图三个组合。也可只运行指定组合。' \
        '组合：kaiming kaiming-affine unshuffle unshuffle-affine stride2 stride2-affine' \
        '产物写入 runs/reproduction/vit81-opt-mps/，可用 OMNIGLOT_BATCH_DIR 覆盖。' \
        '重跑相同命令会续训未完成的检查点并跳过已完成组合。' \
        '可通过 OMNIGLOT_PYTHON 指定 Python，OMNIGLOT_DEVICE 覆盖设备（默认 mps）。'
}

script_dir="$(cd "$(dirname "$0")" && pwd)"
case_names=(kaiming kaiming-affine unshuffle unshuffle-affine stride2 stride2-affine)
default_cases=(kaiming kaiming-affine unshuffle-affine)

selection=()
for argument in "$@"; do
    case "$argument" in
        --list)
            printf '%s\n' 'kaiming           历史 49 token 入口，Kaiming 初始化，平移 ±3' \
                'kaiming-affine    同一入口，Kaiming 初始化 + 逐轮随机仿射' \
                'unshuffle         3×3 像素重排 + 三卷积，49 token，平移 ±3' \
                'unshuffle-affine  同一重排入口，逐轮随机仿射' \
                'stride2           三次步长 2 卷积，121 token，平移 ±3' \
                'stride2-affine    同一 121 token 入口，逐轮随机仿射'
            exit 0
            ;;
        -h|--help) usage; exit 0 ;;
        all) selection=("${default_cases[@]}") ;;
        *)
            matched=false
            for name in "${case_names[@]}"; do
                if [ "$argument" = "$name" ]; then matched=true; fi
            done
            if [ "$matched" = false ]; then
                printf '未知组合 %s\n' "$argument" >&2; usage >&2; exit 2
            fi
            selection+=("$argument")
            ;;
    esac
done
if [ "${#selection[@]}" -eq 0 ]; then selection=("${default_cases[@]}"); fi

source "$script_dir/experiment_lib.sh"
init_experiment_environment
device="${OMNIGLOT_DEVICE:-mps}"
case "$device" in auto|cpu|mps|cuda) ;; *) printf '不支持的设备 %s\n' "$device" >&2; exit 2 ;; esac
# 先确认设备可用，再占用批次目录。
"$experiment_python" -c 'import sys; from omniglot_learning.common.runtime import select_device; print(select_device(sys.argv[1]))' "$device" >/dev/null

batch_dir="${OMNIGLOT_BATCH_DIR:-runs/reproduction/vit81-opt-mps}"
case "$batch_dir" in /*) ;; *) batch_dir="$project_root/$batch_dir" ;; esac
mkdir -p "$batch_dir"
if ! mkdir "$batch_dir/.running"; then
    printf '批次目录已有运行锁 %s\n' "$batch_dir" >&2
    printf '若确认没有训练在运行，删除该锁目录后重试：rmdir %q\n' "$batch_dir/.running" >&2
    exit 1
fi
trap 'rmdir "$batch_dir/.running"' EXIT

config_for() {
    case "$1" in
        kaiming) printf '%s\n' configs/task-t/transformer81_kaiming.toml ;;
        kaiming-affine) printf '%s\n' configs/task-t/transformer81_kaiming_affine.toml ;;
        unshuffle) printf '%s\n' configs/task-t/transformer81_unshuffle.toml ;;
        unshuffle-affine) printf '%s\n' configs/task-t/transformer81_unshuffle_affine.toml ;;
        stride2) printf '%s\n' configs/task-t/transformer81_stride2.toml ;;
        stride2-affine) printf '%s\n' configs/task-t/transformer81_stride2_affine.toml ;;
        *) return 1 ;;
    esac
}

run_case() {
    local name="$1"
    local config case_dir run_file run_dir
    config="$(config_for "$name")"
    case_dir="$batch_dir/$name"
    run_file="$case_dir/run_dir.txt"
    mkdir -p "$case_dir"
    if [ -f "$case_dir/complete" ]; then
        printf '\n跳过已完成组合  %s\n' "$name" >&2
        return 0
    fi
    printf '\n开始组合  %s  %s\n' "$name" "$config" >&2
    run_dir=""
    if [ -s "$run_file" ]; then run_dir="$(cat "$run_file")"; fi
    if [ -z "$run_dir" ] && [ -f "$case_dir/train.log" ]; then
        # 训练被中断时 run_dir.txt 可能尚未写入，从已有日志恢复本组合的归档。
        run_dir="$(sed -n 's/^run_dir=//p' "$case_dir/train.log" | tail -n 1)"
    fi
    if [ -n "$run_dir" ] && [ -f "$run_dir/checkpoint.pt" ]; then
        printf '续训  %s -> %s\n' "$name" "$run_dir" >&2
        run_omniglot task-t --config "$config" --device "$device" --run-dir "$run_dir" train --resume \
            2>&1 | tee -a "$case_dir/train.log"
    else
        rm -f "$run_file"
        run_omniglot task-t --config "$config" --device "$device" train \
            2>&1 | tee -a "$case_dir/train.log"
        run_dir="$(sed -n 's/^run_dir=//p' "$case_dir/train.log" | tail -n 1)"
        if [ -z "$run_dir" ] || [ ! -s "$run_dir/validation.json" ]; then
            printf '无法确认组合 %s 的验证归档\n' "$name" >&2; return 1
        fi
    fi
    printf '%s\n' "$run_dir" > "$run_file"
    run_omniglot task-t --config "$config" --device "$device" --run-dir "$run_dir" evaluate \
        2>&1 | tee "$case_dir/evaluate.log" >/dev/null
    run_omniglot task-t --config "$config" --run-dir "$run_dir" figures > "$case_dir/figures.log" 2>&1
    touch "$case_dir/complete"
    printf '完成组合  %s\n' "$name" >&2
}

for name in "${selection[@]}"; do run_case "$name"; done

# 汇总各组合的最佳验证与正式测试指标，便于直接比较。
"$experiment_python" - "$batch_dir" <<'PY'
import json
from pathlib import Path
import sys

batch_dir = Path(sys.argv[1])
records = []
# 扫描批次目录内所有已登记归档，单跑一组时也保留此前组合的汇总。
for run_file in sorted(batch_dir.glob('*/run_dir.txt')):
    name = run_file.parent.name
    run_dir = Path(run_file.read_text(encoding='utf-8').strip())
    validation_path = run_dir / 'validation.json'
    if not validation_path.is_file():
        continue
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    metrics_path = run_dir / 'metrics.json'
    metrics = json.loads(metrics_path.read_text(encoding='utf-8')) if metrics_path.is_file() else {}
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    records.append({
        'case': name,
        'run_dir': str(run_dir),
        'architecture': config['architecture'],
        'recipe': {key: config[key] for key in ('augmentation', 'affine', 'optimizer') if key in config},
        'best_epoch': validation.get('best_epoch'),
        'validation_correct': validation['correct'],
        'validation_accuracy': validation['accuracy'],
        'test_correct': metrics.get('correct'),
        'test_accuracy': metrics.get('accuracy'),
        'test_cross_entropy': metrics.get('cross_entropy'),
    })
if records:
    summary = {'runs': records}
    (batch_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('组合                 验证正确  验证准确率  测试正确  测试准确率  测试交叉熵')
    for record in records:
        test_correct = record['test_correct'] if record['test_correct'] is not None else '-'
        test_accuracy = f"{record['test_accuracy']:.4f}" if record['test_accuracy'] is not None else '-'
        test_cross_entropy = f"{record['test_cross_entropy']:.4f}" if record['test_cross_entropy'] is not None else '-'
        print(f"{record['case']:<20} {record['validation_correct']:>8}  {record['validation_accuracy']:.4f}      {test_correct!s:>6}  {test_accuracy:>8}  {test_cross_entropy:>8}")
    print(f"汇总写入 {batch_dir / 'summary.json'}")
PY
