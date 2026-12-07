#!/bin/bash
# 从配置复现实验矩阵。每组的测试与出图都使用该组实际创建的归档。
set -e -o pipefail

usage() {
    cat <<'EOF'
用法：bash script/run_experiments.sh <实验组> [参数]

  report           课程报告的五组代表实验
  course           课程版任务 1–4 完整对照及 Transformer
  task1            任务 1 课程 90k 主组
  task1-layouts    任务 1 早期课程布局及仿射对照
  task1-cuda       报告中的论文尺寸与课程 90k 仿射 CUDA 对照
  task1-paper-grid 论文尺寸 30k/90k/150k × 无增强/八份仿射，CUDA AMP
  task2            课程版完整间隔网格、跨书写编号、原尺寸对照及固定 L2 复评
  task2-paper      论文尺寸间隔网格，CUDA AMP
  task3            课程版三元组间隔与困难样本挖掘
  task3-paper      论文尺寸三元组间隔，CUDA AMP
  task4            CNN 两种划分、两档权重衰减、三个种子
  task4-paper      论文尺寸 CNN 两种划分，CUDA AMP
  task-t           Transformer 结构、训练配方、深度、网格和续训对照
  vit81 [base|mlp768|--list]  81×81 Transformer 本地对照，默认 MPS、运行两组
  experiment       同字母表 20-way 1-shot 三组扩展
  task5            用已有归档生成报告图；其余参数传给 task5 figures

  OMNIGLOT_PYTHON     装有依赖的 Python
  OMNIGLOT_DEVICE     非 CUDA 专项组的设备，默认 auto
  OMNIGLOT_BATCH_DIR  批次归档根目录，默认 runs/reproduction/course
EOF
}

# 学习任务的公共选项位于 train 之前。-- 后是仅用于首次训练的选项。
run_job() {
    local task="$1"
    local name="$2"
    shift 2
    local has_device=false
    local -a options=()
    local -a training_options=()
    while [ "$#" -gt 0 ] && [ "$1" != -- ]; do
        if [ "$1" = --device ]; then
            has_device=true
        fi
        options+=("$1")
        shift
    done
    if [ "$#" -gt 0 ]; then
        shift
        training_options=("$@")
    fi
    if [ "$has_device" = false ]; then
        options=(--device "$device" "${options[@]}")
    fi

    local job_dir="$batch_dir/$task/$name"
    local train_log="$job_dir/train.log"
    local arguments_file="$job_dir/arguments.txt"
    local arguments
    local run_dir=""
    mkdir -p "$job_dir"
    arguments="$(printf '%q ' "$task" "${options[@]}" train "${training_options[@]}")"
    if [ -f "$arguments_file" ] && [ "$(cat "$arguments_file")" != "$arguments" ]; then
        printf '此前的 %s 配置不同，请使用新的 OMNIGLOT_BATCH_DIR。\n' "$job_dir" >&2
        return 1
    fi
    printf '%s\n' "$arguments" > "$arguments_file"
    if [ -f "$train_log" ]; then
        run_dir="$(last_training_directory "$train_log")"
    fi
    if [ -n "$run_dir" ] && [ -f "$job_dir/complete" ] && [ -s "$run_dir/metrics.json" ] \
            && [ -s "$run_dir/predictions.json" ] && [ -d "$run_dir/figures" ]; then
        printf '已完成 %s %s\n' "$name" "$run_dir"
        job_run="$run_dir"
        return
    fi

    # 任务 1 把验证结果放在检查点与逐轮日志中，其余任务还写 validation.json。
    if [ -z "$run_dir" ] || [ ! -s "$run_dir/history.csv" ] || [ ! -f "$job_dir/trained" ]; then
        if [ -n "$run_dir" ] && [ -f "$run_dir/checkpoint.pt" ]; then
            run_omniglot "$task" "${options[@]}" --run-dir "$run_dir" train --resume 2>&1 | tee -a "$train_log"
        else
            run_omniglot "$task" "${options[@]}" --run-prefix "$job_dir/run" train "${training_options[@]}" \
                2>&1 | tee -a "$train_log"
        fi
        run_dir="$(last_training_directory "$train_log")"
        if [ -z "$run_dir" ] || [ ! -s "$run_dir/history.csv" ] || [ ! -s "$run_dir/checkpoint.pt" ]; then
            printf '找不到 %s 的训练日志或检查点 %s\n' "$name" "$run_dir" >&2
            return 1
        fi
        touch "$job_dir/trained"
    fi

    run_omniglot "$task" "${options[@]}" --run-dir "$run_dir" evaluate 2>&1 | tee "$job_dir/evaluate.log"
    run_omniglot "$task" "${options[@]}" --run-dir "$run_dir" figures 2>&1 | tee "$job_dir/figures.log"
    test -s "$run_dir/metrics.json"
    test -s "$run_dir/predictions.json"
    test -d "$run_dir/figures"
    touch "$job_dir/complete"
    job_run="$run_dir"
}

task1_course() {
    run_job task1 course-90k --profile course --variant 90k
}

task1_cuda() {
    # 早期 90k FP32 使用梯度缓冲，后续论文尺寸组改用论文的参数更新速度。
    run_job task1 paper-90k-fp32 --profile paper --variant 90k --device cuda --legacy-sgd
    run_job task1 paper-30k-amp --profile paper --variant 30k --device cuda --amp
    run_job task1 paper-30k-l2-amp --profile paper --variant 30k --device cuda --amp --score-l2 5e-4
    run_job task1 paper-30k-affine2-amp --config configs/task1/experiments/paper_30k_affine2.toml --device cuda --amp
    run_job task1 paper-90k-amp --profile paper --variant 90k --device cuda --amp
    run_job task1 course-90k-affine-amp --profile course --variant 90k-affine --device cuda --amp
}

task2_job() {
    local scheme="$1"
    local seed="$2"
    local margin="$3"
    local config="script/script-cfg/task2_course_${scheme}.toml"
    local name="${scheme}-seed${seed}-margin-${margin}"
    run_job task2 "$name" --config "$config" --seed "$seed" --margin "$margin"

    # 保留正式评估选距，固定欧氏距离的结果写入同一训练归档下的独立目录。
    local repeated="$job_run/fixed-euclidean"
    if [ ! -s "$repeated/metrics.json" ] || [ ! -s "$repeated/predictions.json" ]; then
        run_omniglot task2 --config "$config" --seed "$seed" --margin "$margin" --device "$device" \
            --run-dir "$job_run" evaluate --distance euclidean --output-dir "$repeated"
    fi
}

task2_course() {
    local scheme seed margin
    for scheme in 30k 30k_affine 90k; do
        for seed in 42 43 44; do
            for margin in 0.5 1.0 1.5; do
                task2_job "$scheme" "$seed" "$margin"
            done
        done
    done
    for seed in 42 43 44; do
        run_job task2 "cross-drawer-seed$seed" --config script/script-cfg/task2_course_30k.toml \
            --seed "$seed" --margin 1.5 --train-cross-drawer-negatives
    done
    run_job task2 paper-size-fp32 --profile paper --margin 0.5
}

task3_sampling_job() {
    local seed="$1"
    local sampling="$2"
    run_job task3 "${sampling}-seed$seed-margin-0.5" \
        --config "script/script-cfg/task3_course_seed${seed}_${sampling}.toml" --margin 0.5
}

task3_course() {
    local seed margin
    # 0.2 与 0.5 在三个种子上完全配对，其余间隔沿用原来的补充试验。
    for seed in 42 43 44; do
        for margin in 0.2 0.5; do
            run_job task3 "fixed-seed$seed-margin-$margin" --profile course --seed "$seed" --margin "$margin"
        done
    done
    run_job task3 fixed-seed42-margin-0.1 --profile course --margin 0.1
    for seed in 42 43; do
        run_job task3 "fixed-seed$seed-margin-0.75" --profile course --seed "$seed" --margin 0.75
        task3_sampling_job "$seed" epoch_random
        task3_sampling_job "$seed" semi_hard
    done
}

task4_job() {
    local protocol="$1"
    local seed="$2"
    local decay="$3"
    local config="configs/task4/course.toml"
    if [ "$decay" = 5e-4 ]; then
        config="script/script-cfg/task4_course_wd_5e-4.toml"
    fi
    run_job task4 "$protocol-seed$seed-wd-$decay" --config "$config" --seed "$seed" --protocol "$protocol"
}

task4_course() {
    local protocol seed decay
    for protocol in one-shot closed-set; do
        for seed in 42 43 44; do
            for decay in 1e-4 5e-4; do
                task4_job "$protocol" "$seed" "$decay"
            done
        done
    done
}

transformer_course() {
    local name
    local config_dir="configs/task-t"
    local mean_config="$config_dir/transformer_conv_mean_pool.toml"
    for name in transformer transformer_conv_stem transformer_mean_pool transformer_conv_mean_pool transformer_conv_seq_pool; do
        run_job task-t "$name" --config "$config_dir/$name.toml"
    done
    run_job task-t transformer_conv_mean_pool-adamw --config "$mean_config" --recipe adamw
    run_job task-t transformer_conv_mean_pool-translation --config "$mean_config" --recipe translation
    local translation_run="$job_run"
    for name in transformer_conv_mean_pool_depth6 transformer_conv_mean_pool_grid14; do
        run_job task-t "$name-translation" --config "$config_dir/$name.toml" --recipe translation
    done
    # 延长组恢复基线的末轮训练状态，训练器会核对 200 轮来源及签名。
    run_job task-t transformer_conv_mean_pool_300epochs-translation \
        --config "$config_dir/transformer_conv_mean_pool_300epochs.toml" --recipe translation \
        -- --extend-from "$translation_run"
}

train_same_alphabet() {
    local name="$1"
    shift
    local run_dir="$batch_dir/experiment/$name"
    if [ -s "$run_dir/training.json" ]; then
        return
    fi
    if [ -s "$run_dir/config.json" ]; then
        run_omniglot experiment train --run-dir "$run_dir" --resume
    else
        run_omniglot experiment train --run-dir "$run_dir" --device "$device" --seed 42 "$@"
    fi
}

same_alphabet() {
    local global="01-spatial-affine-seed42"
    local local_match="02-local-rotations-seed42"
    local relation="03-relation-elastic-seed42"
    local views

    train_same_alphabet "$global" --epochs 24 --steps 85 --queries 3 --patience 8
    run_omniglot experiment evaluate --run-dir "$batch_dir/experiment/$global" --split validation --views three
    train_same_alphabet "$local_match" --image-size 40 --local-weight 0.55 --quarter-turns \
        --queries 2 --steps 100 --epochs 40 --patience 12
    for views in single three quarter quarter-three; do
        run_omniglot experiment evaluate --run-dir "$batch_dir/experiment/$local_match" --split validation --views "$views"
    done
    train_same_alphabet "$relation" --image-size 56 --local-weight 0.65 --learned-relation \
        --quarter-turns --elastic 0.09 --affine 1.1 --aux-weight 0.25 --queries 2 --steps 120 --epochs 48 --patience 14
    # 02 组的四直角视图是已归档的正式协议，01 和 03 只作验证对照。
    local report_run="$batch_dir/experiment/$local_match"
    run_omniglot experiment evaluate --run-dir "$report_run" --split test --views quarter
    run_omniglot experiment evaluate --run-dir "$report_run" --split test --views single \
        --diagnostic-dir "$report_run/diagnostics/single"

    run_omniglot experiment figures --run-dir "$batch_dir/experiment/$global"
    run_omniglot experiment figures --run-dir "$report_run"
    run_omniglot experiment figures --run-dir "$batch_dir/experiment/$relation"

    # 同一批次有任务 1 仿射基线时，复现两个模型在同一 Lake 清单上的配对比较。
    local baseline_log="$batch_dir/task1/course-90k-affine-amp/train.log"
    if [ -f "$baseline_log" ]; then
        local baseline_run
        baseline_run="$(last_training_directory "$baseline_log")"
        if [ -n "$baseline_run" ] && [ -s "$baseline_run/metrics.json" ]; then
            run_omniglot task5 compare-predictions "$baseline_run" "$report_run" \
                > "$report_run/comparison-task1-affine.json"
        fi
    fi
}

case "${1:-}" in
    ""|-h|--help) usage; exit 0 ;;
    report|course|task1|task1-layouts|task1-cuda|task1-paper-grid|task2|task2-paper|task3|task3-paper|task4|task4-paper|task-t|vit81|experiment|task5)
        suite="$1"; shift ;;
    *) usage >&2; exit 2 ;;
esac
if [ "$suite" = vit81 ]; then
    if [ "$#" -gt 1 ]; then
        usage >&2
        exit 2
    fi
    vit_selection="${1:-all}"
    case "$vit_selection" in
        --list) printf '%s\n' 'base    81×81 · 7×7 token · FFN 512' 'mlp768  81×81 · 7×7 token · FFN 768'; exit 0 ;;
        all|base|mlp768) ;;
        *) usage >&2; exit 2 ;;
    esac
elif [ "$suite" != task5 ] && [ "$#" -gt 0 ]; then
    usage >&2
    exit 2
fi

script_dir="$(cd "$(dirname "$0")" && pwd)"
source "$script_dir/experiment_lib.sh"
init_experiment_environment
if [ "$suite" = task5 ]; then
    run_omniglot task5 figures "$@"
    exit
fi

default_device=auto
default_batch_dir=runs/reproduction/course
if [ "$suite" = vit81 ]; then
    default_device=mps
    default_batch_dir=runs/reproduction/vit81-mps
fi
device="${OMNIGLOT_DEVICE:-$default_device}"
case "$device" in
    auto|cpu|mps|cuda) ;;
    *) printf '不支持的设备 %s\n' "$device" >&2; exit 2 ;;
esac
if [ "$suite" = vit81 ]; then
    # 先确认请求的训练设备可用，再占用新批次的归档目录。
    "$experiment_python" -c 'import sys; from omniglot_learning.common.runtime import select_device; print(select_device(sys.argv[1]))' "$device"
fi
batch_dir="${OMNIGLOT_BATCH_DIR:-$default_batch_dir}"
mkdir -p "$batch_dir"
batch_dir="$(cd "$batch_dir" && pwd)"
if ! mkdir "$batch_dir/.running"; then
    printf '批次目录已有运行锁 %s\n' "$batch_dir" >&2
    exit 1
fi
trap 'rmdir "$batch_dir/.running"' EXIT

case "$suite" in
    report)
        task1_course
        task2_job 90k 42 1.5
        task3_sampling_job 42 epoch_random
        task4_job one-shot 42 5e-4
        task4_job closed-set 42 5e-4 ;;
    course)
        task1_course
        task2_course
        task3_course
        task4_course
        transformer_course ;;
    task1) task1_course ;;
    task1-layouts)
        for layout in baseline spatial reference affine; do
            run_job task1 "course-$layout" --config "configs/task1/experiments/$layout.toml"
        done ;;
    task1-cuda) task1_cuda ;;
    task1-paper-grid)
        for variant in 30k 30k-affine 90k 90k-affine 150k 150k-affine; do
            run_job task1 "paper-$variant-amp" --profile paper --variant "$variant" --device cuda --amp
        done ;;
    task2) task2_course ;;
    task2-paper)
        for margin in 0.5 1.0 1.5; do
            run_job task2 "paper-margin-$margin-amp" --profile paper --margin "$margin" --device cuda --amp
        done ;;
    task3) task3_course ;;
    task3-paper)
        for margin in 0.1 0.2 0.5; do
            run_job task3 "paper-margin-$margin-amp" --profile paper --margin "$margin" --device cuda --amp
        done ;;
    task4) task4_course ;;
    task4-paper)
        for protocol in one-shot closed-set; do
            run_job task4 "paper-$protocol-amp" --profile paper --protocol "$protocol" --device cuda --amp
        done ;;
    task-t) transformer_course ;;
    vit81)
        if [ "$vit_selection" != mlp768 ]; then
            run_job task-t base --config configs/task-t/transformer81_conv_mean_pool.toml
            vit81_base_run="$job_run"
        fi
        if [ "$vit_selection" != base ]; then
            run_job task-t mlp768 --config configs/task-t/transformer81_conv_mean_pool_mlp768.toml
        fi
        if [ "$vit_selection" = all ]; then
            run_omniglot task-t --run-dir "$job_run" compare-validation --baseline-run "$vit81_base_run" \
                | tee "$batch_dir/validation_comparison.json"
        fi ;;
    experiment) same_alphabet ;;
esac
