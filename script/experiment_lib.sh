#!/bin/bash
# 批处理共用的 Python 入口和运行目录捕获。

init_experiment_environment() {
    project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    cd "$project_root" || return 1

    if [ -n "${OMNIGLOT_PYTHON:-}" ]; then
        experiment_python="$OMNIGLOT_PYTHON"
    elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        experiment_python="$VIRTUAL_ENV/bin/python"
    elif [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
        experiment_python="$CONDA_PREFIX/bin/python"
    elif [ -x "$HOME/miniconda3/envs/omniglot/bin/python" ]; then
        experiment_python="$HOME/miniconda3/envs/omniglot/bin/python"
    elif command -v python >/dev/null; then
        experiment_python=python
    else
        experiment_python=python3
    fi
    if ! command -v "$experiment_python" >/dev/null; then
        printf '找不到 Python %s\n' "$experiment_python" >&2
        return 1
    fi

    unset PYTHONHOME
    export PYTHONPATH="$project_root/src"
    export MPLBACKEND=Agg
}

run_omniglot() {
    "$experiment_python" -u -m omniglot_learning "$@"
}

last_training_directory() {
    # 续训日志可能包含多条记录，最后一条才是当前恢复的归档。
    sed -n 's/^run_dir=//p' "$1" | tail -n 1
}

capture_training_directory() (
    # 给使用临时日志的批次返回本次训练的唯一目录，逐轮输出留在终端。
    local log run_dir
    log="$(mktemp "${TMPDIR:-/tmp}/omniglot-train.XXXXXXXX")" || return 1
    trap 'rm -f "$log"' EXIT
    if ! run_omniglot "$@" 2>&1 | tee "$log" >&2; then
        return 1
    fi
    run_dir="$(sed -n 's/^run_dir=//p' "$log")"
    if [ -z "$run_dir" ] || [[ "$run_dir" == *$'\n'* ]] || [ ! -s "$run_dir/validation.json" ]; then
        printf '无法确认本次训练的唯一验证归档 %s\n' "$run_dir" >&2
        return 1
    fi
    printf '%s\n' "$run_dir"
)
