#!/bin/bash
# 使用原批跑入口的归档锁、续训及三阶段执行逻辑。
set -e
script_dir="$(cd "$(dirname "$0")" && pwd)"
exec bash "$script_dir/run_experiments.sh" vit81 "$@"
