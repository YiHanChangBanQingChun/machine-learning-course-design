"""从两份正式测试归档输出逐题配对统计。"""

import argparse
import json
from pathlib import Path
import sys

# 脚本支持直接从仓库运行，也支持使用已经安装的项目包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omniglot_learning.common.prediction_statistics import (
    alphabet_permutation,
    compare_runs,
    exact_mcnemar,
    read_trials,
    wilson_interval,
)


def main() -> None:
    """读取两个归档目录，在标准输出打印 JSON 结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="基线运行目录")
    parser.add_argument("candidate", type=Path, help="对照运行目录")
    args = parser.parse_args()
    try:
        result = compare_runs(args.baseline, args.candidate)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
