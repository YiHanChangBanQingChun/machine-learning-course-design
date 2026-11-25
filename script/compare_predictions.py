"""从两份正式测试归档输出逐题配对统计。"""

from pathlib import Path
import sys

# 脚本支持直接从仓库运行，也支持使用已经安装的项目包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omniglot_learning.task5.cli import compare_predictions_main as main


if __name__ == "__main__":
    main()
