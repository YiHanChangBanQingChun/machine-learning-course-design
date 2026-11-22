"""验证运行目录在同秒启动和历史记录并存时仍能正确区分。"""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omniglot_learning.common.run_paths import create_run_directory, latest_run_directory


class RunPathTests(unittest.TestCase):
    """检查目录命名和查找规则。"""

    @patch("omniglot_learning.common.run_paths.datetime")
    def test_new_runs_reserve_separate_directories_in_the_same_second(self, clock) -> None:
        """验证同秒启动的训练会得到不同目录，并能定位较晚启动的一次。

        Args:
            clock (unittest.mock.MagicMock): 注入到运行目录模块中的 datetime 替身。
        """
        clock.now.return_value = datetime(2026, 11, 18, 20, 30, 0)
        with TemporaryDirectory() as directory:
            base_directory = Path(directory) / "task1_paper" / "90k-affine"
            first_run = create_run_directory(base_directory)
            second_run = create_run_directory(base_directory)
            self.assertEqual(first_run.name, "90k-affine_20261118-203000")
            self.assertEqual(second_run.name, "90k-affine_20261118-203000-01")
            self.assertTrue(first_run.is_dir())
            self.assertTrue(second_run.is_dir())
            self.assertEqual(latest_run_directory(base_directory), second_run)

    def test_latest_run_ignores_other_variants_and_preserves_legacy_fallback(self) -> None:
        """验证目录查找会排除其他组合及同名文件，并兼容旧版固定目录。"""
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            base_directory = parent / "90k"
            base_directory.mkdir()
            (parent / "90k-affine_20261118-220000").mkdir()
            (parent / "90k_20261118-230000").touch()
            self.assertEqual(latest_run_directory(base_directory), base_directory)

            newer_run = parent / "90k_20261118-210000"
            older_run = parent / "90k_20261118-200000-03"
            newer_run.mkdir()
            older_run.mkdir()
            self.assertEqual(latest_run_directory(base_directory), newer_run)


if __name__ == "__main__":
    unittest.main()
