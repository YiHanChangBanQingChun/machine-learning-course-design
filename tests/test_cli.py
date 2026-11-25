"""核对统一命令的分发、归档路径和参数兼容性。"""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omniglot_learning.commands import main, module_main
from omniglot_learning.task5.archive import Run


class CommandTests(unittest.TestCase):
    """用替身核对命令边界，不启动正式实验。"""

    def test_fresh_training_passes_options_and_reserves_a_unique_directory(self) -> None:
        """同一前缀的多次启动保留独立归档，并使用显式的种子和设备。"""
        with TemporaryDirectory() as folder, patch("omniglot_learning.task3.cli.TripletExperiment") as experiment:
            prefix = Path(folder) / "batch" / "run"
            command = [
                "task3", "--seed", "43", "--device", "cpu", "--margin", "0.5",
                "--run-prefix", str(prefix), "train",
            ]
            with redirect_stderr(StringIO()):
                main(command)
                main(command)
            configs = []
            for call in experiment.call_args_list:
                configs.append(call.args[0])
            self.assertEqual(len(configs), 2)
            for config in configs:
                self.assertEqual((config.seed, config.device, config.margin), (43, "cpu", 0.5))
                self.assertEqual(config.run_dir.parent, prefix.parent.resolve())
                self.assertTrue(config.run_dir.is_dir())
            self.assertNotEqual(configs[0].run_dir, configs[1].run_dir)
            self.assertEqual(experiment.return_value.train.call_count, 2)

    def test_legacy_module_options_reach_task1(self) -> None:
        """旧模块入口仍将任务 1 参数交给原解析器。"""
        command = ["--profile=paper", "--variant", "90k", "inspect"]
        with patch("sys.argv", ["omniglot_learning", *command]):
            with patch("omniglot_learning.task1.cli.main") as task1_main:
                module_main()
        task1_main.assert_called_once_with(command)

    def test_task5_paired_statistics_uses_legacy_comparison(self) -> None:
        """统一命令复用原逐题统计，并按基线、候选顺序传入路径。"""
        target = "omniglot_learning.common.prediction_statistics.compare_runs"
        with patch(target, return_value={"total": 400}) as compare, redirect_stdout(StringIO()) as output:
            main(["task5", "compare-predictions", "base", "candidate"])
        compare.assert_called_once_with(Path("base"), Path("candidate"))
        self.assertIn('"total": 400', output.getvalue())

    def test_fixed_distance_requires_separate_directory(self) -> None:
        """只指定固定距离时在解析阶段报错，正式评估归档不会被覆盖。"""
        with redirect_stderr(StringIO()) as output:
            with self.assertRaises(SystemExit) as failure:
                main(["task2", "evaluate", "--distance", "euclidean"])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("--output-dir", output.getvalue())


class ReportRunTests(unittest.TestCase):
    """核对历史与新批次在主表中的归档定位。"""

    def test_reproduction_uses_job_directory_without_timestamp_dependency(self) -> None:
        """选择批次中已完成的那份运行，忽略仅含配置或复评指标的目录。"""
        from omniglot_learning.task5.overview import _find_report_run

        job = "task3/epoch_random-seed42-margin-0.5"
        complete = f"{job}/run_20270101-010000"
        interrupted = f"{job}/run_20270101-010001"
        runs = {
            complete: Run(Path(complete), complete, {}, {}, {"correct": 346}, {}, {}, [{"epoch": "1"}]),
            interrupted: Run(Path(interrupted), interrupted, {}, {}, {}, {}, {}, []),
        }
        selected = _find_report_run(runs, "historical-key", job)
        self.assertEqual(selected.key, complete)


if __name__ == "__main__":
    unittest.main()
