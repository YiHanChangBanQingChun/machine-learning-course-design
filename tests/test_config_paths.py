"""校验目录迁移后旧命令的预设查找行为。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from omniglot_learning.common.config import LEGACY_PRESETS, resolve_config_path


class PresetPathTests(unittest.TestCase):
    def test_legacy_names_resolve_to_existing_presets(self) -> None:
        """在仅有新布局的项目中，每个旧名均对应仓库里的一个正式预设。"""
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            project = Path(directory)
            for old_name, new_name in LEGACY_PRESETS.items():
                with self.subTest(old_name=old_name):
                    path = resolve_config_path(project / "configs" / old_name, project)
                    self.assertEqual(path, project / new_name)
                    self.assertTrue((root / new_name).is_file())

    def test_explicit_custom_file_takes_priority(self) -> None:
        """旧目录中用户自己修改过的 TOML 优先于迁移后的默认预设。"""
        with TemporaryDirectory() as directory:
            project = Path(directory)
            old = project / "configs" / "task1.toml"
            old.parent.mkdir()
            old.write_text("seed = 7\n", encoding="utf-8")
            self.assertEqual(resolve_config_path(old, project), old)
