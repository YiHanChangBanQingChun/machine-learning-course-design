"""为新实验创建带时间戳的目录，并定位已有记录。"""

from datetime import datetime
from pathlib import Path
import re


def create_run_directory(base_directory: Path) -> Path:
    """创建一个带本机时间戳的独立训练目录。

    Args:
        base_directory (Path): 配置中的基准路径，其文件名用作新目录的前缀。

    Returns:
        Path: 已创建的目录。同秒发生冲突时会追加编号。
    """
    base_directory.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = f"{base_directory.name}_{timestamp}"
    sequence = 0
    while True:
        directory_name = prefix
        if sequence:
            directory_name = f"{prefix}-{sequence:02d}"
        run_directory = base_directory.with_name(directory_name)
        try:
            run_directory.mkdir()
        except FileExistsError:
            # 多个进程同秒启动时，由 mkdir 保证每个进程各自占用一个目录。
            sequence += 1
        else:
            return run_directory


def latest_run_directory(base_directory: Path) -> Path:
    """查找同一目录前缀下时间最新的实验。

    Args:
        base_directory (Path): 配置中的基准路径，可指向旧版固定目录。

    Returns:
        Path: 最新的带时间戳目录。没有匹配项时返回基准路径。
    """
    parent = base_directory.parent
    if not parent.is_dir():
        return base_directory

    base_name = re.escape(base_directory.name)
    pattern = re.compile(rf"{base_name}_([0-9]{{8}}-[0-9]{{6}})(?:-([0-9]+))?")
    latest = base_directory
    latest_key = ("", 0)
    for path in parent.iterdir():
        match = pattern.fullmatch(path.name)
        if match is None or not path.is_dir():
            continue
        timestamp, suffix = match.groups()
        sequence = int(suffix or "0")
        key = (timestamp, sequence)
        if key > latest_key:
            latest = path
            latest_key = key
    return latest
