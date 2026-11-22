"""兼容原有命令入口，实验代码位于 task1。"""

from .task1.cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    main()
