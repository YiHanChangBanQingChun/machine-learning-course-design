# 课程源代码 PDF

在 macOS 的 Finder 中双击同目录的 `export.command`，或从仓库根目录运行下面的命令。

```zsh
./tools/source_pdf/export.command
```

脚本读取当前磁盘上保存的代码和实验报告终稿前三段，在 `docs/` 下生成 `Omniglot手写字符识别与小样本学习源代码-终稿.pdf`。源代码首页日期由 `build.py` 的 `SOURCE_DATE` 指定，原 DOCX 保持不变。分页和书签校验成功后才覆盖上一次的 PDF。

## 收录范围

- Git 提供已跟踪文件和未被忽略的新文件清单，无需先提交。正文直接读取工作树。
- 收录根目录和 `src/`、`configs/`、`script/`、`tests/` 中的源程序、运行脚本与配置，包括 `pyproject.toml`、Bash、Zsh 和 PowerShell 文件。
- Lake 题目清单 `src/omniglot_learning/common/lake_test_episodes.json` 只在索引中说明用途，不计入正文行数或文件数。
- 首页目录按章节和子节列出起始页。子节数量已计入所属章节，合计只统计一次。
- 不收录 Web 前后端、Markdown、隐藏文件、编辑器设置、实验归档、依赖目录和导出工具。
- 缩进按每个制表位四列展开，长行使用 ↳ 标记续行。原注释和空行保留。

## 调整

在 `build.py` 的 `sources()` 中修改目录和扩展名，在 `SECTIONS` 和 `section()` 中调整章节顺序与归属。代码字号和行距由 `SIZE`、`LEADING` 控制。若更改实验报告文件名，请同步修改 `REPORT`。

本机已配置独立的 `.venv-pdf/`。首次在新环境运行需有 Git、Python 3 和网络以安装依赖。字体使用本机 Times New Roman、Menlo 和 `~/Library/Fonts/simsun.ttf`，更换电脑时可在 `register_fonts()` 中调整字体路径。
