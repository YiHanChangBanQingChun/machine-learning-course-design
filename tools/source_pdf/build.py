"""从当前工作树生成 Omniglot 课程源代码合订本，不执行课程程序。"""
from dataclasses import dataclass, field
from functools import cache
from itertools import groupby
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from pygments.lexers import get_lexer_by_name, get_lexer_for_filename
from pygments.token import Comment, Keyword, Name, Number, Operator, String
from pygments.util import ClassNotFound
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
REPORT = DOCS / "Omniglot手写字符识别与小样本学习实验报告-终稿.docx"
SOURCE_DATE = "2026年12月22日"
TITLE = REPORT.name.removesuffix("实验报告-终稿.docx") + "源代码"
OUTPUT = DOCS / (TITLE + "-终稿.pdf")
LAKE = "src/omniglot_learning/common/lake_test_episodes.json"
INDEX_TITLE = "1 代码仓库结构与文件索引"
SECTIONS = {
    "base": "项目入口与公共模块",
    "task1": "任务1 Koch卷积孪生网络复现",
    "task2": "任务2 对比损失孪生网络",
    "task3": "任务3 三胞胎网络与负例挖掘",
    "task4": "任务4 常规卷积分类网络",
    "task_t": "任务4扩展 Transformer骨干对照",
    "task5": "任务5 综合分析与讨论",
    "experiment": "扩展实验 全局与局部匹配的单样本识别",
    "script": "批量运行与结果复核脚本",
    "tests": "自动化测试",
}
W, H = A4
LEFT, RIGHT = 44, W - 44
CODE_X, SIZE, LEADING = LEFT + 30, 8.6, 11.6
BOTTOM = 48
INK, GRAY, RULE = "#18202b", "#536272", "#bdc6ce"


def signature():
    with ZipFile(REPORT) as doc:
        xml = ET.fromstring(doc.read("word/document.xml"))
    paragraphs = xml.findall("{*}body/{*}p")
    rows = ["".join(t.text or "" for t in p.findall(".//{*}t")) for p in paragraphs[:3]]
    if len(rows) != 3 or not all(rows) or not rows[0].endswith("实验报告"):
        raise ValueError("请检查实验报告前三段的标题与署名。")
    return rows[1:]


def sources():
    # Git 只用来列清单，文件正文始终从磁盘读取。忽略本地归档和第三方产物。
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT)
    # 只收录实验代码和运行配置，排除编辑器、文档、网页及排版工具。
    roots = {"src", "configs", "script", "tests"}
    extensions = set("""
        py pyi pyw ipynb sh bash zsh command ps1 psm1 psd1 bat cmd fish
        toml json jsonc yaml yml cfg ini conf lock sql c h cpp hpp cu rs
    """.split())
    for name in sorted(set(raw.decode().split("\0")) - {""}):
        rel = Path(name)
        if len(rel.parts) > 1 and rel.parts[0] not in roots:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue
        path = ROOT / rel
        if path.is_symlink() or not path.is_file():
            continue
        if (rel.suffix.lower()[1:] in extensions or rel.name in {"Makefile", "Dockerfile"}
                or rel.match("requirements*.txt")):
            yield name
        elif not rel.suffix:
            with path.open("rb") as stream:
                if stream.read(2) == b"#!":
                    yield name


def section(name):
    path = Path(name)
    if path.parts[0] in {"tests", "script"}:
        return path.parts[0]
    if path.name in {"contrastive_cli.py", "triplet_cli.py"}:
        return "task2" if path.name == "contrastive_cli.py" else "task3"
    for folder in path.parts[:-1]:
        key = folder.replace("task-t", "task_t")
        if key in SECTIONS:
            return key
    return "base"


def subsection(file):
    """按实际文件类型分组，目录顺序与正文顺序共用这套规则。"""
    path = file.name
    if path.startswith("script/"):
        suffix = Path(path).suffix.lower()
        if suffix == ".py":
            return 0, "预测结果比较与验证诊断"
        if suffix in {".sh", ".zsh", ".bash", ".command"}:
            return 1, "Shell 批量运行脚本"
        if suffix in {".ps1", ".psm1", ".psd1"}:
            return 2, "PowerShell 批量运行脚本与模块"
        if path.startswith("script/script-cfg/"):
            return 3, "批量运行配置"
        return 4, "其他脚本与配置"
    if section(path) == "base":
        if path.startswith("src/omniglot_learning/common/"):
            return 1, "数据处理与公共模块"
        return 0, "项目配置与命令行入口"
    if path.startswith("configs/"):
        return 1, "实验配置"
    return 0, "程序实现"


def register_fonts():
    system = Path("/System/Library/Fonts")
    user = Path.home() / "Library/Fonts"
    fonts = {
        "TimesNR": system / "Supplemental/Times New Roman.ttf",
        "Song": user / "simsun.ttf",
        "Mono": system / "Menlo.ttc",
    }
    # 数学下标 ₕ、ₙ 在本机 Menlo 和宋体中缺字。
    extra = next(ROOT.glob(".venv/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSansMono.ttf"),
                 user / "DejaVuSansMono.ttf")
    if extra.exists():
        fonts["MathMono"] = extra
    for key, path in fonts.items():
        pdfmetrics.registerFont(TTFont(key, str(path)))


@cache
def face(char, mono):
    for font in (("Mono", "Song", "MathMono") if mono else ("TimesNR", "Song", "Mono")):
        if font == "MathMono" and font not in pdfmetrics.getRegisteredFontNames():
            continue
        if pdfmetrics.getFont(font).face.charToGlyph.get(ord(char)):
            return font
    raise ValueError(f"字体缺字 {char!r} U+{ord(char):04X}，请检查备用字体。")


def runs(text, mono):
    for font, chars in groupby(text, lambda c: face(c, mono)):
        yield font, "".join(chars)


def width(text, size, mono=False):
    return sum(pdfmetrics.stringWidth(t, f, size) for f, t in runs(text, mono))


def label(pdf, x, y, text, size=10.5, color="#000000", align="left", mono=False, tracking=0):
    text = str(text)
    w = width(text, size, mono) + tracking * (len(text) - 1)
    x -= {"left": 0, "center": w / 2, "right": w}[align]
    if x < 20 or x + w > W - 20:
        raise ValueError(f"文本超出版心：{text}")
    obj = pdf.beginText(x, y)
    obj.setFillColor(color)
    if tracking:
        obj.setCharSpace(tracking)
    for f, t in runs(text, mono):
        obj.setFont(f, size)
        obj.textOut(t)
    if tracking:
        obj.setCharSpace(0)
    pdf.drawText(obj)
    return x + w


def rule(pdf, y, x=LEFT, end=RIGHT, weight=0.4, color=RULE):
    pdf.setLineWidth(weight)
    pdf.setStrokeColor(color)
    pdf.line(x, y, end, y)


def link(pdf, key, y, x=LEFT, end=RIGHT, height=12):
    pdf.linkRect("", key, (x, y - 3, end, y + height), thickness=0)


def printed_page(physical):
    # 首页不编号。书签和跳转仍使用 PDF 实际页序。
    return physical - 1


def footer(pdf):
    label(pdf, W / 2, 23, printed_page(pdf.getPageNumber()), 10.5, align="center")
    pdf.showPage()


@cache
def color(kind):
    for group, value in [
        (Comment, "#32704b"), (String.Doc, "#32704b"), (String, "#994015"),
        (Number, "#0b6380"), (Keyword, "#732393"), (Name.Builtin, "#124ca0"),
        (Name.Function, "#124ca0"), (Name.Class, "#006d70"), (Name.Tag, "#124ca0"),
        (Name.Decorator, "#886006"), (Name.Variable, "#105594"), (Name.Attribute, "#805014"),
        (Operator, "#633081"),
    ]:
        if kind in group:
            return value
    return INK


def highlight(path, text):
    try:
        lexer = get_lexer_for_filename(path.name)
    except ClassNotFound:
        lexer = get_lexer_by_name("bash" if text.startswith("#!") else "text")
    for _, kind, token in lexer.get_tokens_unprocessed(text):
        yield color(kind), token


@cache
def advance(char):
    return pdfmetrics.stringWidth(char, face(char, True), SIZE)


def wrap(line):
    """按实际字宽折行，优先在空白或标点后断开，不删除任何字符。"""
    start = 0
    while start < len(line):
        used = 0
        last = start
        available = RIGHT - CODE_X - (12 if start else 0)
        for i in range(start, len(line)):
            c = line[i][0]
            used += advance(c)
            if used > available:
                stop = last if last > start + (i - start) * .65 else i
                yield line[start:stop]
                start = stop
                break
            if c in " ,;:/)]}，。；、|":
                last = i + 1
        else:
            yield line[start:]
            break


@dataclass
class Source:
    name: str
    key: str
    lines: list = field(default_factory=list)
    page: int = 0

    def load(self):
        path = ROOT / self.name
        text = path.read_text(encoding="utf-8-sig").expandtabs(4)
        tokens = list(highlight(path, text))
        if "".join(s for _, s in tokens) != text:
            raise ValueError(f"语法分析改变了原文：{path}")
        line = []
        for ink, s in tokens:
            for c in s:
                if c == "\n":
                    self.lines.append(list(wrap(line)) or [[]])
                    line = []
                else:
                    line.append((c, ink))
        if line:
            self.lines.append(list(wrap(line)))
        restored = ["".join(c for row in group for c, _ in row) for group in self.lines]
        if restored != text.splitlines():
            raise ValueError(f"折行校验失败：{path}")


def code_row(pdf, y, number, chars):
    label(pdf, CODE_X - 10, y, number or "↳", 7.2, "#657482", "right", True)
    if not chars:
        return
    obj = pdf.beginText(CODE_X if number else CODE_X + 12, y)
    for (ink, font), group in groupby(chars, lambda pair: (pair[1], face(pair[0], True))):
        obj.setFillColor(ink)
        obj.setFont(font, SIZE)
        obj.textOut("".join(c for c, _ in group))
    if obj.getX() > RIGHT + .1:
        raise ValueError("代码行超出版心")
    pdf.drawText(obj)


@dataclass
class Page:
    section: str
    continued: str = ""
    rows: list = field(default_factory=list)
    y: float = H - 85


def paginate(groups, first):
    pages = []
    for key, files in groups.items():
        page = Page(key)
        pages.append(page)
        for source in files:
            # 短文件尽量不拆页，长文件的标题至少带五行正文。
            rows = sum(map(len, source.lines))
            need = 2 + (max(1, rows) if rows <= 15 else 5)
            if page.y - need * LEADING < BOTTOM:
                page = Page(key)
                pages.append(page)
            source.page = first + len(pages) - 1
            if page.rows:
                page.y -= 11
            page.rows.append((page.y, source, None))
            page.y -= 18
            if not source.lines:
                page.rows.append((page.y, "空文件", None))
                page.y -= LEADING
            for n, line in enumerate(source.lines, 1):
                if page.y - (len(line) - 1) * LEADING < BOTTOM:
                    page = Page(key, source.name, y=H - 68)
                    pages.append(page)
                for j, row in enumerate(line):
                    if page.y < BOTTOM:
                        page = Page(key, source.name, y=H - 68)
                        pages.append(page)
                    page.rows.append((page.y, n if j == 0 else 0, row))
                    page.y -= LEADING
    return pages


def render_code(pdf, pages, chapters):
    last = None
    for page in pages:
        key = page.section
        title = chapters[key]
        if key != last:
            pdf.bookmarkPage(key)
            pdf.addOutlineEntry(title, key, level=0, closed=True)
            last = key
        top = H - 45
        if page.continued:
            short = SECTIONS[key].split(" ")[0]
            label(pdf, LEFT, top, short, 9.5, GRAY)
            path = page.continued
            size = min(8.5, (RIGHT - LEFT - width(short, 9.5) - 14) / width(path, 1, True))
            label(pdf, RIGHT, top, path, size, GRAY, "right", True)
        else:
            label(pdf, LEFT, top, title, 12)
            label(pdf, RIGHT, top, "文件索引", 9, GRAY, "right")
        link(pdf, "toc", top, LEFT, LEFT + width(title, 12))
        link(pdf, "tree", top, RIGHT - 60, RIGHT)
        rule(pdf, top - 8)
        for y, item, row in page.rows:
            if isinstance(item, Source):
                if item.page != pdf.getPageNumber():
                    raise ValueError(f"索引页码错误：{item.name}")
                pdf.bookmarkPage(item.key, fit="FitH", top=y + 21)
                pdf.addOutlineEntry(item.name, item.key, level=1)
                size = min(9.5, (RIGHT - LEFT - 65) / width(item.name, 1, True))
                label(pdf, LEFT, y, item.name, size, INK, mono=True)
                label(pdf, RIGHT, y, f"{len(item.lines):,} 行", 9, GRAY, "right")
                rule(pdf, y - 5, weight=.3)
            elif row is None:
                label(pdf, CODE_X, y, item, 9, GRAY)
            else:
                code_row(pdf, y, item, row)
        footer(pdf)


def tree_pages(files):
    # 目录折叠只含一个子目录的路径。翻页时在页眉重列父路径。
    tree = {}
    for file in files:
        node = tree
        for d in Path(file.name).parts[:-1]:
            node = node.setdefault(d, {})
        node[Path(file.name).name] = file

    def walk(node, prefix=""):
        for name, child in sorted(node.items(), key=lambda x: (isinstance(x[1], dict), x[0])):
            if isinstance(child, dict):
                while len(child) == 1 and isinstance(next(iter(child.values())), dict):
                    part, child = next(iter(child.items()))
                    name += "/" + part
                yield prefix, name + "/", None
                yield from walk(child, prefix + name + "/")
            else:
                yield prefix, name, child

    rows = list(walk(tree))
    pages = []
    while rows:
        count = (len(rows) + 49) // 50
        n = (len(rows) + count - 1) // count
        while rows[n - 1][2] is None:
            n -= 1
        pages.append(rows[:n])
        rows = rows[n:]
    return pages


def render_tree(pdf, trees):
    pdf.bookmarkPage("tree")
    pdf.addOutlineEntry(INDEX_TITLE, "tree")
    for i, tree in enumerate(trees):
        label(pdf, LEFT, H - 45, INDEX_TITLE, 12)
        label(pdf, RIGHT, H - 45, f"{i + 1} / {len(trees)}", 10, GRAY, "right")
        link(pdf, "toc", H - 45)
        root = tree[0][0] or "./"
        label(pdf, LEFT, H - 69, root, 9, GRAY, mono=True)
        label(pdf, RIGHT - 52, H - 69, "行数", 9, GRAY, "right")
        label(pdf, RIGHT, H - 69, "起页", 9, GRAY, "right")
        rule(pdf, H - 75)
        for j, (prefix, name, file) in enumerate(tree):
            y = H - 90 - j * 14.1
            x = LEFT + 15 * prefix.count("/")
            if prefix:
                pdf.setLineWidth(.45)
                pdf.setStrokeColor(RULE)
                pdf.line(x - 10, y + 10, x - 10, y + 3)
                pdf.line(x - 10, y + 3, x - 4, y + 3)
            size = min(9, (RIGHT - 105 - x) / width(name, 1, True))
            label(pdf, x, y, name, size, INK if file else "#164e75", mono=True)
            if file and file.name == LAKE:
                label(pdf, x + width(name, size, True) + 10, y,
                      "Lake 单样本测试的图像路径与答案，仅列文件名", 9, GRAY)
            elif file:
                label(pdf, RIGHT - 52, y, f"{len(file.lines):,}", 9.5, GRAY, "right")
                label(pdf, RIGHT, y, printed_page(file.page), 10, align="right")
                link(pdf, file.key, y, height=10)
        footer(pdf)


def toc_text(pdf, x, y, text, right=False):
    # 对照实验报告目录，英文和数字也用宋体，字号为 9 磅。
    text = str(text)
    pdf.setFont("Song", 9)
    pdf.setFillColor("#000000")
    if right:
        pdf.drawRightString(x, y, text)
    else:
        pdf.drawString(x, y, text)
    return x + pdfmetrics.stringWidth(text, "Song", 9)


def toc_rows(groups, chapters):
    yield "tree", INDEX_TITLE, [], 2, 0
    for key, files in groups.items():
        title = chapters[key]
        yield key, title, files, files[0].page, 0
        parts = [(name, list(items)) for (_, name), items in groupby(files, subsection)]
        if len(parts) > 1:
            number = title.split()[0]
            for n, (name, items) in enumerate(parts, 1):
                yield items[0].key, f"{number}.{n} {name}", items, items[0].page, 21


def cover(pdf, groups, total, chapters):
    school, student = signature()
    school = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日", SOURCE_DATE, school)
    pdf.setTitle(TITLE)
    pdf.setAuthor(re.split(r"\s{2,}", student)[1])
    pdf.setSubject("机器学习课程实验源代码与运行配置")
    pdf.setCreator("Omniglot 课程源代码导出工具")
    pdf.bookmarkPage("toc")
    pdf.addOutlineEntry("目录", "toc")
    label(pdf, W / 2, H - 73, TITLE, 14, align="center", tracking=.25)
    label(pdf, W / 2, H - 97, school, align="center")
    label(pdf, W / 2, H - 120.5, student, align="center")
    left, right = 84.84, W - 63.84
    count = sum(map(len, groups.values()))
    lines = sum(len(file.lines) for files in groups.values() for file in files)
    label(pdf, W / 2, H - 177, "目录", 14, align="center")
    columns = [right - 114, right - 54, right]
    y = H - 198
    toc_text(pdf, left, y, "章节")
    for x, heading in zip(columns, ["文件数", "行数", "页码"]):
        toc_text(pdf, x, y, heading, right=True)
    rows = list(toc_rows(groups, chapters))
    spacing = min(14.64, (y - 105) / len(rows))
    for key, title, files, start, indent in rows:
        y -= spacing
        end = toc_text(pdf, left + indent, y, title)
        # 以宋体句点组成引导线，按同一制表位对齐。
        stop = columns[0] - 24
        dots = int((stop - end - 3) / pdfmetrics.stringWidth(".", "Song", 9))
        toc_text(pdf, stop, y, "." * dots, right=True)
        if files:
            toc_text(pdf, columns[0], y, len(files), right=True)
            toc_text(pdf, columns[1], y, sum(len(f.lines) for f in files), right=True)
        toc_text(pdf, right, y, printed_page(start), right=True)
        link(pdf, key, y, left, right, spacing - 3)
    y -= 24
    toc_text(pdf, left, y, "合计")
    for x, value in zip(columns, [count, lines, f"{printed_page(total)} 页"]):
        toc_text(pdf, x, y, value, right=True)
    pdf.showPage()


def main():
    register_fonts()
    groups = {k: [] for k in SECTIONS}
    files = []
    print("正在读取工作树并核对高亮与折行…", flush=True)
    for i, name in enumerate(sources()):
        file = Source(name, f"file{i}")
        if name == LAKE:
            continue
        file.load()
        groups[section(name)].append(file)
        files.append(file)
    if not files or not any(f.name.startswith("src/") for f in files):
        raise ValueError("没有找到课程源程序，已取消导出。")
    groups = {k: v for k, v in groups.items() if v}
    chapters = {key: f"{i} {SECTIONS[key]}" for i, key in enumerate(groups, 2)}
    for group in groups.values():
        group.sort(key=lambda f: (subsection(f), f.name))
    # Lake 清单是运行资源，仅保留索引说明，不计入正文、书签和文件统计。
    index = files.copy()
    if (ROOT / LAKE).is_file():
        index.append(Source(LAKE, ""))
    trees = tree_pages(index)
    pages = paginate(groups, 2 + len(trees))
    total = 1 + len(trees) + len(pages)
    print(f"正在生成 {len(files)} 个文件，共 {total} 页…", flush=True)
    # 完整写入并检查后才替换上一版。
    with tempfile.TemporaryDirectory(dir=DOCS) as temp:
        path = Path(temp) / OUTPUT.name
        pdf = Canvas(str(path), pagesize=A4, pageCompression=1, initialFontName="TimesNR")
        pdf.addPageLabel(0, prefix="目录")
        pdf.addPageLabel(1, style="D", start=1)
        cover(pdf, groups, total, chapters)
        render_tree(pdf, trees)
        render_code(pdf, pages, chapters)
        pdf.save()
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if len(reader.pages) != total or any(
                abs(float(p.mediabox.width) - W) > .01 or abs(float(p.mediabox.height) - H) > .01
                for p in reader.pages
            ):
                raise ValueError("页数或 A4 纸张尺寸校验失败")
            destinations = {d.title: reader.get_destination_page_number(d) + 1
                            for group in reader.outline if isinstance(group, list) for d in group}
            if destinations != {f.name: f.page for f in files}:
                raise ValueError("文件书签校验失败")
        path.replace(OUTPUT)
    print(f"已导出 {OUTPUT}")


if __name__ == "__main__":
    main()
