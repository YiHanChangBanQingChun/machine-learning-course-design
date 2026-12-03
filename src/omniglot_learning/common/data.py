"""加载 Omniglot 图像、划分数据并构建单样本评测任务。"""

from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image
import torch


TEST_ALPHABETS = (
    "Atlantean",
    "Ge_ez",
    "Glagolitic",
    "Gurmukhi",
    "Kannada",
    "Malayalam",
    "Manipuri",
    "Old_Church_Slavonic_(Cyrillic)",
    "Tengwar",
    "Tibetan",
)
TRAIN_DRAWERS = tuple(range(1, 13))
VALIDATION_DRAWERS = tuple(range(13, 17))
IMAGE_SIZE = 28
LARGER_IMAGE_SIZE = 32
ORIGINAL_IMAGE_SIZE = 105
SUPPORTED_IMAGE_SIZES = (IMAGE_SIZE, LARGER_IMAGE_SIZE, ORIGINAL_IMAGE_SIZE)
WAYS = 20
DRAWER_SLOTS = set(range(1, 21))


@dataclass(frozen=True)
class Corpus:
    """保存预处理后的图像及其按索引排列的原始路径。

    Attributes:
        images (torch.Tensor): 形状为 (N, 1, H, W) 的灰度张量，像素范围为 [0, 1]。
        relative_paths (tuple[str, ...]): 相对于 omniglot-py 的路径，与图像行一一对应。
    """

    images: torch.Tensor
    relative_paths: tuple[str, ...]


@dataclass(frozen=True)
class Split:
    """描述一个训练、验证或测试划分的索引。

    Attributes:
        name (str): 划分名称，可取 train、validation 或 test。
        alphabets (dict): 依次以字母表、字符目录和书写编号索引图像行。
        drawers_by_alphabet (dict[str, tuple[int, ...]]): 每个字母表使用的书写编号。
    """

    name: str
    alphabets: dict[str, dict[str, dict[int, int]]]
    drawers_by_alphabet: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class Episode:
    """保存一组同字母表内的 20-way 1-shot 评测任务。

    Attributes:
        run (str): 评测组的标识。
        alphabet (str): 查询图和候选图所属的字母表。
        query_drawer (int): 查询图使用的书写编号。
        support_drawer (int): 候选图使用的书写编号。
        class_names (tuple[str, ...]): 按查询顺序排列的字符类别。
        support_class_names (tuple[str, ...]): 按候选顺序排列的字符类别。
        query_indices (tuple[int, ...]): 20 张查询图在图像库中的索引。
        support_indices (tuple[int, ...]): 20 张候选图在图像库中的索引。
        target_indices (tuple[int, ...]): 按查询顺序排列的正确候选位置，从 0 开始。
    """

    run: str
    alphabet: str
    query_drawer: int
    support_drawer: int
    class_names: tuple[str, ...]
    support_class_names: tuple[str, ...]
    query_indices: tuple[int, ...]
    support_indices: tuple[int, ...]
    target_indices: tuple[int, ...]


def _official_runs() -> list[dict[str, Any]]:
    """读取通过原始图像像素匹配得到的 Lake 测试清单。

    Returns:
        list[dict[str, Any]]: 按原顺序排列的 20 组测试记录。

    Raises:
        FileNotFoundError: 项目资源中缺少评测清单。
        ValueError: 测试清单的字母表或每个字母表的评测组数不符合协议。
    """
    manifest = files(__package__).joinpath("lake_test_episodes.json")
    with manifest.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    runs = data["runs"]
    run_counts = Counter()
    for run in runs:
        run_counts[run["alphabet"]] += 1
    if set(run_counts) != set(TEST_ALPHABETS) or set(run_counts.values()) != {2}:
        raise ValueError("作者轮次应覆盖十个测试字母表，每个字母表两组")
    return runs


def _alphabet_paths(directory: Path, expected_count: int) -> dict[str, Path]:
    """列出原始数据包中的字母表目录并校验数量。

    Args:
        directory (Path): 解压后的背景集或评估集目录。
        expected_count (int): 预期的字母表数量。

    Returns:
        dict[str, Path]: 字母表名称到目录路径的映射，按路径排序。

    Raises:
        FileNotFoundError: 指定的数据目录不存在。
        ValueError: 字母表目录数量与预期不一致。
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"找不到 Omniglot 图像目录：{directory}")
    alphabets = {}
    for path in sorted(directory.iterdir()):
        if path.is_dir() and not path.name.startswith("."):
            alphabets[path.name] = path
    if len(alphabets) != expected_count:
        raise ValueError(f"{directory} 应包含 {expected_count} 个字母表，实际 {len(alphabets)}")
    return alphabets


def read_image(path: Path, image_size: int) -> np.ndarray:
    """读取原始图像，按所选分辨率预处理并反转像素。

    Args:
        path (Path): 待读取的 105×105 Omniglot 图像路径。
        image_size (int): 输出边长，取 28、32 或 105。缩图使用双线性插值。

    Returns:
        np.ndarray: 形状为 (H, W) 的 float32 数组，黑底亮笔画，像素范围为 [0, 1]。

    Raises:
        FileNotFoundError: 图像文件不存在。
        ValueError: 输出分辨率无效，或原始图像尺寸与 105×105 不符。
    """
    if image_size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(f"图像边长须为 {SUPPORTED_IMAGE_SIZES} 之一")
    with Image.open(path) as image:
        if image.size != (ORIGINAL_IMAGE_SIZE, ORIGINAL_IMAGE_SIZE):
            raise ValueError(f"预期 105×105 的原始 PNG：{path}")
        grayscale = image.convert("L")
        if image_size != ORIGINAL_IMAGE_SIZE:
            grayscale = grayscale.resize((image_size, image_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(grayscale, dtype=np.float32)
    inverted_pixels = (255.0 - pixels) / 255.0
    return inverted_pixels


def _append_split(
    name: str,
    alphabet_paths: dict[str, Path],
    drawers_by_alphabet: dict[str, tuple[int, ...]],
    data_directory: Path,
    relative_paths: list[str],
) -> Split:
    """校验字符目录，并把选定图像登记到共享路径表。

    Args:
        name (str): 划分名称。
        alphabet_paths (dict[str, Path]): 字母表名称到目录路径的映射。
        drawers_by_alphabet (dict[str, tuple[int, ...]]): 每个字母表允许使用的书写编号。
        data_directory (Path): 用于生成相对路径的 omniglot-py 目录。
        relative_paths (list[str]): 跨划分共享的路径表，本函数会向其追加索引对应的路径。

    Returns:
        Split: 包含字母表、字符、书写编号及图像索引的划分。

    Raises:
        ValueError: 书写编号重复或不完整，或者字母表中的字符不足两个。
    """
    alphabet_index = {}
    for alphabet, alphabet_path in alphabet_paths.items():
        character_index = {}
        permitted_drawers = drawers_by_alphabet[alphabet]
        for character_path in sorted(alphabet_path.glob("character*")):
            if not character_path.is_dir():
                continue
            image_paths = {}
            for image_path in sorted(character_path.glob("*.png")):
                drawer = int(image_path.stem.rsplit("_", 1)[1])
                if drawer in image_paths:
                    raise ValueError(f"发现重复的书写编号：{image_path}")
                image_paths[drawer] = image_path
            if set(image_paths) != DRAWER_SLOTS:
                raise ValueError(f"字符目录应恰好包含编号 01 至 20：{character_path}")
            drawer_index = {}
            for drawer in permitted_drawers:
                image_path = image_paths[drawer]
                drawer_index[drawer] = len(relative_paths)
                relative_path = image_path.relative_to(data_directory).as_posix()
                relative_paths.append(relative_path)
            character_index[character_path.name] = drawer_index
        if len(character_index) < 2:
            raise ValueError(f"字母表应至少包含两个字符：{alphabet_path}")
        alphabet_index[alphabet] = character_index
    split = Split(name, alphabet_index, drawers_by_alphabet)
    return split


def load_data(root: Path, image_size: int = IMAGE_SIZE) -> tuple[Corpus, Split, Split, Split]:
    """载入图像并建立互不重叠的训练、验证和测试划分。

    Args:
        root (Path): 包含 omniglot-py 的数据目录，或 omniglot-py 目录本身。
        image_size (int): 课程版为 28，任务 1 的尺寸对照为 32，论文版为 105。

    Returns:
        tuple[Corpus, Split, Split, Split]: 图像库及依次排列的训练、验证和测试划分。

    Raises:
        FileNotFoundError: 数据目录、原始图像或评测清单缺失。
        ValueError: 输入尺寸不受支持，或者原始数据及评测记录不符合划分约定。
    """
    if image_size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(f"图像边长须为 {SUPPORTED_IMAGE_SIZES} 之一")
    data_directory = Path(root)
    if data_directory.name != "omniglot-py":
        data_directory = data_directory / "omniglot-py"
    train_alphabets = _alphabet_paths(data_directory / "images_background", 30)
    public_evaluation = _alphabet_paths(data_directory / "images_evaluation", 20)
    if set(train_alphabets) & set(public_evaluation):
        raise ValueError("两个原始图像划分的字母表存在重叠")
    if not set(TEST_ALPHABETS).issubset(public_evaluation):
        raise ValueError("原始评估目录中缺少讲义指定的测试字母表")

    # 保留公开版的 30 个背景字母表。评估包中的 20 个字母表再分为验证集和测试集。
    test_alphabets = {}
    validation_alphabets = {}
    for alphabet, path in public_evaluation.items():
        if alphabet in TEST_ALPHABETS:
            test_alphabets[alphabet] = path
        else:
            validation_alphabets[alphabet] = path
    train_drawers = dict.fromkeys(train_alphabets, TRAIN_DRAWERS)
    validation_drawers = dict.fromkeys(validation_alphabets, VALIDATION_DRAWERS)
    # 每个字母表先选择整组书写编号，该表内的所有字符沿用同一组。
    # 公共后缀用于表内配对，无法据此重建跨表的参与者身份。

    # 文件名后缀是字母表内书写编号。测试使用作者固定轮次里的四个编号。
    test_drawer_sets = {}
    for alphabet in TEST_ALPHABETS:
        test_drawer_sets[alphabet] = set()
    test_runs = _official_runs()
    for test_run in test_runs:
        alphabet = test_run["alphabet"]
        test_drawer_sets[alphabet].add(test_run["query_drawer"])
        test_drawer_sets[alphabet].add(test_run["support_drawer"])
    test_drawers = {}
    for alphabet, drawers in test_drawer_sets.items():
        if len(drawers) != 4 or not drawers.issubset(DRAWER_SLOTS):
            raise ValueError(f"作者轮次中应包含四个测试书写编号：{alphabet}")
        test_drawers[alphabet] = tuple(sorted(drawers))

    relative_paths = []
    train = _append_split("train", train_alphabets, train_drawers, data_directory, relative_paths)
    validation = _append_split(
        "validation", validation_alphabets, validation_drawers, data_directory, relative_paths,
    )
    test = _append_split("test", test_alphabets, test_drawers, data_directory, relative_paths)

    # 通过字符总数和评测清单中的图像路径核对数据是否齐全。
    class_count = 0
    for split in (train, validation, test):
        for characters in split.alphabets.values():
            class_count += len(characters)
    if class_count != 1623:
        raise ValueError(f"Omniglot 应包含 1623 个字符类别，实际 {class_count}")
    path_set = set(relative_paths)
    for test_run in test_runs:
        for field in ("query_paths", "support_paths"):
            if not set(test_run[field]).issubset(path_set):
                raise ValueError(f"缺少作者评测轮次的图像：{test_run['run']}")

    # 直接填充最终缓冲区，避免原生分辨率下同时持有两份全部图像。
    stacked_pixels = np.empty((len(relative_paths), image_size, image_size), dtype=np.float32)
    for index, relative_path in enumerate(relative_paths):
        image_path = data_directory / relative_path
        stacked_pixels[index] = read_image(image_path, image_size)
    image_tensor = torch.from_numpy(stacked_pixels).unsqueeze(1)
    corpus = Corpus(image_tensor, tuple(relative_paths))
    return corpus, train, validation, test


def _test_episodes(split: Split) -> list[Episode]:
    """把 Lake 测试清单映射到本地图像索引，保留原始顺序。

    Args:
        split (Split): 包含清单所需图像的测试划分。

    Returns:
        list[Episode]: 20 组测试任务，每组保留原始查询顺序、候选顺序和正确候选位置。

    Raises:
        ValueError: 清单中的查询数、候选数、类别集合或正确候选映射无效。
    """
    episodes = []
    for test_run in _official_runs():
        # 作者轮次的查询和候选图都应恰有 20 张，且类别集合一致。正确候选索引应映射到候选类别。
        alphabet = test_run["alphabet"]
        characters = split.alphabets[alphabet]
        query_drawer = test_run["query_drawer"]
        support_drawer = test_run["support_drawer"]
        query_classes = []
        query_indices = []
        for path in test_run["query_paths"]:
            class_name = Path(path).parent.name
            query_classes.append(class_name)
            query_indices.append(characters[class_name][query_drawer])
        support_classes = []
        support_indices = []
        for path in test_run["support_paths"]:
            class_name = Path(path).parent.name
            support_classes.append(class_name)
            support_indices.append(characters[class_name][support_drawer])
        targets = test_run["target_indices"]
        if len(query_classes) != WAYS or len(support_classes) != WAYS:
            raise ValueError(f"作者轮次的查询和候选图都应恰有 20 张：{test_run['run']}")
        if len(set(query_classes)) != WAYS or set(query_classes) != set(support_classes):
            raise ValueError(f"作者轮次的查询和候选类别不一致：{test_run['run']}")
        for class_name, target in zip(query_classes, targets, strict=True):
            if class_name != support_classes[target]:
                raise ValueError(f"作者轮次的正确候选索引错误：{test_run['run']}")
        episode = Episode(
            test_run["run"], alphabet, query_drawer, support_drawer,
            tuple(query_classes), tuple(support_classes), tuple(query_indices),
            tuple(support_indices), tuple(targets),
        )
        episodes.append(episode)
    return episodes


def build_episodes(split: Split, rounds: int, seed: int, *, random_alphabets: bool = False) -> list[Episode]:
    """构造同字母表内的 20-way 1-shot 验证或测试任务。

    Args:
        split (Split): 验证或测试划分。
        rounds (int): 评测组数，每组包含 20 次查询。测试固定为 20 组。
        seed (int): 验证任务的抽样种子。测试直接使用 Lake 清单。
        random_alphabets (bool): 验证时每组独立均匀抽取字母表。默认按乱序字母表轮流取样。

    Returns:
        list[Episode]: 包含查询、候选及正确位置的评测组列表。

    Raises:
        ValueError: 划分不支持评测、组数不符合协议，或验证字母表不足 20 个字符。
    """
    if split.name == "test":
        if rounds != 20:
            raise ValueError("测试固定使用作者提供的 20 组、400 次查询")
        episodes = _test_episodes(split)
        return episodes

    if split.name != "validation":
        raise ValueError("20-way 轮次只用于验证和测试划分")
    if rounds < 1:
        raise ValueError("至少需要一组验证任务")
    if not random_alphabets and rounds < len(split.alphabets):
        raise ValueError("验证轮次应覆盖每个验证字母表")
    rng = random.Random(seed)
    alphabet_names = sorted(split.alphabets)
    if not random_alphabets:
        rng.shuffle(alphabet_names)
    episodes = []
    for index in range(rounds):
        # Koch 学位论文附录 A.1 从可用字母表中独立抽取每组的字母表。
        if random_alphabets:
            alphabet = rng.choice(alphabet_names)
        else:
            alphabet = alphabet_names[index % len(alphabet_names)]
        characters = split.alphabets[alphabet]
        if len(characters) < WAYS:
            raise ValueError(f"验证字母表不足 {WAYS} 个字符：{alphabet}")
        class_names = tuple(rng.sample(sorted(characters), WAYS))
        drawers = split.drawers_by_alphabet[alphabet]
        query_drawer, support_drawer = rng.sample(drawers, 2)
        query_indices = []
        support_indices = []
        for class_name in class_names:
            query_indices.append(characters[class_name][query_drawer])
            support_indices.append(characters[class_name][support_drawer])
        targets = tuple(range(WAYS))
        run_name = f"val{index + 1:02d}"
        episode = Episode(
            run_name, alphabet, query_drawer, support_drawer, class_names, class_names,
            tuple(query_indices), tuple(support_indices), targets,
        )
        episodes.append(episode)
    return episodes
