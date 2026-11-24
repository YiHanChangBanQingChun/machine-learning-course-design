"""Image normalization and same-alphabet episodic training."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from omniglot_learning.common.data import WAYS, Corpus, Split, load_data

IMAGE_SIZE = 40


def load_experiment_data(root: Path, image_size: int = IMAGE_SIZE) -> tuple[Corpus, Split, Split, Split]:
    """Keep the Task 1 indices and center each glyph by its own ink bounds."""
    corpus, train, validation, test = load_data(root, image_size=105)
    pixels = np.zeros((len(corpus.relative_paths), 1, image_size, image_size), dtype=np.float32)
    ink_size = round(image_size * 0.85)
    for index, source in enumerate(corpus.images[:, 0].numpy()):
        rows, columns = np.nonzero(source >= 0.25)
        if not rows.size:
            continue
        crop = source[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
        height, width = crop.shape
        scale = ink_size / max(height, width)
        resized_width, resized_height = max(1, round(width * scale)), max(1, round(height * scale))
        image = Image.fromarray((255 * crop).round().astype(np.uint8))
        resized = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
        top = (image_size - resized_height) // 2
        left = (image_size - resized_width) // 2
        pixels[index, 0, top:top + resized_height, left:left + resized_width] = np.asarray(resized) / 255.0
    return Corpus(torch.from_numpy(pixels), corpus.relative_paths), train, validation, test


class TrainEpisodes:
    """Sample one support and several distinct queries for each chosen class.

    Sample alphabets uniformly. For alphabets with fewer than 20 characters,
    retain every class and fill the remaining slots with other training classes.
    """

    def __init__(self, split: Split, queries: int) -> None:
        self.queries = queries
        self.alphabet_classes = []
        self.other_classes = []
        by_alphabet = defaultdict(list)
        pictures = []
        for alphabet, characters in split.alphabets.items():
            for drawers in characters.values():
                by_alphabet[alphabet].append(len(pictures))
                pictures.append(list(drawers.values()))
        self.pictures = np.array(pictures)
        self.class_count = len(pictures)
        all_classes = np.arange(self.class_count)
        for classes in by_alphabet.values():
            self.alphabet_classes.append(np.array(classes))
            self.other_classes.append(np.setdiff1d(all_classes, classes))

    def sample(self, rng: np.random.Generator, episodes: int) -> tuple[np.ndarray, np.ndarray]:
        classes = []
        slots = []
        for selected in rng.integers(len(self.alphabet_classes), size=episodes):
            alphabet = self.alphabet_classes[selected]
            if len(alphabet) >= WAYS:
                classes.append(rng.choice(alphabet, WAYS, replace=False))
            else:
                other = rng.choice(self.other_classes[selected], WAYS - len(alphabet), replace=False)
                classes.append(np.concatenate((alphabet, other)))
            # Use distinct drawer slots within each class and a common support drawer.
            drawers = rng.permutation(self.pictures.shape[1])[:self.queries + 1]
            slots.append(drawers)
        labels = np.stack(classes)
        indices = self.pictures[labels[:, :, None], np.stack(slots)[:, None, :]]
        return indices, labels


def augment(images: torch.Tensor, strength: float, rotations: torch.Tensor, elastic: float = 0.0) -> torch.Tensor:
    """Apply independent affine changes with optional episode-wise quarter turns."""
    count = len(images)
    noise = 2 * torch.rand((7, count), device=images.device) - 1
    angle = (0.32 * strength) * noise[0] + rotations
    sine, cosine = angle.sin(), angle.cos()
    scale_x = 1 + (0.20 * strength) * noise[1]
    scale_y = 1 + (0.20 * strength) * noise[2]
    shear_x = (0.18 * strength) * noise[3]
    shear_y = (0.18 * strength) * noise[4]
    move_x = (0.13 * strength) * noise[5]
    move_y = (0.13 * strength) * noise[6]
    transforms = torch.stack((
        cosine * scale_x + sine * shear_y,
        -sine * scale_y + cosine * shear_x,
        move_x,
        sine * scale_x + cosine * shear_y,
        cosine * scale_y - sine * shear_x,
        move_y,
    ), dim=-1).reshape(count, 2, 3)
    grid = F.affine_grid(transforms, images.shape, align_corners=False)
    if elastic:
        controls = 2 * torch.rand((count, 2, 4, 4), device=images.device) - 1
        offsets = F.interpolate(controls, size=images.shape[-2:], mode="bicubic", align_corners=False)
        grid = grid + elastic * offsets.permute(0, 2, 3, 1)
    return F.grid_sample(images, grid, align_corners=False)
