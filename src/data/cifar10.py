"""Self-contained CIFAR-10 data pipeline without torchvision."""

from __future__ import annotations

import pickle
import random
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from src.config import DatasetConfig, RetrainConfig, SearchConfig
from src.utils.io import ensure_dir
from src.utils.reproducibility import seed_worker


class Compose:
    def __init__(self, transforms: list[Callable[[Image.Image | torch.Tensor], Image.Image | torch.Tensor]]) -> None:
        self.transforms = transforms

    def __call__(self, image: Image.Image | torch.Tensor) -> Image.Image | torch.Tensor:
        output = image
        for transform in self.transforms:
            output = transform(output)
        return output


class RandomCrop:
    def __init__(self, size: int, padding: int = 0) -> None:
        self.size = size
        self.padding = padding

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.padding > 0:
            image = ImageOps.expand(image, border=self.padding, fill=0)
        width, height = image.size
        max_left = width - self.size
        max_top = height - self.size
        left = random.randint(0, max_left)
        top = random.randint(0, max_top)
        return image.crop((left, top, left + self.size, top + self.size))


class RandomHorizontalFlip:
    def __init__(self, probability: float = 0.5) -> None:
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() < self.probability:
            return image.transpose(Image.FLIP_LEFT_RIGHT)
        return image


class ToTensor:
    def __call__(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1)


class Normalize:
    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.mean) / self.std


class Cutout:
    def __init__(self, length: int) -> None:
        self.length = length

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        _, height, width = image.shape
        center_y = random.randint(0, height - 1)
        center_x = random.randint(0, width - 1)
        half = self.length // 2
        y1 = max(0, center_y - half)
        y2 = min(height, center_y + half)
        x1 = max(0, center_x - half)
        x2 = min(width, center_x + half)
        image[:, y1:y2, x1:x2] = 0.0
        return image


class CIFAR10Dataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: list[int],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item_index = self.indices[index]
        image = Image.fromarray(self.images[item_index])
        tensor = self.transform(image)
        label = int(self.labels[item_index])
        return tensor, label


@dataclass
class DataLoaders:
    train: DataLoader[tuple[torch.Tensor, int]]
    val: DataLoader[tuple[torch.Tensor, int]]
    test: DataLoader[tuple[torch.Tensor, int]]


class CIFAR10DataModule:
    def __init__(self, dataset_config: DatasetConfig, seed: int) -> None:
        self.dataset_config = dataset_config
        self.seed = seed
        self.root = Path(dataset_config.root)
        self.extracted_dir = self.root / dataset_config.extracted_dir
        self._train_images: np.ndarray | None = None
        self._train_labels: np.ndarray | None = None
        self._test_images: np.ndarray | None = None
        self._test_labels: np.ndarray | None = None
        self._train_indices: list[int] | None = None
        self._val_indices: list[int] | None = None

    def prepare_data(self) -> None:
        ensure_dir(self.root)
        if not self.extracted_dir.exists():
            archive_path = self.root / self.dataset_config.archive_name
            if not archive_path.exists():
                urllib.request.urlretrieve(self.dataset_config.download_url, archive_path)
            with tarfile.open(archive_path, "r:gz") as archive:
                archive.extractall(self.root)

    def setup(self) -> None:
        if self._train_images is not None:
            return
        self.prepare_data()

        train_images: list[np.ndarray] = []
        train_labels: list[int] = []
        for batch_index in range(1, 6):
            batch_path = self.extracted_dir / f"data_batch_{batch_index}"
            with batch_path.open("rb") as handle:
                batch = pickle.load(handle, encoding="latin1")
            images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            labels = np.asarray(batch["labels"], dtype=np.int64)
            train_images.append(images)
            train_labels.extend(labels.tolist())

        test_path = self.extracted_dir / "test_batch"
        with test_path.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        test_images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        test_labels = np.asarray(batch["labels"], dtype=np.int64)

        self._train_images = np.concatenate(train_images, axis=0)
        self._train_labels = np.asarray(train_labels, dtype=np.int64)
        self._test_images = test_images
        self._test_labels = test_labels

        expected_total = self.dataset_config.train_size + self.dataset_config.val_size
        if len(self._train_images) != expected_total:
            raise ValueError(
                f"CIFAR-10 split mismatch: expected {expected_total} train+val images, "
                f"found {len(self._train_images)}."
            )
        if len(self._test_images) != self.dataset_config.test_size:
            raise ValueError(
                f"CIFAR-10 test split mismatch: expected {self.dataset_config.test_size} "
                f"images, found {len(self._test_images)}."
            )

        generator = torch.Generator().manual_seed(self.seed)
        permutation = torch.randperm(len(self._train_images), generator=generator).tolist()
        self._train_indices = permutation[: self.dataset_config.train_size]
        self._val_indices = permutation[self.dataset_config.train_size :]

    def _build_transform(self, cutout_length: int | None = None) -> Compose:
        transforms: list[Callable[[Image.Image | torch.Tensor], Image.Image | torch.Tensor]] = [
            RandomCrop(self.dataset_config.image_size, padding=4),
            RandomHorizontalFlip(),
            ToTensor(),
            Normalize(self.dataset_config.mean, self.dataset_config.std),
        ]
        if cutout_length is not None and cutout_length > 0:
            transforms.append(Cutout(length=cutout_length))
        return Compose(transforms)

    def _build_eval_transform(self) -> Compose:
        return Compose([ToTensor(), Normalize(self.dataset_config.mean, self.dataset_config.std)])

    def _make_loader(
        self,
        dataset: Dataset[tuple[torch.Tensor, int]],
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader[tuple[torch.Tensor, int]]:
        generator = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.dataset_config.num_workers,
            pin_memory=self.dataset_config.pin_memory and torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=generator,
        )

    def get_search_loaders(self, search_config: SearchConfig) -> DataLoaders:
        self.setup()
        assert self._train_images is not None
        assert self._train_labels is not None
        assert self._test_images is not None
        assert self._test_labels is not None
        assert self._train_indices is not None
        assert self._val_indices is not None

        train_dataset = CIFAR10Dataset(
            self._train_images,
            self._train_labels,
            self._train_indices,
            transform=self._build_transform(cutout_length=None),
        )
        val_dataset = CIFAR10Dataset(
            self._train_images,
            self._train_labels,
            self._val_indices,
            transform=self._build_eval_transform(),
        )
        test_dataset = CIFAR10Dataset(
            self._test_images,
            self._test_labels,
            list(range(len(self._test_images))),
            transform=self._build_eval_transform(),
        )
        return DataLoaders(
            train=self._make_loader(train_dataset, search_config.batch_size, shuffle=True),
            val=self._make_loader(val_dataset, search_config.batch_size, shuffle=False),
            test=self._make_loader(test_dataset, search_config.batch_size, shuffle=False),
        )

    def get_retrain_loaders(self, retrain_config: RetrainConfig) -> DataLoaders:
        self.setup()
        assert self._train_images is not None
        assert self._train_labels is not None
        assert self._test_images is not None
        assert self._test_labels is not None
        assert self._train_indices is not None
        assert self._val_indices is not None

        train_transform = self._build_transform(
            cutout_length=retrain_config.cutout_length if retrain_config.cutout else None
        )

        train_dataset = CIFAR10Dataset(
            self._train_images,
            self._train_labels,
            self._train_indices,
            transform=train_transform,
        )
        val_dataset = CIFAR10Dataset(
            self._train_images,
            self._train_labels,
            self._val_indices,
            transform=self._build_eval_transform(),
        )
        test_dataset = CIFAR10Dataset(
            self._test_images,
            self._test_labels,
            list(range(len(self._test_images))),
            transform=self._build_eval_transform(),
        )
        return DataLoaders(
            train=self._make_loader(train_dataset, retrain_config.batch_size, shuffle=True),
            val=self._make_loader(val_dataset, retrain_config.batch_size, shuffle=False),
            test=self._make_loader(test_dataset, retrain_config.batch_size, shuffle=False),
        )
