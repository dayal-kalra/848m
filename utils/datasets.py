from pathlib import Path
from typing import Callable, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


MATERIAL_CLASSES = {
    0: "Wood",
    1: "Steel",
    2: "Polycarbonate",
    3: "Plastic",
    4: "Iron",
    5: "Ceramic",
    6: "Glass",
}


def get_train_transform(img_size: int = 224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_test_transform(img_size: int = 224, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class SingleModalImageDataset(Dataset):
    """Single-modal ObjectFolder dataset for vision/audio/tactile."""

    def __init__(
        self,
        root_dir: str,
        modality: str,
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        assert modality in {"vision", "audio", "tactile"}
        assert split in {"train", "test"}

        self.root = Path(root_dir)
        self.modality = modality
        self.split = split
        self.transform = transform

        self.samples = []
        modal_root = self.root / split / modality
        if not modal_root.exists():
            raise FileNotFoundError(f"Missing dataset path: {modal_root}")

        for class_dir in sorted(modal_root.iterdir()):
            if not class_dir.is_dir():
                continue
            label = int(class_dir.name)
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found under {modal_root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


class MultiModalImageDataset(Dataset):
    """Multi-modal ObjectFolder dataset aligned by sorted file order per class."""

    def __init__(self, root_dir: str, split: str = "train", transform: Optional[Callable] = None):
        assert split in {"train", "test"}
        self.root = Path(root_dir)
        self.split = split
        self.transform = transform

        self.samples = []

        vision_root = self.root / split / "vision"
        audio_root = self.root / split / "audio"
        tactile_root = self.root / split / "tactile"

        if not vision_root.exists() or not audio_root.exists() or not tactile_root.exists():
            raise FileNotFoundError(
                f"Missing one or more modality dirs under {self.root / split}:"
                f" vision={vision_root.exists()} audio={audio_root.exists()} tactile={tactile_root.exists()}"
            )

        classes = sorted([d for d in vision_root.iterdir() if d.is_dir()])
        for class_dir in classes:
            cls = class_dir.name
            label = int(cls)

            v_dir = vision_root / cls
            a_dir = audio_root / cls
            t_dir = tactile_root / cls

            v_files = sorted([p for p in v_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            a_files = sorted([p for p in a_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            t_files = sorted([p for p in t_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

            n = min(len(v_files), len(a_files), len(t_files))
            for i in range(n):
                self.samples.append((v_files[i], a_files[i], t_files[i], label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No multimodal samples found under {self.root / split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        v_path, a_path, t_path, label = self.samples[idx]

        vision = Image.open(v_path).convert("RGB")
        audio = Image.open(a_path).convert("RGB")
        tactile = Image.open(t_path).convert("RGB")

        if self.transform is not None:
            vision = self.transform(vision)
            audio = self.transform(audio)
            tactile = self.transform(tactile)

        return vision, audio, tactile, torch.tensor(label, dtype=torch.long)
