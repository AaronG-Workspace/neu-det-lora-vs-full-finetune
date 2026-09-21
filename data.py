"""Data loading, MD5 dedup, stratified 70/15/15 split, and transforms for NEU-DET."""
import hashlib
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from models import get_image_stats

SEED = 42
SPLIT_DIR = Path("splits")
SPLIT_FRACS = (0.70, 0.15, 0.15)
IMG_SIZE = 224
BATCH_SIZE = 32


def read_data_root(path_file: str = "data_path.txt") -> Path:
    """Return the NEU-DET root from data_path.txt (UTF-8, or UTF-16 with BOM)."""
    if not Path(path_file).exists():
        raise FileNotFoundError(f"{path_file} not found: copy data_path.example.txt and set your NEU-DET path.")
    raw = Path(path_file).read_bytes()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return Path(raw.decode(enc).strip())


def md5_of(path: Path) -> str:
    """Return the MD5 hex digest of a file's bytes."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(root: Optional[Path] = None) -> pd.DataFrame:
    """Pool train/ and validation/ images and drop exact MD5 duplicates."""
    root = root or read_data_root()
    rows = [{"path": p.relative_to(root).as_posix(), "label": p.parent.name}
            for sub in ("train", "validation")
            for p in sorted((root / sub / "images").glob("*/*.jpg"))]
    df = pd.DataFrame(rows)
    df["md5"] = [md5_of(root / p) for p in df["path"]]
    dups = df[df.duplicated("md5", keep=False)]
    if len(dups):
        print(f"Dropping {df.duplicated('md5').sum()} duplicate(s):\n{dups[['path', 'md5']]}")
    return df.drop_duplicates("md5", keep="first").reset_index(drop=True)


def make_splits(seed: int = SEED) -> None:
    """Split once, stratified 70/15/15, and write splits/train.csv, val.csv, test.csv."""
    # Never re-split: a changed split would leak old test images into train.
    existing = [n for n in ("train", "val", "test") if (SPLIT_DIR / f"{n}.csv").exists()]
    if existing:
        print(f"Splits already exist in {SPLIT_DIR}/ ({', '.join(existing)}); not re-splitting.")
        return
    df = list_images()
    _, val_frac, test_frac = SPLIT_FRACS
    train, rest = train_test_split(df, test_size=val_frac + test_frac,
                                   stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=test_frac / (val_frac + test_frac),
                                 stratify=rest["label"], random_state=seed)
    SPLIT_DIR.mkdir(exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.sort_values("path").to_csv(SPLIT_DIR / f"{name}.csv", index=False)


def load_split(name: str) -> pd.DataFrame:
    """Read splits/<name>.csv (train, val, or test)."""
    return pd.read_csv(SPLIT_DIR / f"{name}.csv")


def class_names() -> list[str]:
    """Return the sorted class names; index order defines label ids."""
    return sorted(load_split("train")["label"].unique())


class SeededHFlip:
    """Horizontal flip (p=0.5) drawn from its own generator, so flips match across strategies."""

    def __init__(self, seed: int = SEED, p: float = 0.5):
        self.gen = torch.Generator().manual_seed(seed)  # independent of the global torch RNG
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        return TF.hflip(img) if torch.rand(1, generator=self.gen).item() < self.p else img


def build_transform(train: bool, perturb: Optional[Callable] = None) -> T.Compose:
    """Resize 200->224, flip if train, ToTensor, optional [0,1] perturb, then Normalize."""
    mean, std = get_image_stats()
    steps = [T.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        steps.append(SeededHFlip())
    steps.append(T.ToTensor())
    if perturb is not None:
        steps.append(T.Lambda(perturb))
    steps.append(T.Normalize(mean, std))
    return T.Compose(steps)


class DefectDataset(Dataset):
    """Images and integer labels for one split."""

    def __init__(self, df: pd.DataFrame, transform: T.Compose, root: Optional[Path] = None):
        root = root or read_data_root()
        idx = {c: i for i, c in enumerate(class_names())}
        self.paths = [root / p for p in df["path"]]
        self.labels = [idx[c] for c in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")  # grayscale JPG -> 3 channels
        return self.transform(img), self.labels[i]


def get_loaders(split: str, batch_size: int = BATCH_SIZE,
                perturb: Optional[Callable] = None) -> DataLoader:
    """Return a DataLoader for one split; flip and seeded shuffle on train only."""
    train = split == "train"
    ds = DefectDataset(load_split(split), build_transform(train, perturb))
    gen = torch.Generator().manual_seed(SEED) if train else None
    return DataLoader(ds, batch_size=batch_size, shuffle=train, generator=gen, num_workers=0)


if __name__ == "__main__":
    make_splits()
