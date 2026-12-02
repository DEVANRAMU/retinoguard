from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import lightning as L

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_path(value: str, root: str | Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else Path(root) / path


def grading_transforms(image_size: int, train: bool = False):
    ops = [T.Resize((image_size, image_size))]
    if train:
        ops += [T.RandomHorizontalFlip(p=0.5), T.RandomRotation(10),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.08)]
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


class FundusCSVDataset(Dataset):
    """CSV columns: image_path,label. Optional patient_id is retained as metadata."""
    def __init__(self, csv_path: str, data_root: str = ".", image_size: int = 224, train: bool = False):
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")
        self.frame = pd.read_csv(self.csv_path)
        required = {"image_path", "label"}
        missing = required - set(self.frame.columns)
        if missing:
            raise ValueError(f"{self.csv_path} missing required columns: {sorted(missing)}")
        self.frame["label"] = pd.to_numeric(self.frame["label"], errors="raise").astype(int)
        bad = sorted(set(self.frame.label) - set(range(5)))
        if bad:
            raise ValueError(f"DR labels must be integers 0..4; found: {bad}")
        self.root = Path(data_root)
        self.transform = grading_transforms(image_size, train)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = resolve_path(row.image_path, self.root)
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in CSV does not exist: {path}")
        with Image.open(path) as im:
            image = self.transform(im.convert("RGB"))
        return image, torch.tensor(int(row.label), dtype=torch.long)


class DRDataModule(L.LightningDataModule):
    def __init__(self, train_csv, val_csv, data_root=".", image_size=224, batch_size=16,
                 num_workers=0, use_class_weights=True):
        super().__init__()
        self.train_csv, self.val_csv = train_csv, val_csv
        self.data_root, self.image_size = data_root, int(image_size)
        self.batch_size, self.num_workers = int(batch_size), int(num_workers)
        self.use_class_weights = bool(use_class_weights)

    def setup(self, stage=None):
        self.train_ds = FundusCSVDataset(self.train_csv, self.data_root, self.image_size, train=True)
        self.val_ds = FundusCSVDataset(self.val_csv, self.data_root, self.image_size, train=False)
        counts = self.train_ds.frame.label.value_counts().to_dict()
        missing = [c for c in range(5) if counts.get(c, 0) == 0]
        if missing:
            raise ValueError(f"Training split has no examples for DR classes {missing}. Check labels/split.")
        n = len(self.train_ds)
        self.class_weights = torch.tensor([n / (5.0 * counts[c]) for c in range(5)], dtype=torch.float32) if self.use_class_weights else None

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, pin_memory=torch.cuda.is_available())

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, pin_memory=torch.cuda.is_available())


class LesionMaskDataset(Dataset):
    """CSV columns image_path,mask_path. Mask values: 0 background, 1..3 lesion types."""
    def __init__(self, csv_path, data_root=".", image_size=512, train=False):
        self.frame = pd.read_csv(csv_path)
        if not {"image_path", "mask_path"}.issubset(self.frame.columns):
            raise ValueError("Segmentation CSV needs image_path and mask_path columns")
        self.root, self.image_size, self.train = Path(data_root), int(image_size), bool(train)

    def __len__(self): return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        ip, mp = resolve_path(row.image_path, self.root), resolve_path(row.mask_path, self.root)
        if not ip.is_file() or not mp.is_file():
            raise FileNotFoundError(f"Missing image/mask pair: {ip} / {mp}")
        image = Image.open(ip).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        mask = Image.open(mp).convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        if self.train and torch.rand(()) < 0.5:
            image, mask = T.functional.hflip(image), T.functional.hflip(mask)
        if self.train and torch.rand(()) < 0.5:
            image, mask = T.functional.vflip(image), T.functional.vflip(mask)
        x = T.ToTensor()(image)
        x = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(x)
        y = torch.as_tensor(__import__('numpy').array(mask), dtype=torch.long)
        if int(y.max()) > 3:
            raise ValueError(f"Mask {mp} has value >3; expected labels 0..3")
        return x, y


class SegmentationDataModule(L.LightningDataModule):
    def __init__(self, train_csv, val_csv, data_root=".", image_size=512, batch_size=4, num_workers=0):
        super().__init__(); self.train_csv=train_csv; self.val_csv=val_csv; self.data_root=data_root
        self.image_size=image_size; self.batch_size=batch_size; self.num_workers=num_workers
    def setup(self, stage=None):
        self.train_ds=LesionMaskDataset(self.train_csv,self.data_root,self.image_size,True)
        self.val_ds=LesionMaskDataset(self.val_csv,self.data_root,self.image_size,False)
    def train_dataloader(self):
        return DataLoader(self.train_ds,batch_size=self.batch_size,shuffle=True,num_workers=self.num_workers)
    def val_dataloader(self):
        return DataLoader(self.val_ds,batch_size=self.batch_size,shuffle=False,num_workers=self.num_workers)
