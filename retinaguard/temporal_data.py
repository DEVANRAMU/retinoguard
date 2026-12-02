from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
import lightning as L
from .data import IMAGENET_MEAN, IMAGENET_STD, resolve_path


class LongitudinalPairDataset(Dataset):
    """Validated same-patient visit pairs for progression research.

    CSV columns: baseline_image_path, followup_image_path, progression_label,
    patient_id, baseline_date, followup_date.
    """
    required = {"baseline_image_path", "followup_image_path", "progression_label",
                "patient_id", "baseline_date", "followup_date"}
    def __init__(self, csv_path, data_root=".", image_size=224, train=False):
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Longitudinal CSV not found: {self.csv_path}")
        self.frame = pd.read_csv(self.csv_path)
        missing = self.required - set(self.frame.columns)
        if missing:
            raise ValueError(f"Longitudinal CSV missing required columns: {sorted(missing)}")
        if self.frame[list(self.required)].isna().any().any():
            raise ValueError("Longitudinal CSV contains missing required fields")
        self.frame["progression_label"] = pd.to_numeric(self.frame["progression_label"], errors="raise").astype(int)
        if not set(self.frame.progression_label).issubset({0, 1}):
            raise ValueError("progression_label must be 0 (no labelled progression) or 1 (progression)")
        b = pd.to_datetime(self.frame.baseline_date, errors="raise")
        f = pd.to_datetime(self.frame.followup_date, errors="raise")
        if not (f > b).all():
            raise ValueError("Every followup_date must be later than its baseline_date")
        self.root, self.image_size, self.train = Path(data_root), int(image_size), bool(train)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self): return len(self.frame)

    def _load_pair(self, bpath, fpath):
        bp, fp = resolve_path(bpath, self.root), resolve_path(fpath, self.root)
        if not bp.is_file() or not fp.is_file():
            raise FileNotFoundError(f"Missing paired visit image: {bp} / {fp}")
        b = Image.open(bp).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        f = Image.open(fp).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        if self.train and torch.rand(()) < 0.5:
            b, f = T.functional.hflip(b), T.functional.hflip(f)
        if self.train:
            angle = float(torch.empty(1).uniform_(-5, 5).item())
            b, f = T.functional.rotate(b, angle), T.functional.rotate(f, angle)
        return self.to_tensor(b), self.to_tensor(f)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        b, f = self._load_pair(row.baseline_image_path, row.followup_image_path)
        return b, f, torch.tensor(int(row.progression_label), dtype=torch.long)


class TemporalDataModule(L.LightningDataModule):
    def __init__(self, train_csv, val_csv, data_root=".", image_size=224, batch_size=8, num_workers=0):
        super().__init__(); self.train_csv=train_csv; self.val_csv=val_csv; self.data_root=data_root
        self.image_size=image_size; self.batch_size=batch_size; self.num_workers=num_workers
    def setup(self, stage=None):
        self.train_ds=LongitudinalPairDataset(self.train_csv,self.data_root,self.image_size,True)
        self.val_ds=LongitudinalPairDataset(self.val_csv,self.data_root,self.image_size,False)
        for name, ds in [("train",self.train_ds),("validation",self.val_ds)]:
            if ds.frame.patient_id.nunique() < 2:
                raise ValueError(f"{name} set has fewer than two unique patients; check patient-level split")
    def train_dataloader(self):
        return DataLoader(self.train_ds,batch_size=self.batch_size,shuffle=True,num_workers=self.num_workers)
    def val_dataloader(self):
        return DataLoader(self.val_ds,batch_size=self.batch_size,shuffle=False,num_workers=self.num_workers)
