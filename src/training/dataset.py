import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class CropDataset(Dataset):
    """Serves the 128x128 crops of one split ('train', 'val' or 'test').

    Returns (uint8 tensor of shape (128, 128, 3), integer label).
    The big crops file is opened in 'memory-map' mode, so only the crops
    we actually read are loaded from disk.
    """

    def __init__(self, split, crops_path="data/crops_128.npy",
                 table_path="data/nuclei.csv", splits_path="data/splits.csv"):
        df = pd.read_csv(table_path).merge(pd.read_csv(splits_path), on="patient")
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.ids = self.df["nucleus_id"].to_numpy()       # row numbers inside crops_128.npy
        self.labels = self.df["label"].to_numpy()
        self.crops = np.load(crops_path, mmap_mode="r")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        crop = np.array(self.crops[self.ids[i]])   # copy out of the memory map
        return torch.from_numpy(crop), int(self.labels[i])