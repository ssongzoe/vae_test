import numpy as np
import torch
from torch.utils.data import Dataset

class NPZJointDataset(Dataset):
    def __init__(self, npz_path: str, key: str = "q", normalize: bool = True):
        d = np.load(npz_path, allow_pickle=True)
        X = d[key].astype(np.float32)              # (N, 20)
        assert X.ndim == 2, X.shape

        self.mean = X.mean(axis=0, keepdims=True)
        self.std = X.std(axis=0, keepdims=True) + 1e-6
        # 정규화!!
        if normalize:
            X = (X - self.mean) / self.std

        self.X = X
        
        self.joint_names = d["joint_names"] if "joint_names" in d else None


    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx])       # (20,)