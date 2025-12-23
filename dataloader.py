from datasets import load_dataset
import torch
from torch.utils.data import Dataset, DataLoader


class LeRobotActionDataset(Dataset):
    def __init__(self, dataset_dir):
        import os
        import pyarrow.parquet as pq

        self.actions = []
        for filename in os.listdir(dataset_dir):
            filepath = os.path.join(dataset_dir, filename)
            table = pq.read_table(filepath)
            df = table.to_pandas()

            actions = [torch.tensor(a[14:34], dtype=torch.float32)
                                        for a in df["action"]]

            self.actions = self.actions + actions

        self.actions = torch.stack(self.actions, dim=0)
        print(self.actions.shape)

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        return self.actions[idx]


if __name__=='__main__':
    parquet_dir = '/home/ubuntu/action_vae/Pick_pasta_2/data/chunk-000'

    torch_dataset = LeRobotActionDataset(parquet_dir)

    loader = DataLoader(torch_dataset, batch_size=64, shuffle=True)

    # 테스트
    print("Test---")
    for batch in loader:
        print(batch.shape)  # (64, 20)
        break

