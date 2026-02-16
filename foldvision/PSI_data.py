import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from os.path import join

from foldvision.dataloader import BoxSizeBatchSampler, get_input_matrix


class ProtSmilesDataset(Dataset):
    """
    Each row provides:
      - Protein ID (must exist as .npz under numpy_3D_point_lists/)
      - SMILES string
      - label
    """

    def __init__(self, data_path, rows_df, split_files_with_boxes, augment=True):
        self.data_path = data_path
        self.df = rows_df.reset_index(drop=True)
        self.split_files_with_boxes = split_files_with_boxes
        self.augment = bool(augment)

    def __len__(self):
        return len(self.df)

    def get_box_size(self, idx):
        pid = str(self.df.loc[idx, "Protein ID"])
        box_size_str = self.split_files_with_boxes[pid]
        box_size_list = box_size_str.strip("[]").split()
        return [int(x) for x in box_size_list]

    def __getitem__(self, idx):
        pid = str(self.df.loc[idx, "Protein ID"])
        smiles = str(self.df.loc[idx, "SMILES"])
        y = float(self.df.loc[idx, "label"])

        box_size = self.get_box_size(idx)
        X = get_input_matrix(
            join(self.data_path, "numpy_3D_point_lists", pid + ".npz"),
            box_size,
            augment=self.augment,
        )
        X = torch.from_numpy(X.astype(np.float32))  # (C, Z, Y, X)

        return X, smiles, torch.tensor(y, dtype=torch.float32), pid


def make_loader(dataset, tokenizer, batch_size, shuffle, num_workers, seed, smiles_max_length=256, return_smiles = False):
    """
    Reuses your BoxSizeBatchSampler to keep same-size proteins together.
    Tokenization happens in collate_fn.
    """
    sampler = BoxSizeBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_replicas=1,
        rank=0,
        seed=seed,
    )

    def collate_fn(batch):
        Xs, smiles_list, ys, pids = zip(*batch)
        X = torch.stack(Xs, dim=0)  # (B, C, Z, Y, X)
        y = torch.stack(ys, dim=0)  # (B,)

        tok = tokenizer(
            list(smiles_list),
            padding=True,
            truncation=True,
            max_length=int(smiles_max_length),
            return_tensors="pt",
        )
        if return_smiles:
            return X, tok, y, list(pids), list(smiles_list)
        return X, tok, y, list(pids)

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )
