import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from collections import defaultdict
from os.path import join
import random
from scipy.ndimage import rotate


def rotate_volume(volume, angle_deg, plane='xy', reshape=False, order=1):
    """
    volume: 4D np.array of shape (Z, Y, X, C)
    angle_deg: rotation angle in degrees
    plane: which plane to rotate ('xy', 'xz', or 'yz')
    reshape: if True, enlarge array to fit rotated volume
    order: interpolation order (0=nearest, 1=linear, 3=cubic)
    """
    assert volume.ndim == 4, "Expected (Z, Y, X, C)"

    axes_map = {
        'xy': (1, 2),  # rotate in XY plane (around Z)
        'xz': (0, 2),  # rotate in XZ plane (around Y)
        'yz': (0, 1),  # rotate in YZ plane (around X)
    }
    axes = axes_map[plane]

    rotated = rotate(
        volume,
        angle=angle_deg,
        axes=axes,
        reshape=reshape,
        order=order,
        mode='nearest'
    )
    return rotated

def loader_function(
    data_path,
    filenames,
    split_files_with_boxes,
    batch_size,
    shuffle,
    num_workers,
    n_gpus,
    rank=0,
    seed=1,
    labels_dict = None,
    augment = True,
):

    dataset = CNN3D_Dataset(
        data_path=data_path,
        filenames=filenames,
        labels_dict=labels_dict,
        split_files_with_boxes=split_files_with_boxes,
        augment=augment,
    )

    sampler = BoxSizeBatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_replicas=n_gpus,
        rank=rank,
        seed=seed
    )

    loader = DataLoader(
        dataset=dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader



class CNN3D_Dataset(Dataset):
    def __init__(
        self,
        data_path,
        filenames,
        labels_dict,
        split_files_with_boxes,
        augment = True,
    ):
        self.data_path = data_path
        self.filenames = filenames
        self.labels_dict = labels_dict
        self.split_files_with_boxes = split_files_with_boxes
        self.augment = augment

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]

        box_size = self.get_box_size(idx)
        X = get_input_matrix(join(self.data_path,"numpy_3D_point_lists", name + ".npz"), box_size, augment=self.augment)
        X = torch.from_numpy(X.astype(np.float32))
        y = self.labels_dict[name] if self.labels_dict is not None else None
        y = torch.tensor(y) if y is not None else None
        return X, y, name

    def get_box_size(self, idx):
        box_size_str = self.split_files_with_boxes[self.filenames[idx]]
        box_size_list = box_size_str.strip('[]').split()
        try:
            return [int(x) for x in box_size_list]
        except ValueError:
            raise ValueError(f"Invalid numerical values in box size: {box_size_str}")


def get_input_matrix(dict_filename, box_size, augment = True):
    
    arr = np.load(dict_filename)["point_list"]

    indices = arr[:, :4].astype(int)
    v = arr[:, 4]
    X = np.zeros((box_size[0], box_size[1], box_size[2], 5), dtype=np.float32)
    X[indices[:, 0], indices[:, 1], indices[:, 2], indices[:, 3]] = v

    if augment:
        ran = np.random.randint(4)
        ran_degree = np.random.randint(360)

        if ran == 0:
            X = rotate_volume(X, angle_deg = ran_degree, plane = "yz")
        elif ran == 1:
            X = rotate_volume(X, angle_deg = ran_degree, plane = "xz")
        elif ran == 2:
            X = rotate_volume(X, angle_deg = ran_degree, plane = "xy")

    X = X.transpose(3, 0, 1, 2)
    return X


class BoxSizeBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, num_replicas=1, rank=0, seed=42):
        """
        Initializes the BoxSizeBatchSampler.

        Args:
            dataset (Dataset): The dataset to sample from.
            batch_size (int): Batch size for each box size.
            shuffle (bool): Whether to shuffle the data.
            num_replicas (int): Number of processes participating in distributed training.
            rank (int): Rank of the current process within num_replicas.
            seed (int): Random seed for shuffling to ensure reproducibility across replicas.
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.box_size_to_indices = defaultdict(list)
        self.rng = random.Random(self.seed)  # Local RNG for deterministic shuffling

        self._group_indices_by_box_size()
        self._create_batches()
        self._create_steps()
        self._assign_batches_to_replica()

    def _group_indices_by_box_size(self):
        """
        Groups dataset indices by their corresponding box sizes.
        """
        for idx in range(len(self.dataset)):
            size_str = str(self.dataset.get_box_size(idx)).replace(",", "")
            self.box_size_to_indices[size_str].append(idx)

    def _create_batches(self):
        """
        Creates batches for each box size based on the batch size dictionary.
        Ensures minimum batch size of 2 to avoid BatchNorm issues during training.
        """
        self.batches_per_box = {}
        for size_str, indices in self.box_size_to_indices.items():
            if self.shuffle:
                self.rng.shuffle(indices)
            batch_size = max(2, self.batch_size)  # Ensure minimum batch size of 2

            # If we have fewer samples than minimum batch size, duplicate the last sample
            if len(indices) == 1:
                indices = indices + indices  # Duplicate the single sample

            # Create batches for this box size
            size_batches = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]
            
            # Handle last batch if it's smaller than minimum size
            if len(size_batches) > 0 and len(size_batches[-1]) == 1:
                # Duplicate the single sample in the last batch (keeps hard max batch_size)
                size_batches[-1].extend(size_batches[-1])

            if self.shuffle:
                self.rng.shuffle(size_batches)  # Shuffle batches within the box size

            self.batches_per_box[size_str] = size_batches

    def _create_steps(self):
        """
        Creates training steps where each step contains `num_replicas` batches of the same box size.
        """
        self.steps = []
        box_sizes = list(self.batches_per_box.keys())

        if self.shuffle:
            self.rng.shuffle(box_sizes)  # Shuffle the order of box sizes

        # Create a list of iterators for each box size
        box_iterators = {size: iter(batches) for size, batches in self.batches_per_box.items()}
        remaining_batches = {size: len(batches) for size, batches in self.batches_per_box.items()}
        
        while box_iterators:
            # Select the next box size to create a step
            # If shuffle is enabled, randomly select a box size; otherwise, iterate in order
            if self.shuffle:
                available_sizes = list(box_iterators.keys())
                size_weights = [remaining_batches[size] for size in available_sizes]
                # Normalize weights to probabilities
                size_probs = [weight / sum(size_weights) for weight in size_weights]
                selected_size = self.rng.choices(available_sizes, weights=size_probs, k=1)[0]
            else:
                selected_size = next(iter(box_iterators))

            step_batches = []
            iterator = box_iterators[selected_size]
            try:
                for _ in range(self.num_replicas):
                    batch = next(iterator)
                    step_batches.append(batch)
            except StopIteration:
                # If not enough batches to form a complete step, decide whether to drop or handle
                # Here, we choose to drop incomplete steps
                step_batches = None

            if step_batches and len(step_batches) == self.num_replicas:
                self.steps.append((selected_size, step_batches))
            else:
                # Remove the exhausted box size
                del box_iterators[selected_size]


    def _assign_batches_to_replica(self):
        """
        Assigns batches to the current replica based on its rank.
        """
        self.batches = []
        for size, step_batches in self.steps:
            batch = step_batches[self.rank]
            self.batches.append(batch)

    def __iter__(self):
        """
        Yields batches assigned to the current replica.
        """
        for batch in self.batches:
            yield batch

    def __len__(self):
        """
        Returns the number of batches assigned to the current replica.
        """
        return len(self.batches)



def get_full_bounding_boxes(combined_bounding_boxes, input_data):
        full_combined_bounding_boxes = {}
        for key in input_data:
            full_combined_bounding_boxes[key] = combined_bounding_boxes[key + ".npz"]
        return full_combined_bounding_boxes


def get_labels_dict(train_df, val_df, bounding_boxes):
    labels_dict = {}
    train_names = []
    val_names = []
    boxes_keys = list(bounding_boxes.keys())
    for _, row in train_df.iterrows():
        PID = row['Protein ID'] 
        if PID + ".npz" in boxes_keys:
            labels_dict[PID] = row['label']
            train_names.append(PID)
    if val_df is not None:
        for _, row in val_df.iterrows():
            PID = row['Protein ID'] 
            if PID + ".npz" in boxes_keys:
                labels_dict[PID] = row['label']
                val_names.append(PID)
    return labels_dict, train_names, val_names
