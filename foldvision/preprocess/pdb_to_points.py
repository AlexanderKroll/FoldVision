import pandas as pd
import numpy as np
from collections import defaultdict
import numba as nb
from numba.typed import Dict
from os.path import join
from tqdm import tqdm
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PreprocessConfig:
    resolution: float = 1.0
    sigma_sqd: float = 1.0
    max_input_size: int = 160
    dic: dict = None
    bounding_boxes: list = None


# Keep your original defaults exactly
DEFAULT_DIC = {"C": 0, "N": 1, "S": 2, "O": 3, "P": 4}
DEFAULT_BOUNDING_BOXES = [
    np.array([64, 64, 64]),
    np.array([96, 96, 96]),
    np.array([128, 128, 128]),
    np.array([160, 160, 160]),
]

# Backwards-compatible globals (same as before)
resolution = 1
sigma_sqd = 1
dic = DEFAULT_DIC
bounding_boxes = DEFAULT_BOUNDING_BOXES


def preprocess_Structures(save_dir, PDB_dir, continue_run=False, cfg: PreprocessConfig = None):
    # Minimal change: allow passing config, but keep old behavior as default
    if cfg is None:
        cfg = PreprocessConfig(
            resolution=resolution,
            sigma_sqd=sigma_sqd,
            max_input_size=160,
            dic=dic,
            bounding_boxes=bounding_boxes,
        )
    if cfg.dic is None:
        cfg = PreprocessConfig(
            resolution=cfg.resolution,
            sigma_sqd=cfg.sigma_sqd,
            max_input_size=cfg.max_input_size,
            dic=dic,
            bounding_boxes=cfg.bounding_boxes,
        )
    if cfg.bounding_boxes is None:
        cfg = PreprocessConfig(
            resolution=cfg.resolution,
            sigma_sqd=cfg.sigma_sqd,
            max_input_size=cfg.max_input_size,
            dic=cfg.dic,
            bounding_boxes=bounding_boxes,
        )

    os.makedirs(join(save_dir, "numpy_3D_point_lists"), exist_ok=True)

    PDBs = list(os.listdir(PDB_dir))
    PDBs.sort()
    PDBs = [f.replace(".pdb", "") for f in PDBs]
    if continue_run:
        n_PDBs = len(PDBs)
        out_dir = join(save_dir, "numpy_3D_point_lists")
        boxes_path = join(save_dir, "bounding_boxes.npy")
        boxes_dict = np.load(boxes_path, allow_pickle=True).item() if os.path.exists(boxes_path) else {}

        # (A) repair missing box entries for existing files
        for pid in PDBs:
            name = pid + ".npz"
            npz_path = join(out_dir, name)
            if os.path.exists(npz_path) and name not in boxes_dict:
                arr = np.load(npz_path)["point_list"]
                indices = arr[:, :3].astype(int)
                r = [np.max(indices[:, 0]), np.max(indices[:, 1]), np.max(indices[:, 2])]
                for box in cfg.bounding_boxes:
                    if r[0] < box[0] and r[1] < box[1] and r[2] < box[2]:
                        boxes_dict[name] = str(box)
                        break

        # Save repaired boxes once
        np.save(boxes_path, boxes_dict)

        # (B) now process only truly missing .npz files
        PDBs = [pid for pid in PDBs if not os.path.exists(join(out_dir, pid + ".npz"))]

        if len(PDBs) == 0:
            print("All PDBs already processed")
            return
        elif len(PDBs) < n_PDBs:
            print(f"Continuing to process {len(PDBs)} PDBs, {n_PDBs - len(PDBs)} already processed.")
    else:
        boxes_dict = {}

    processed_count = 0
    for k, ID in tqdm(enumerate(PDBs), total=len(PDBs), desc="Preprocessing PDBs"):
        processed_count = k + 1
        name = ID + ".npz"
        try:
            point_dict = pdb_to_point_dict(
                filename=join(PDB_dir, ID + ".pdb"),
                max_input_size=cfg.max_input_size,
                resolution=cfg.resolution,
                sigma_sqd=cfg.sigma_sqd,
                dic=cfg.dic,
            )
            point_list = point_dict_to_npy(point_dict)
            point_list[:, 4] = np.round(point_list[:, 4], 4)
            #np.save(join(save_dir, "numpy_3D_point_lists", name), point_list)
            
            np.savez_compressed(join(save_dir, "numpy_3D_point_lists", name), point_list=point_list)

            indices = point_list[:, :3].astype(int)
            r = [np.max(indices[:, 0]), np.max(indices[:, 1]), np.max(indices[:, 2])]
            for box in cfg.bounding_boxes:
                if r[0] < box[0] and r[1] < box[1] and r[2] < box[2]:
                    boxes_dict[name] = str(box)
                    if (k + 1) % 25 == 0:
                        np.save(join(save_dir, "bounding_boxes.npy"), boxes_dict)
                    break
        except Exception as e:
            print(f"Error with {ID}: {e}")

    print(f"Processed {processed_count} PDBs")
    np.save(join(save_dir, "bounding_boxes.npy"), boxes_dict)


def shift_axes(PDB_DataFrame, resolution=1):
    'Help function to shift x-, y- and z-axis such that minimum of all three axis is 0 and round values to next whole number'

    x_values = np.array(PDB_DataFrame["x"]) / resolution
    y_values = np.array(PDB_DataFrame["y"]) / resolution
    z_values = np.array(PDB_DataFrame["z"]) / resolution

    # Calculate minimum
    x_min, y_min, z_min = np.min(x_values), np.min(y_values), np.min(z_values)
    x_max, y_max, z_max = np.max(x_values), np.max(y_values), np.max(z_values)
    x_range, y_range, z_range = x_max - x_min, y_max - y_min, z_max - z_min

    # make x axis the longest axis
    if x_range >= y_range and x_range >= z_range:
        pass
    elif y_range >= x_range and y_range >= z_range:
        x_values, y_values = y_values, x_values
        x_min, y_min = y_min, x_min
        x_range, y_range = y_range, x_range
    else:
        x_values, z_values = z_values, x_values
        x_min, z_min = z_min, x_min
        x_range, z_range = z_range, x_range

    # make sure y axis is the second longest axis
    if y_range < z_range:
        y_values, z_values = z_values, y_values
        y_min, z_min = z_min, y_min
        y_range, z_range = z_range, y_range

    x_values = x_values - x_min + 3
    y_values = y_values - y_min + 3
    z_values = z_values - z_min + 3

    PDB_DataFrame["x"] = x_values
    PDB_DataFrame["y"] = y_values
    PDB_DataFrame["z"] = z_values
    return PDB_DataFrame


def correct_errors(ls):
    'Helper function to correct errors in PDB file'
    if len(ls[2]) > 4:  # residue name is not separated from atom name
        new_ls = ls[0:2]
        new_ls.append(ls[2][0:3])
        new_ls.append(ls[2][3:])
        for k in range(3, len(ls)):
            new_ls.append(ls[k])
        ls = new_ls

    if len(ls[4]) > 1:
        new_ls = ls[0:4]
        new_ls.append(ls[4][0])
        new_ls.append(ls[4][1:])
        for k in range(5, len(ls)):
            new_ls.append(ls[k])
        ls = new_ls

    if len(ls[6]) > 8:  # x and y value are connected
        new_ls = ls[0:6]
        pos = ls[6].find(".")
        new_ls.append(ls[6][:(pos+4)])
        new_ls.append(ls[6][(pos+4):])
        for k in range(7, len(ls)):
            new_ls.append(ls[k])
        ls = new_ls

    if len(ls[7]) > 8:  # z and y value are connected
        new_ls = ls[0:7]
        pos = ls[7].find(".")
        new_ls.append(ls[7][:(pos+4)])
        new_ls.append(ls[7][(pos+4):])
        for k in range(8, len(ls)):
            new_ls.append(ls[k])
        ls = new_ls

    if len(ls[9]) > 4:  # occupancy is connected with temperature factor
        new_ls = ls[0:9]
        new_ls.append(ls[9][0:4])
        new_ls.append(ls[9][4:])
        new_ls.append(ls[10])
        ls = new_ls

    if len(ls) != 12:
        print("list still has not length 12")
    return ls


def point_dict_to_npy(point_dict):
    keys = np.array(list(point_dict.keys()), dtype=np.float64)
    values = np.round(np.fromiter(point_dict.values(), dtype=np.float64), 5)
    return np.column_stack((keys, values))


def pdb_to_point_dict(filename, max_input_size=160, resolution=1, sigma_sqd=1, dic=None):
    if dic is None:
        dic = DEFAULT_DIC

    ATOMS = []
    for line in open(filename):
        ls = line.split()
        if not ls:
            continue
        if ls[0] == 'ATOM':
            if len(ls) != 12:
                ls = correct_errors(ls)
            ATOMS.append(ls)

    pdb = pd.DataFrame(ATOMS, columns=["record type", "atom ID", "atom name", "residue name", "chain ID", "residue ID",
                                       "x", "y", "z", "occupancy", "temperature factor", "atom"])

    pdb["x"] = pd.to_numeric(pdb["x"])
    pdb["y"] = pd.to_numeric(pdb["y"])
    pdb["z"] = pd.to_numeric(pdb["z"])
    # shift axis and round values:
    pdb = shift_axes(PDB_DataFrame=pdb, resolution=resolution)
    # create numpy array:
    x_values = np.array(pdb["x"])
    y_values = np.array(pdb["y"])
    z_values = np.array(pdb["z"])
    atom_types = list(pdb["atom"])

    protein_size = np.max([np.max(x_values), np.max(y_values), np.max(z_values)])
    if protein_size > max_input_size - 3:
        # remove all atoms that are outside of the input size
        pdb = pdb[(pdb["x"] < max_input_size - 3) & (pdb["y"] < max_input_size - 3) & (pdb["z"] < max_input_size - 3)]
        x_values = np.array(pdb["x"])
        y_values = np.array(pdb["y"])
        z_values = np.array(pdb["z"])
        atom_types = list(pdb["atom"])

    get_key = dic.get
    atom_keys = np.fromiter((get_key(a, -1) for a in atom_types), dtype=np.int64, count=len(atom_types))
    valid = atom_keys != -1
    if not np.any(valid):
        return defaultdict(float)

    x_values = x_values[valid].astype(np.float64, copy=False)
    y_values = y_values[valid].astype(np.float64, copy=False)
    z_values = z_values[valid].astype(np.float64, copy=False)
    atom_keys = atom_keys[valid]

    point_dict = compute_point_dict(x_values, y_values, z_values, atom_keys, int(max_input_size), float(sigma_sqd))
    return point_dict


@nb.njit
def compute_point_dict(x_values, y_values, z_values, atom_keys, max_input_size, sigma_sqd=1):
    point_dict = Dict()
    point_dict[(0, 0, 0, 0)] = 0.0

    for i in range(len(x_values)):
        x = x_values[i]
        y = y_values[i]
        z = z_values[i]
        akey = atom_keys[i]

        c1_min = nb.int64(max(0, nb.int64(x - 2)))
        c1_max = nb.int64(min(max_input_size, nb.int64(x + 3)))
        c2_min = nb.int64(max(0, nb.int64(y - 2)))
        c2_max = nb.int64(min(max_input_size, nb.int64(y + 3)))
        c3_min = nb.int64(max(0, nb.int64(z - 2)))
        c3_max = nb.int64(min(max_input_size, nb.int64(z + 3)))

        if c1_min >= c1_max or c2_min >= c2_max or c3_min >= c3_max:
            continue

        for c1 in range(c1_min, c1_max):
            c1_offset = c1 + 0.5
            for c2 in range(c2_min, c2_max):
                c2_offset = c2 + 0.5
                for c3 in range(c3_min, c3_max):
                    c3_offset = c3 + 0.5

                    dx = c1_offset - x
                    dy = c2_offset - y
                    dz = c3_offset - z
                    dst = np.sqrt(dx*dx + dy*dy + dz*dz)

                    value = np.exp(-dst / sigma_sqd)

                    key = (c1, c2, c3, akey)
                    if key in point_dict:
                        point_dict[key] += value
                    else:
                        point_dict[key] = value

    if (0, 0, 0, 0) in point_dict and point_dict[(0, 0, 0, 0)] == 0.0:
        del point_dict[(0, 0, 0, 0)]
    return point_dict


if __name__ == "__main__":
    # Minimal runnable example (edit paths)
    # preprocess_Structures(save_dir="OUT_DIR", PDB_dir="PDB_DIR", continue_run=False)
    pass
