"""Load extracted data from .npz file and find minimum number of neurons from all relevant Obj1 data"""
from pathlib import Path
import numpy as np

# Sessions cibles : (groupe, souris, spot, [jours])
SESSIONS_CONFIG = [
    ("ctrl",  "1384", "Spot 1", [1, 13]),
    ("ctrl",  "1384", "Spot 2", [2, 14]),
    ("ctrl",  "1387", "Spot 1", [1, 13]),
    ("ctrl",  "1387", "Spot 2", [2, 14]),
    ("ctrl",  "1439", "Spot 1", [1, 13]),
    ("ctrl",  "1439", "Spot 2", [2, 14]),
    ("ctrl",  "1446", "Spot 1", [1, 13]),
    ("ctrl",  "1446", "Spot 2", [2, 14]),
    ("1a ko", "1382", "Spot 1", [1, 13]),
    ("1a ko", "1382", "Spot 2", [2, 14]),
    ("1a ko", "1386", "Spot 1", [1, 13]),
    ("1a ko", "1386", "Spot 2", [2, 14]),
    ("1a ko", "1385", "Spot 1", [1, 13]),
    ("1a ko", "1385", "Spot 2", [2, 14]),
    ("1a ko", "1447", "Spot 1", [1, 13]),
    ("1a ko", "1447", "Spot 2", [4, 14]),
]

def list_all_paths(processed_dir):
    processed_dir = Path(processed_dir)
    paths = []

    for group, mouse, spot, days in SESSIONS_CONFIG:
        for day in days:
            filename = f"{group.replace(' ', '_')}_{mouse}_{spot.replace(' ', '_')}_D{day}.npz"
            path = processed_dir / filename

            if not path.exists():
                raise FileNotFoundError(f"Missing session: {path}")

            paths.append(path)

    return paths

def load_session(path):
    with np.load(path, allow_pickle=False) as obj:
        fluo = obj["fluo"].copy()
        lever_2p = obj["lever_2p"].copy()
    if fluo.ndim != 2 or lever_2p.ndim != 2:
        raise ValueError(f"Expected (neurons, frames) and (positions, frames): {path}")
    if fluo.shape[1] != lever_2p.shape[1]:
        raise ValueError(f"Time mismatch: {path}: {fluo.shape}, {lever_2p.shape}")
    return fluo, lever_2p

def minimum_neurons(paths):
    if not paths:
        raise ValueError("No extracted sessions found; run extraction notebook first")
    return min(load_session(p)[0].shape[0] for p in paths)