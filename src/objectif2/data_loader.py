"""
Objectif 2 — data_loader.py
Charge les sessions brutes et extrait les essais (hit/miss) depuis trial_matrix.
"""
from pathlib import Path
import numpy as np

SESSIONS_CONFIG = [
    # Ctrl (4 souris : 1384, 1387, 1439, 1446)
    ("ctrl",  "1384", "Spot 1", [1, 13]),
    ("ctrl",  "1384", "Spot 2", [2, 14]),
    ("ctrl",  "1387", "Spot 1", [1, 13]),
    ("ctrl",  "1387", "Spot 2", [2, 14]),
    ("ctrl",  "1439", "Spot 1", [1, 13]),
    ("ctrl",  "1439", "Spot 2", [2, 14]),
    ("ctrl",  "1446", "Spot 1", [1, 13]),
    ("ctrl",  "1446", "Spot 2", [2, 14]),
    # KO (4 souris)
    ("1a ko", "1382", "Spot 1", [1, 13]),
    ("1a ko", "1382", "Spot 2", [2, 14]),
    ("1a ko", "1386", "Spot 1", [1, 13]),
    ("1a ko", "1386", "Spot 2", [2, 14]),
    ("1a ko", "1385", "Spot 1", [1, 13]),
    ("1a ko", "1385", "Spot 2", [2, 14]),
    ("1a ko", "1447", "Spot 1", [1, 13]),
    ("1a ko", "1447", "Spot 2", [4, 14]),   # début = J4 (pas de J2 pour ce champ)
]

BUFFER_FRAMES = 500


def load_session(raw_dir, group, mouse, spot, day):
    spot_dir = Path(raw_dir) / group / mouse / spot
    path_2ph = spot_dir / f"D{day}_2PHData.npy"
    if not path_2ph.exists():
        raise FileNotFoundError(f"Fichier manquant : {path_2ph}")
    data = np.load(path_2ph, allow_pickle=True).item()
    fluo         = np.asarray(data["fluo"],         dtype=float)[:, :-BUFFER_FRAMES]
    t_fluo_plane = np.asarray(data["t_fluo_plane"], dtype=float)[:, :-BUFFER_FRAMES]
    trial_matrix = data["trial_matrix"].copy()
    return {
        "group": group, "mouse": mouse, "spot": spot, "day": day,
        "fluo": fluo, "t_fluo_plane": t_fluo_plane, "trial_matrix": trial_matrix,
    }


def extract_trials(session, pre_frames=5, post_frames=10):
    fluo     = session["fluo"]
    tm       = session["trial_matrix"]
    n_frames = fluo.shape[1]
    valid    = tm[tm["name"].isin(["hit", "miss"])].copy()
    X, y, trial_ids = [], [], []
    for _, row in valid.iterrows():
        idx   = int(row["idx_tone_0"])
        start = idx - pre_frames
        end   = idx + post_frames
        if start < 0 or end > n_frames:
            continue
        X.append(fluo[:, start:end])
        y.append(1 if row["name"] == "hit" else 0)
        trial_ids.append(int(row["trialID"]))
    if len(X) == 0:
        raise ValueError(f"Aucun essai valide pour {session['group']}/{session['mouse']}/{session['spot']}/D{session['day']}")
    return np.array(X), np.array(y), np.array(trial_ids)


def load_all_sessions(raw_dir, config=None):
    if config is None:
        config = SESSIONS_CONFIG
    sessions = []
    for group, mouse, spot, days in config:
        for day in days:
            try:
                s = load_session(raw_dir, group, mouse, spot, day)
                sessions.append(s)
                counts = s["trial_matrix"]["name"].value_counts().to_dict()
                print(f"✓ {group}/{mouse}/{spot}/D{day} — {s['fluo'].shape[0]} neurones, {counts}")
            except FileNotFoundError as e:
                print(f"✗ {e}")
    return sessions


def minimum_neurons(sessions):
    return min(s["fluo"].shape[0] for s in sessions)

def session_pairs(sessions):
    """Paires (indice début, indice fin) d'un même champ : J1↔J13, J2↔J14 ou J4↔J14 (1447 Spot 2).
    Un champ sans début ou sans fin est ignoré."""
    early, late = {}, {}
    for i, s in enumerate(sessions):
        key = (s["group"], s["mouse"], s["spot"])
        if s["day"] in (1, 2, 4):
            early[key] = i
        elif s["day"] in (13, 14):
            late[key] = i
    return [(early[k], late[k]) for k in early if k in late]
