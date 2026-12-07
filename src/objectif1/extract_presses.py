"""Instants des appuis sur le levier, pour les métriques « autour des appuis » de la proposition.

Le notebook d'extraction ne garde que fluo et lever_2p. Les appuis sont dans trial_matrix (fichier brut
D<jour>_2PHData.npy), colonnes idx_press_0..4 : indice de l'image (une par plan d'imagerie). On prend la médiane
des 5 plans. Sortie : results/objectif1/presses.csv (session, trialID, name, idx_press), petit fichier suivi par git,
pour que le calcul sur une autre machine n'ait pas besoin des données brutes.

Usage : python -m src.objectif1.extract_presses
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import SESSIONS_CONFIG

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "results" / "objectif1" / "presses.csv"


def main():
    rows = []
    for group, mouse, spot, days in SESSIONS_CONFIG:
        for day in days:
            name = f"{group.replace(' ', '_')}_{mouse}_{spot.replace(' ', '_')}_D{day}"   # comme le notebook
            path = RAW_DIR / group / mouse / spot / f"D{day}_2PHData.npy"
            tm = np.load(path, allow_pickle=True).item()["trial_matrix"]
            cols = [c for c in tm.columns if c.startswith("idx_press_")]
            idx = tm[cols].astype(float).median(axis=1)
            ok = idx.notna()
            rows.append(pd.DataFrame({"session": name, "trialID": tm.loc[ok, "trialID"].astype(int),
                                      "name": tm.loc[ok, "name"], "idx_press": idx[ok].round().astype(int)}))
            print(f"{name}: {int(ok.sum())} appuis sur {len(tm)} essais")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT, index=False)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
