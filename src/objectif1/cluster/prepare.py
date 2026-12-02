"""Étape 0 (une seule fois, quand TOUTES les sessions sont extraites) : figer la configuration commune.

Calcule le nombre minimum de neurones sur toutes les sessions et le nombre de neurones par tirage (80 %),
puis les écrit dans results/objectif1/cluster_config.json avec la liste ordonnée des sessions.
Toutes les tâches lisent ce fichier : elles utilisent donc exactement le même n_sample, même si elles sont
lancées à des moments différents. Le numéro de session d'une tâche SLURM (0, 1, 2, ...) suit cet ordre.

Usage : python -m src.objectif1.cluster.prepare [--force]
"""
import argparse
import json
from datetime import datetime

import numpy as np

from ..data_loader import list_all_paths, load_session
from ..run_experiments import SEED, FRACTION, TIRAGE
from .common import CONFIG_PATH, DATA_DIR, parse_session


def main(args):
    paths = list_all_paths(DATA_DIR)
    if not paths:
        raise SystemExit(f"Aucune session .npz dans {DATA_DIR}")
    n_neurons = {p.stem: int(load_session(p)[0].shape[0]) for p in paths}
    n_min = min(n_neurons.values())
    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "fraction": FRACTION, "n_tirages": TIRAGE,
        "n_min": n_min, "n_sample": int(np.floor(FRACTION * n_min)),
        "sessions": [p.stem for p in paths],
        "n_neurons_per_session": n_neurons,
    }
    if CONFIG_PATH.exists() and not args.force:
        old = json.loads(CONFIG_PATH.read_text())
        if old["sessions"] != config["sessions"] or old["n_sample"] != config["n_sample"]:
            raise SystemExit("La config existante ne correspond plus aux données (sessions ou n_sample différents).\n"
                             "Les résultats déjà calculés ne seraient plus comparables. Relancer avec --force\n"
                             "ET supprimer results/objectif1/raw/ pour tout recalculer.")
        print("Config déjà à jour.")
        return
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2))

    print(f"{len(paths)} sessions; n_min={n_min}; n_sample={config['n_sample']}")
    for i, s in enumerate(config["sessions"]):
        info = parse_session(s)
        warn = "" if info["group"] else "   (groupe ctrl/ko absent du nom)"
        print(f"  [{i:2d}] {s}  ({n_neurons[s]} neurones){warn}")
    print("Saved:", CONFIG_PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="écraser une config qui ne correspond plus aux données")
    main(p.parse_args())
