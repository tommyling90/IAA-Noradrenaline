import argparse
import csv
import time
from pathlib import Path
import numpy as np
from .data_loader import list_all_paths, load_session, minimum_neurons
from .preprocessing import average_lever, sample_neurons, temporal_features
from .evaluation import evaluate_model
from .models import ridge, svr, random_forest, mlp

SEED = 42
FRACTION = 0.8
TIRAGE = 20

# Ajouter un nouveau modèle ici : nom -> fonction build() qui renvoie (estimateur, grille)
MODELS = {"ridge": ridge.build, "svr": svr.build, "rf": random_forest.build,
          "mlp": mlp.build}

def run(args):
    root = Path(__file__).resolve().parents[2]
    all_paths = list_all_paths(root / "data" / "preprocessed" / "objectif1")
    # n_min est toujours calculé sur TOUTES les sessions, même si on n'en évalue qu'une partie
    n_min = minimum_neurons(all_paths)
    n_sample = int(np.floor(FRACTION * n_min))
    paths = all_paths[:args.max_sessions] if args.max_sessions else all_paths
    print(f"{len(paths)}/{len(all_paths)} sessions; min neurons={n_min}; sample per tirage={n_sample}")
    results = []

    # PAR SESSION
    for path in paths:
        fluo, lever_raw = load_session(path)
        y_all = average_lever(lever_raw)

        # PAR TIRAGE
        # tirages first_tirage..tirages (indexés sur 1) ; mêmes graines quel que soit le point de départ
        for tirage in range(args.first_tirage - 1, args.tirages):
            rng = np.random.default_rng(SEED + tirage)
            sampled, _ = sample_neurons(fluo, n_sample, rng)
            X, y, centers = temporal_features(sampled, y_all)

            # PAR MODÈLE
            for model_name in args.models:
                estimator, grid = MODELS[model_name]()
                t0 = time.perf_counter()
                result = evaluate_model(X, y, centers, estimator, grid, normalisation=args.normalisation)
                row = {"session": path.stem, "tirage": tirage + 1, # (tirage indexé sur 1)
                       "model": model_name, "n_neurons": n_sample,
                       "n_valid_frames": len(y), "r2": result["r2"],
                       "correlation": result["correlation"],
                       "best_params_per_test_block": repr(result["best_params_per_test_block"])}
                row["seconds"] = round(time.perf_counter() - t0, 1)
                print(row["session"], row["tirage"], model_name, "R2", round(row["r2"], 4),
                      f"({row['seconds']} s)")
                results.append(row)

    # Par défaut : un seul fichier scores.csv (comportement d'origine).
    # --split-by-model : un fichier par modèle (scores_<modèle>.csv), pour ne pas écraser les scores des autres modèles
    out_dir = root / "results" / "objectif1"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = ({m: [r for r in results if r["model"] == m] for m in args.models} if args.split_by_model
              else {None: results})
    for model_name, rows in groups.items():
        name = f"scores_{model_name}" if model_name else "scores"
        output = out_dir / f"{name}{args.suffix}.csv"
        with output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved:", output)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=["ridge", "svr"])
    p.add_argument("--normalisation", choices=["standard", "none"], default="standard")
    # Pour les tests rapides (ex. mesurer le temps de calcul) : --max-sessions 1 --tirages 2
    p.add_argument("--tirages", type=int, default=TIRAGE)
    p.add_argument("--max-sessions", type=int, default=None)
    # Ex. --first-tirage 6 : calcule les tirages 6 à 20 (les tirages 1-5 viennent de rf_analysis)
    p.add_argument("--first-tirage", type=int, default=1)
    p.add_argument("--suffix", default="", help="ajouté au nom du fichier (ex. _test)")
    p.add_argument("--split-by-model", action="store_true", help="un fichier scores_<modèle>.csv par modèle")
    run(p.parse_args())