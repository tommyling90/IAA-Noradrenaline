"""Analyses propres à la forêt aléatoire (Objectif 1, partie 2) :
  1) importance par permutation de chaque neurone (permutation groupée de ses 7 colonnes t-3..t+3)
  2) R² en fonction du nombre k de neurones les plus importants -> k nécessaire pour 90 % du R² (tous neurones)
  3) stabilité du classement : les mêmes neurones sont-ils importants d'un tirage à l'autre ?

Pour éviter toute fuite, le classement des neurones utilisé dans un pli externe ne voit JAMAIS le bloc test :
dans chaque pli externe,
  - fit_best (CV interne par blocs) choisit les hyperparamètres, exactement comme evaluate_model ;
  - l'importance est calculée sur les blocs de validation INTERNES (modèle entraîné sur les blocs internes restants) ;
  - les forêts top-k sont réentraînées sur tout l'entraînement externe et prédisent le bloc test externe.
Les prédictions hors-pli sont regroupées sur toute la session avant de calculer le R², comme dans evaluate_model.

Mêmes graines que run_experiments.py : le tirage i contient les mêmes neurones et donne le même score.
Le script écrit donc aussi scores_rf_analysis.csv (même format que scores_rf.csv) : inutile de relancer
run_experiments pour ces tirages, il suffit de compléter avec
    python -m src.objectif1.run_experiments --models rf --first-tirage <tirages+1>

Usage :
    python -m src.objectif1.rf_analysis --max-sessions 1 --tirages 1 --suffix _test   # test rapide
    python -m src.objectif1.rf_analysis --tirages 5                                    # analyse
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score

from .data_loader import list_all_paths, load_session, minimum_neurons
from .preprocessing import average_lever, sample_neurons, temporal_features
from .evaluation import blocked_splits, fit_best
from .importance import neuron_columns, grouped_permutation_importance, k_for_fraction
from .models import random_forest
from .run_experiments import SEED, FRACTION

RADIUS = 3
OUTER, INNER = 5, 3
TOP = 10  # pour le résumé de stabilité : « dans le top 10 »


def analyse_tirage(X, y, centers, n_neurons, ks, normalisation, n_repeats, rng):
    n_offsets = X.shape[1] // n_neurons
    estimator, grid = random_forest.build()
    pred_all = np.full(len(y), np.nan)
    pred_k = {k: np.full(len(y), np.nan) for k in ks}
    importances, fold_sizes, best_params = [], [], []

    for train, test in blocked_splits(centers, OUTER, RADIUS):
        inner = list(blocked_splits(centers[train], INNER, RADIUS))
        Xtr, ytr = X[train], y[train]
        best, params = fit_best(Xtr, ytr, inner, estimator, grid, normalisation)  # n_jobs=-1 déjà mis
        pred_all[test] = best.predict(X[test])
        best_params.append(params)

        # Importance sur les blocs de validation internes (le bloc test externe n'est pas utilisé)
        imp = np.zeros(n_neurons)
        for itr, ival in inner:
            m = clone(best).fit(Xtr[itr], ytr[itr])
            imp += grouped_permutation_importance(m, Xtr[ival], ytr[ival], n_neurons, n_repeats, rng)
        imp /= len(inner)
        importances.append(imp)
        fold_sizes.append(len(test))

        # Courbe top-k : réentraîner sur l'entraînement externe avec les k meilleurs neurones
        # (hyperparamètres choisis avec tous les neurones)
        ranking = np.argsort(-imp)
        for k in ks:
            cols = neuron_columns(ranking[:k], n_neurons, n_offsets)
            m = clone(best).fit(Xtr[:, cols], ytr)
            pred_k[k][test] = m.predict(X[test][:, cols])

    corr = float(np.corrcoef(y, pred_all)[0, 1]) if np.std(pred_all) > 0 else float("nan")
    return {"r2_all": float(r2_score(y, pred_all)), "correlation": corr,
            "r2_k": [float(r2_score(y, pred_k[k])) for k in ks],
            "importance": np.average(importances, axis=0, weights=fold_sizes),
            "best_params": best_params, "predictions": pred_all}


def stability_summary(imp_rows, top=TOP):
    """Par session et par neurone : combien de fois tiré, importance/rang moyens, combien de fois dans le top."""
    df = pd.DataFrame(imp_rows)
    df["in_top"] = df["rank"] <= top
    summary = (df.groupby(["session", "neuron"])
                 .agg(n_tirages=("tirage", "size"),
                      mean_importance=("importance", "mean"),
                      mean_rank=("rank", "mean"),
                      n_in_top=("in_top", "sum"))
                 .reset_index())
    summary[f"frac_in_top{top}"] = summary["n_in_top"] / summary["n_tirages"]
    return summary.sort_values(["session", "mean_importance"], ascending=[True, False])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", path)


def run(args):
    root = Path(__file__).resolve().parents[2]
    all_paths = list_all_paths(root / "data" / "preprocessed" / "objectif1")
    n_min = minimum_neurons(all_paths)
    n_sample = int(np.floor(FRACTION * n_min))
    paths = all_paths[:args.max_sessions] if args.max_sessions else all_paths
    ks = sorted({k for k in args.ks if k < n_sample})
    print(f"{len(paths)}/{len(all_paths)} sessions; neurons per tirage={n_sample}; k={ks}")

    imp_rows, curve_rows, k90_rows, score_rows = [], [], [], []
    for path in paths:
        fluo, lever_raw = load_session(path)
        y_all = average_lever(lever_raw)
        for tirage in range(args.tirages):
            t0 = time.perf_counter()
            rng = np.random.default_rng(SEED + tirage)   # même tirage de neurones que run_experiments
            sampled, idx = sample_neurons(fluo, n_sample, rng)
            X, y, centers = temporal_features(sampled, y_all, RADIUS)
            res = analyse_tirage(X, y, centers, n_sample, ks, args.normalisation, args.n_repeats,
                                 rng=np.random.default_rng(SEED + 1000 + tirage))
            r2_all, importance = res["r2_all"], res["importance"]
            all_ks, all_r2 = ks + [n_sample], res["r2_k"] + [r2_all]
            k90 = k_for_fraction(all_ks, all_r2, r2_all, 0.9)
            seconds = round(time.perf_counter() - t0, 1)

            ranks = np.empty(n_sample, dtype=int)
            ranks[np.argsort(-importance)] = np.arange(1, n_sample + 1)
            for j in range(n_sample):
                imp_rows.append({"session": path.stem, "tirage": tirage + 1, "neuron": int(idx[j]),
                                 "importance": float(importance[j]), "rank": int(ranks[j])})
            for k, r2 in zip(all_ks, all_r2):
                curve_rows.append({"session": path.stem, "tirage": tirage + 1, "k": k, "r2": r2,
                                   "fraction_of_r2_all": r2 / r2_all if r2_all > 0 else float("nan")})
            k90_rows.append({"session": path.stem, "tirage": tirage + 1, "n_neurons": n_sample,
                             "r2_all": r2_all, "k90": k90})
            # Même format que scores_rf.csv (run_experiments) ; "seconds" inclut ici toute l'analyse
            score_rows.append({"session": path.stem, "tirage": tirage + 1, "model": "rf",
                               "n_neurons": n_sample, "n_valid_frames": len(y), "r2": r2_all,
                               "correlation": res["correlation"],
                               "best_params_per_test_block": repr(res["best_params"]),
                               "seconds": seconds})
            print(f"{path.stem} tirage {tirage + 1}: R2 all={r2_all:.4f}, k90={k90} ({seconds:.0f} s)")

    out_dir = root / "results" / "objectif1"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = args.suffix
    write_csv(out_dir / f"rf_importance{s}.csv", imp_rows)
    write_csv(out_dir / f"rf_k_curve{s}.csv", curve_rows)
    write_csv(out_dir / f"rf_k90{s}.csv", k90_rows)
    write_csv(out_dir / f"scores_rf_analysis{s}.csv", score_rows)
    summary_path = out_dir / f"rf_importance_stability{s}.csv"
    stability_summary(imp_rows).to_csv(summary_path, index=False)
    print("Saved:", summary_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tirages", type=int, default=5)
    p.add_argument("--max-sessions", type=int, default=None)
    p.add_argument("--n-repeats", type=int, default=2, help="répétitions de chaque permutation")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 7, 10, 15, 20, 50, 100, 150])
    p.add_argument("--normalisation", choices=["standard", "none"], default="standard")
    p.add_argument("--suffix", default="")
    run(p.parse_args())
