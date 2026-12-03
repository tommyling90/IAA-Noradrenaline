"""Une tâche = UN modèle sur UNE session, pour une plage de tirages.

Fait exactement le même calcul que run_experiments.py (mêmes graines, même échantillonnage, même evaluate_model),
mais :
  - la session est choisie par nom (--session) ou par numéro (--session-index, ou SLURM_ARRAY_TASK_ID) ;
  - n_sample vient de cluster_config.json (identique pour toutes les tâches) ;
  - chaque tirage est écrit dans son propre fichier results/objectif1/raw/<modèle>/<session>/tirage_XX.csv ;
  - un tirage déjà calculé est sauté -> une tâche interrompue (limite de temps) reprend où elle s'était arrêtée ;
  - le nombre de cœurs est plafonné (--n-cpus, ou SLURM_CPUS_PER_TASK).

Modèles : ceux de run_experiments.MODELS (ridge, svr, rf, mlp) + "rf_analysis" (importance + courbe top-k,
qui produit aussi le score rf : pas besoin de relancer "rf" sur les mêmes tirages) + "ridge_chance" (Ridge avec
le levier décalé circulairement : niveau de hasard ; un tirage = un décalage).

En plus du R² sur toute la session, chaque score contient le R² et la corrélation autour des appuis (r2_press,
correlation_press ; voir extra_metrics.py). Ridge écrit aussi ses poids (tirage_XX_weights.csv), et le tirage 1
de chaque modèle garde ses prédictions (tirage_01_pred.npz) pour les figures d'exemple.

Exemples :
    python -m src.objectif1.cluster.run_job --model rf --session-index 0 --tirages 1-2
    python -m src.objectif1.cluster.run_job --model mlp --session mouse1382_spot1_D1 --n-cpus 6
    python -m src.objectif1.cluster.run_job --model rf_analysis --session-index 0 --tirages 1-5
    python -m src.objectif1.cluster.run_job --list        # affiche les sessions et leur numéro
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from .common import DATA_DIR, RAW_DIR, load_config, set_n_cpus, write_atomic

RF_ANALYSIS_KS = [1, 2, 3, 4, 5, 7, 10, 15, 20, 50, 100, 150]
RF_ANALYSIS_REPEATS = 2


def parse_tirages(text, n_tirages):
    """'1-20' -> [1..20], '6' -> [6], '1,3,5' -> [1,3,5]. Tirages indexés sur 1, comme dans scores.csv."""
    if text is None:
        return list(range(1, n_tirages + 1))
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def resolve_session(args, sessions):
    if args.session:
        if args.session not in sessions:
            raise SystemExit(f"Session inconnue : {args.session}. Voir --list")
        return args.session
    index = args.session_index if args.session_index is not None else os.environ.get("SLURM_ARRAY_TASK_ID")
    if index is None:
        raise SystemExit("Donner --session, --session-index, ou lancer dans un tableau de tâches SLURM")
    index = int(index)
    if not 0 <= index < len(sessions):
        raise SystemExit(f"--session-index {index} hors limites (0..{len(sessions) - 1})")
    return sessions[index]


def one_tirage(model_name, X, y, centers, n_sample, normalisation, tirage, seed):
    """Retourne {nom_fichier: DataFrame} pour un tirage. Le fichier « score » est écrit en dernier."""
    from ..evaluation import evaluate_model
    from ..run_experiments import MODELS

    if model_name == "rf_analysis":
        from ..rf_analysis import analyse_tirage
        from ..importance import k_for_fraction
        ks = sorted({k for k in RF_ANALYSIS_KS if k < n_sample})
        res = analyse_tirage(X, y, centers, n_sample, ks, normalisation, RF_ANALYSIS_REPEATS,
                             rng=np.random.default_rng(seed + 1000 + tirage - 1))  # comme rf_analysis.py
        all_ks, all_r2 = ks + [n_sample], res["r2_k"] + [res["r2_all"]]
        imp = res["importance"]
        ranks = np.empty(n_sample, dtype=int)
        ranks[np.argsort(-imp)] = np.arange(1, n_sample + 1)
        r2_all = res["r2_all"]
        return {
            "importance": pd.DataFrame({"neuron_pos": np.arange(n_sample), "importance": imp, "rank": ranks}),
            "k_curve": pd.DataFrame({"k": all_ks, "r2": all_r2,
                                     "fraction_of_r2_all": [r / r2_all if r2_all > 0 else np.nan for r in all_r2]}),
            "score": pd.DataFrame([{"model": "rf", "r2": r2_all, "correlation": res["correlation"],
                                    "k90": k_for_fraction(all_ks, all_r2, r2_all, 0.9),
                                    "best_params_per_test_block": repr(res["best_params"])}]),
            "predictions": res["predictions"],
        }

    base = "ridge" if model_name == "ridge_chance" else model_name
    estimator, grid = MODELS[base]()
    result = evaluate_model(X, y, centers, estimator, grid, normalisation=normalisation)
    out = {"score": pd.DataFrame([{"model": model_name, "r2": result["r2"],
                                   "correlation": result["correlation"],
                                   "best_params_per_test_block": repr(result["best_params_per_test_block"])}]),
           "predictions": result["predictions"]}
    if model_name == "ridge":
        # Profil des poids : Ridge réentraînée sur toute la session avec l'alpha choisi (médiane des 5 plis)
        from sklearn.base import clone
        from sklearn.pipeline import Pipeline
        from ..normalisation.methods import get_normalizer
        from ..extra_metrics import ridge_weight_profile
        alpha = float(np.median([p["regressor__alpha"] for p in result["best_params_per_test_block"]]))
        model = Pipeline([("normalizer", get_normalizer(normalisation)),
                          ("regressor", clone(estimator).set_params(alpha=alpha))]).fit(X, y)
        out["weights"] = ridge_weight_profile(model, n_sample, X.shape[1] // n_sample).assign(alpha=alpha)
    return out


def main(args):
    config = load_config()
    sessions = config["sessions"]
    if args.list:
        for i, s in enumerate(sessions):
            print(f"[{i:2d}] {s}")
        return
    n_cpus = set_n_cpus(args.n_cpus)   # avant tout calcul joblib

    from ..data_loader import load_session
    from ..preprocessing import average_lever, sample_neurons, temporal_features
    from ..extra_metrics import circular_shift, load_presses, press_mask, window_scores

    session = resolve_session(args, sessions)
    tirages = parse_tirages(args.tirages, config["n_tirages"] if args.model != "rf_analysis" else 5)
    n_sample, seed = config["n_sample"], config["seed"]
    out_dir = RAW_DIR / args.model / session
    todo = [t for t in tirages if not (out_dir / f"tirage_{t:02d}_score.csv").exists()]
    print(f"model={args.model} session={session} n_sample={n_sample} cpus={n_cpus or 'tous'} "
          f"tirages={tirages[0]}..{tirages[-1]} ({len(tirages) - len(todo)} déjà faits)")
    if not todo:
        return

    fluo, lever_raw = load_session(DATA_DIR / f"{session}.npz")
    if fluo.shape[0] != config["n_neurons_per_session"][session]:
        raise SystemExit(f"{session} a changé depuis prepare ({fluo.shape[0]} neurones) : relancer prepare")
    y_all = average_lever(lever_raw)
    presses_all = load_presses(session)
    if presses_all is None:
        print("  (results/objectif1/presses.csv absent : pas de métriques autour des appuis)")

    for tirage in todo:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + tirage - 1)       # même graine que run_experiments (tirage indexé sur 1)
        sampled, idx = sample_neurons(fluo, n_sample, rng)
        lever, presses, shift = y_all, presses_all, None
        if args.model == "ridge_chance":                     # hasard : levier décalé, graine propre au décalage
            lever, presses, shift = circular_shift(y_all, presses_all, np.random.default_rng(seed + 5000 + tirage))
        X, y, centers = temporal_features(sampled, lever)
        outputs = one_tirage(args.model, X, y, centers, n_sample, args.normalisation, tirage, seed)
        seconds = round(time.perf_counter() - t0, 1)

        pred = outputs.pop("predictions")
        score = outputs["score"]
        if presses is not None:
            for k, v in window_scores(y, pred, press_mask(centers, presses)).items():
                score[k] = v
        if shift is not None:
            score["shift"] = shift
        if tirage == 1 and args.model != "ridge_chance":     # prédictions gardées pour les figures d'exemple
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_dir / "tirage_01_pred.tmp.npz"
            np.savez_compressed(tmp, centers=centers.astype(np.int32), y=y.astype(np.float32),
                                pred=pred.astype(np.float32))
            os.replace(tmp, out_dir / "tirage_01_pred.npz")

        common = {"session": session, "tirage": tirage, "n_neurons": n_sample, "n_valid_frames": len(y)}
        if "importance" in outputs:   # position dans le tirage -> indice d'origine du neurone dans la session
            imp = outputs["importance"]
            imp.insert(0, "neuron", idx[imp.pop("neuron_pos").to_numpy()])
        if "weights" in outputs:
            w = outputs["weights"]
            w.insert(0, "neuron", idx[w.pop("neuron_pos").to_numpy()])
        for name in [n for n in outputs if n != "score"] + ["score"]:
            df = outputs[name]
            for col, val in reversed(list(common.items())):
                df.insert(0, col, val)
            if name == "score":
                df["normalisation"] = args.normalisation
                df["seconds"] = seconds
            write_atomic(df, out_dir / f"tirage_{tirage:02d}_{name}.csv")
        print(f"  tirage {tirage}: R2={outputs['score']['r2'].iloc[0]:.4f} ({seconds:.0f} s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["ridge", "svr", "rf", "mlp", "rf_analysis", "ridge_chance"])
    p.add_argument("--session", help="nom de la session (ex. mouse1382_spot1_D1)")
    p.add_argument("--session-index", type=int, help="numéro dans cluster_config.json (sinon SLURM_ARRAY_TASK_ID)")
    p.add_argument("--tirages", help="ex. 1-20, 6-20, 1,3,5 (défaut : 1-20, ou 1-5 pour rf_analysis)")
    p.add_argument("--normalisation", choices=["standard", "none"], default="standard")
    p.add_argument("--n-cpus", type=int, help="cœurs à utiliser (défaut : SLURM_CPUS_PER_TASK, sinon tous)")
    p.add_argument("--list", action="store_true", help="lister les sessions et leur numéro")
    a = p.parse_args()
    if not a.list and not a.model:
        p.error("--model est requis")
    main(a)
