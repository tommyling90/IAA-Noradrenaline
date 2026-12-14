"""
Objectif 2 — weight_analysis.py
Analyse des poids du SVM linéaire :
1. Nombre de neurones nécessaires pour atteindre 80% du poids total
2. Comparaison début vs fin, Ctrl vs KO
"""
import numpy as np
from sklearn.svm import LinearSVC
from src.objectif2.data_loader import load_all_sessions, extract_trials, minimum_neurons, SESSIONS_CONFIG
from src.objectif2.preprocessing import sample_neurons, flatten_trials, standardize, compute_class_weights
from src.objectif2.evaluation import consecutive_folds
from pathlib import Path
import json
import os


def neurons_for_weight_threshold(weights, threshold=0.80):
    """
    Retourne le nombre minimum de neurones dont les poids absolus cumulés
    atteignent `threshold` fraction du poids total.
    weights : (n_neurons,) — poids par neurone (moyennés sur les frames)
    """
    abs_w = np.abs(weights)
    sorted_w = np.sort(abs_w)[::-1]  # décroissant
    cumsum = np.cumsum(sorted_w)
    total = cumsum[-1]
    n_needed = np.searchsorted(cumsum, threshold * total) + 1
    return int(n_needed)


def analyze_weights_session(session, n_subsamples, n_draws=20, n_folds=5,
                             normalize=True, threshold=0.80, rng_seed=42):
    """
    Pour une session, entraîne le SVM linéaire et analyse les poids.
    Retourne la moyenne du nombre de neurones nécessaires pour atteindre le seuil.
    """
    X, y, _ = extract_trials(session)
    rng = np.random.default_rng(rng_seed)
    folds = consecutive_folds(len(y), n_folds)

    n_needed_list = []

    for _ in range(n_draws):
        fold_n = []
        for tr_idx, te_idx in folds:
            X_tr = X[tr_idx]
            y_tr = y[tr_idx]
            if len(np.unique(y_tr)) < 2:
                continue

            # Sous-échantillonnage
            X_tr_s, idx = sample_neurons(X_tr, n_subsamples, rng)
            X_tr_f = flatten_trials(X_tr_s)  # (n_trials, n_neurons * n_frames)

            if normalize:
                mean = X_tr_f.mean(axis=0)
                std  = X_tr_f.std(axis=0)
                std[std == 0] = 1.0
                X_tr_f = (X_tr_f - mean) / std

            cw = compute_class_weights(y_tr)
            model = LinearSVC(C=1.0, class_weight=cw, max_iter=2000)
            try:
                model.fit(X_tr_f, y_tr)
            except Exception:
                continue

            # Poids : (1, n_neurons * n_frames) -> reshape -> moyenne sur frames
            w = model.coef_[0]  # (n_neurons * n_frames,)
            n_frames = X_tr_s.shape[2]
            n_neurons = X_tr_s.shape[1]
            w_matrix = w.reshape(n_neurons, n_frames)
            w_per_neuron = np.mean(np.abs(w_matrix), axis=1)  # (n_neurons,)

            n_needed = neurons_for_weight_threshold(w_per_neuron, threshold)
            fold_n.append(n_needed)

        if fold_n:
            n_needed_list.append(np.mean(fold_n))

    return {
        "session": f"{session['group']}/{session['mouse']}/{session['spot']}/D{session['day']}",
        "group":   session["group"],
        "mouse":   session["mouse"],
        "spot":    session["spot"],
        "day":     session["day"],
        "mean_n_neurons_80pct": float(np.mean(n_needed_list)) if n_needed_list else None,
        "std_n_neurons_80pct":  float(np.std(n_needed_list))  if n_needed_list else None,
        "n_subsamples": n_subsamples,
        "threshold": threshold,
    }


def main():
    ROOT    = Path(__file__).resolve().parents[2]
    raw_dir = Path(os.environ.get("IAA_RAW_DIR", ROOT / "data" / "raw"))
    out_dir = Path(os.environ.get("IAA_OUT_DIR", ROOT / "results" / "objectif2"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement des sessions...")
    sessions = load_all_sessions(raw_dir)
    min_n  = minimum_neurons(sessions)
    n_sub  = int(0.8 * min_n)
    print(f"Min neurones={min_n}, n_subsamples={n_sub}")

    results = []
    for s in sessions:
        print(f"  {s['group']}/{s['mouse']}/{s['spot']}/D{s['day']}...", end=" ")
        r = analyze_weights_session(s, n_subsamples=n_sub)
        results.append(r)
        print(f"n_neurons_80% = {r['mean_n_neurons_80pct']:.1f} ± {r['std_n_neurons_80pct']:.1f}")

    out_file = out_dir / "svm_linear_weights.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSauvegardé : {out_file}")


if __name__ == "__main__":
    main()