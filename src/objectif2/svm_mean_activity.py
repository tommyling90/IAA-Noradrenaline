"""
Objectif 2 — svm_mean_activity.py
Compare SVM linéaire avec :
- Features = 15 frames (original)
- Features = moyenne sur la fenêtre (1 valeur par neurone)
Mêmes folds et tirages pour comparaison équitable.
"""
import numpy as np
import json
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import os
from src.objectif2.data_loader import load_all_sessions, extract_trials, minimum_neurons, session_pairs
from src.objectif2.preprocessing import sample_neurons, flatten_trials, standardize, compute_class_weights
from src.objectif2.evaluation import consecutive_folds

SESSION_PAIRS = [
    (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),
    (12, 13), (14, 15), (16, 17), (18, 19),
    (20, 21), (22, 23), (24, 25),
]


def run_both_svms(session, n_subsamples, n_draws=20, n_folds=5,
                  normalize=True, rng_seed=42):
    X, y, _ = extract_trials(session)
    rng = np.random.default_rng(rng_seed)
    folds = consecutive_folds(len(y), n_folds)

    ba_15, auc_15 = [], []
    ba_mean, auc_mean = [], []

    for _ in range(n_draws):
        fold_ba15, fold_auc15 = [], []
        fold_bam, fold_aucm = [], []

        for tr_idx, te_idx in folds:
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
                continue

            # Même tirage de neurones pour les deux modèles
            X_tr_s, idx = sample_neurons(X_tr, n_subsamples, rng)
            X_te_s = X_te[:, idx, :]

            # --- Modèle 1 : 15 frames aplaties ---
            X_tr_f = flatten_trials(X_tr_s)
            X_te_f = flatten_trials(X_te_s)
            if normalize:
                X_tr_f, X_te_f = standardize(X_tr_f, X_te_f)
            cw = compute_class_weights(y_tr)
            m1 = LinearSVC(C=1.0, class_weight=cw, max_iter=2000)
            try:
                m1.fit(X_tr_f, y_tr)
                fold_ba15.append(balanced_accuracy_score(y_te, m1.predict(X_te_f)))
                score1 = m1.decision_function(X_te_f)
                if len(np.unique(y_te)) > 1:
                    fold_auc15.append(roc_auc_score(y_te, score1))
            except Exception:
                pass

            # --- Modèle 2 : moyenne sur la fenêtre ---
            X_tr_m = X_tr_s.mean(axis=2)   # (n_trials, n_neurons)
            X_te_m = X_te_s.mean(axis=2)
            if normalize:
                X_tr_m, X_te_m = standardize(X_tr_m, X_te_m)
            m2 = LinearSVC(C=1.0, class_weight=cw, max_iter=2000)
            try:
                m2.fit(X_tr_m, y_tr)
                fold_bam.append(balanced_accuracy_score(y_te, m2.predict(X_te_m)))
                score2 = m2.decision_function(X_te_m)
                if len(np.unique(y_te)) > 1:
                    fold_aucm.append(roc_auc_score(y_te, score2))
            except Exception:
                pass

        if fold_ba15:
            ba_15.append(np.mean(fold_ba15))
        if fold_auc15:
            auc_15.append(np.mean(fold_auc15))
        if fold_bam:
            ba_mean.append(np.mean(fold_bam))
        if fold_aucm:
            auc_mean.append(np.mean(fold_aucm))

    return {
        "session": f"{session['group']}/{session['mouse']}/{session['spot']}/D{session['day']}",
        "group": session["group"], "mouse": session["mouse"],
        "spot": session["spot"], "day": session["day"],
        "svm_15frames": {
            "mean_ba": float(np.mean(ba_15)) if ba_15 else None,
            "mean_auc": float(np.mean(auc_15)) if auc_15 else None,
        },
        "svm_mean": {
            "mean_ba": float(np.mean(ba_mean)) if ba_mean else None,
            "mean_auc": float(np.mean(auc_mean)) if auc_mean else None,
        },
    }


def main():
    ROOT = Path(__file__).resolve().parents[2]
    raw_dir = Path(os.environ.get("IAA_RAW_DIR", ROOT / "data" / "raw"))
    out_dir = Path(os.environ.get("IAA_OUT_DIR", ROOT / "results" / "objectif2"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Chargement des sessions...")
    sessions = load_all_sessions(raw_dir)
    min_n = minimum_neurons(sessions)
    n_sub = int(0.8 * min_n)
    print(f"Min neurones={min_n}, n_subsamples={n_sub}")

    results = []
    for pair_idx, (early_i, late_i) in enumerate(session_pairs(sessions)):
        for phase, si in [("early", early_i), ("late", late_i)]:
            s = sessions[si]
            print(f"  {phase} {s['group']}/{s['mouse']}/{s['spot']}/D{s['day']}...", end=" ")
            r = run_both_svms(s, n_sub)
            r["phase"] = phase
            r["pair"] = pair_idx
            results.append(r)
            print(f"15f BA={r['svm_15frames']['mean_ba']:.3f} | mean BA={r['svm_mean']['mean_ba']:.3f}")

    out_file = out_dir / "svm_comparison_mean_vs_15frames.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSauvegardé : {out_file}")


if __name__ == "__main__":
    main()