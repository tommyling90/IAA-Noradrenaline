"""
Objectif 2 — weight_noise_null.py
Référence « bruit pur » pour la concentration des poids du SVM linéaire (nombre de neurones pour 80 % du poids).
Pour chaque session : même nombre d'essais, même proportion succès/échecs, mêmes 133 neurones × 15 images,
même procédure que weight_analysis.py (5 blocs consécutifs, standardisation, LinearSVC C=1, poids moyens sur les 15 images),
mais l'activité est remplacée par du bruit gaussien indépendant (aucun signal).
Les nombres d'essais viennent de run_log.txt (pas besoin des données brutes).
Sortie : svm_linear_weights_noise.json dans le dossier des résultats.
"""
import ast, json, re, sys
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.objectif2.evaluation import consecutive_folds
from src.objectif2.preprocessing import compute_class_weights
from src.objectif2.weight_analysis import neurons_for_weight_threshold

N_NEURONS, N_FRAMES, N_DRAWS = 133, 15, 5


def trial_counts(log_file):
    pat = re.compile(r"^\S+ (.+?)/(\d+)/(Spot \d)/D(\d+) \S+ (\d+) neurones, (\{.*\})\s*$")
    out = []
    for line in Path(log_file).read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if m:
            c = ast.literal_eval(m.group(6))
            out.append((m.group(1), m.group(2), m.group(3), int(m.group(4)), c.get("hit", 0), c.get("miss", 0)))
    return out


def main(results_dir):
    rng = np.random.default_rng(0)
    rows = []
    for group, mouse, spot, day, hit, miss in trial_counts(Path(results_dir) / "run_log.txt"):
        n = hit + miss
        y = np.array([1] * hit + [0] * miss)
        needed = []
        for _ in range(N_DRAWS):
            rng.shuffle(y)
            fold_n = []
            for tr, _te in consecutive_folds(n, 5):
                y_tr = y[tr]
                if len(np.unique(y_tr)) < 2:
                    continue
                X = rng.normal(size=(len(tr), N_NEURONS * N_FRAMES))
                X = (X - X.mean(0)) / X.std(0)
                m = LinearSVC(C=1.0, class_weight=compute_class_weights(y_tr), max_iter=2000).fit(X, y_tr)
                w = np.abs(m.coef_[0].reshape(N_NEURONS, N_FRAMES)).mean(axis=1)
                fold_n.append(neurons_for_weight_threshold(w, 0.80))
            if fold_n:
                needed.append(np.mean(fold_n))
        rows.append({"session": f"{group}/{mouse}/{spot}/D{day}", "group": group, "mouse": mouse, "spot": spot, "day": day,
                     "mean_n_neurons_80pct": float(np.mean(needed)), "std_n_neurons_80pct": float(np.std(needed)),
                     "n_trials": n, "n_draws": N_DRAWS})
        print(f"{rows[-1]['session']}  n={n}  n80 (bruit pur) = {rows[-1]['mean_n_neurons_80pct']:.1f}")
    out = Path(results_dir) / "svm_linear_weights_noise.json"
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=2)
    print("Sauvegardé :", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "objectif2")
