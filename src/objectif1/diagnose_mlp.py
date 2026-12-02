"""Diagnostic du temps de calcul du MLP (Objectif 1).

Entraîne UN MLP (meilleurs hyperparamètres trouvés : alpha=30, (128, 64)) sur l'entraînement du 1er pli externe
du tirage 1 de la 1re session, dans plusieurs configurations, et affiche pour chacune :
  - le temps d'entraînement et le nombre d'époques (n_iter_) -> la limite max_iter est-elle atteinte ?
  - le R² sur le bloc test -> la configuration plus rapide dégrade-t-elle la prédiction ?

Configurations :
  A. référence, 1 thread BLAS     (= situation d'un worker de GridSearchCV, qui tourne sur 1 cœur)
  B. référence, tous les threads  (= situation du réentraînement final dans fit_best)
  C. batch_size=500, 1 thread     (moins de mises à jour par époque)

Usage : python -m src.objectif1.diagnose_mlp        (~ quelques minutes)
"""
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data_loader import list_all_paths, load_session, minimum_neurons
from .preprocessing import average_lever, sample_neurons, temporal_features
from .evaluation import blocked_splits
from .normalisation.methods import get_normalizer
from .models import mlp
from .run_experiments import SEED, FRACTION


def main():
    root = Path(__file__).resolve().parents[2]
    paths = list_all_paths(root / "data" / "preprocessed" / "objectif1")
    n_sample = int(np.floor(FRACTION * minimum_neurons(paths)))
    fluo, lever_raw = load_session(paths[0])
    sampled, _ = sample_neurons(fluo, n_sample, np.random.default_rng(SEED))
    X, y, centers = temporal_features(sampled, average_lever(lever_raw))
    train, test = next(blocked_splits(centers, 5, 3))
    print(f"Session {paths[0].stem}: X_train {X[train].shape}, X_test {X[test].shape}")

    estimator, _ = mlp.build()
    base = Pipeline([("normalizer", get_normalizer("standard")), ("regressor", estimator)])
    base.set_params(regressor__regressor__alpha=30.0, regressor__regressor__hidden_layer_sizes=(128, 64))
    max_iter = base.get_params()["regressor__regressor__max_iter"]

    configs = [("A. référence, 1 thread", {}, 1),
               ("B. référence, tous threads", {}, None),
               ("C. batch_size=500, 1 thread", {"regressor__regressor__batch_size": 500}, 1)]

    print(f"\n{'configuration':32s} {'temps (s)':>10s} {'époques':>8s} {'R² test':>8s}")
    for name, params, threads in configs:
        model = clone(base).set_params(**params)
        with threadpool_limits(limits=threads), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            t0 = time.perf_counter()
            model.fit(X[train], y[train])
            seconds = time.perf_counter() - t0
        n_iter = model.named_steps["regressor"].regressor_.n_iter_
        r2 = r2_score(y[test], model.predict(X[test]))
        flag = "  <- max_iter atteint" if any(issubclass(x.category, ConvergenceWarning) for x in w) else ""
        print(f"{name:32s} {seconds:10.1f} {n_iter:5d}/{max_iter} {r2:8.4f}{flag}")


if __name__ == "__main__":
    main()
