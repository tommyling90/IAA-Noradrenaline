"""Importance par permutation groupée par neurone.

temporal_features() aplatit (échantillons, décalages, neurones) en (échantillons, décalages*neurones) :
la colonne du neurone j au décalage o est o*n_neurons + j. Un neurone = n_offsets colonnes (7 pour t±3).
Pour mesurer l'importance d'un NEURONE, on permute ses 7 colonnes ensemble (même permutation de lignes),
ce qui casse le lien neurone <-> levier tout en gardant la structure temporelle interne de la fenêtre.
"""
import numpy as np
from sklearn.metrics import r2_score


def neuron_columns(neurons, n_neurons, n_offsets):
    """Indices de colonnes de X pour une liste de neurones (tous les décalages), triés."""
    neurons = np.asarray(neurons)
    cols = (np.arange(n_offsets)[:, None] * n_neurons + neurons[None, :]).ravel()
    return np.sort(cols)


def grouped_permutation_importance(model, X, y, n_neurons, n_repeats=2, rng=None, batch=8):
    """Baisse moyenne du R² quand on permute les colonnes d'un neurone. Retourne un vecteur (n_neurons,).

    Les copies permutées de plusieurs neurones sont empilées pour un seul appel à predict (plus rapide).
    """
    rng = np.random.default_rng(rng)
    n_offsets = X.shape[1] // n_neurons
    if n_offsets * n_neurons != X.shape[1]:
        raise ValueError(f"X has {X.shape[1]} columns, not a multiple of n_neurons={n_neurons}")
    baseline = r2_score(y, model.predict(X))
    m = len(y)
    drops = np.zeros((n_repeats, n_neurons))
    for rep in range(n_repeats):
        for start in range(0, n_neurons, batch):
            ids = np.arange(start, min(start + batch, n_neurons))
            stacked = np.tile(X, (len(ids), 1))
            for i, j in enumerate(ids):
                cols = neuron_columns([j], n_neurons, n_offsets)
                perm = rng.permutation(m)
                stacked[i * m:(i + 1) * m, cols] = X[np.ix_(perm, cols)]
            pred = model.predict(stacked).reshape(len(ids), m)
            for i, j in enumerate(ids):
                drops[rep, j] = baseline - r2_score(y, pred[i])
    return drops.mean(axis=0)


def k_for_fraction(ks, r2_k, r2_all, fraction=0.9):
    """Plus petit k dont le R² atteint fraction * R²(tous les neurones). NaN si R²(tous) <= 0 ou jamais atteint."""
    if not np.isfinite(r2_all) or r2_all <= 0:
        return float("nan")
    for k, r2 in zip(ks, r2_k):
        if r2 >= fraction * r2_all:
            return int(k)
    return float("nan")
