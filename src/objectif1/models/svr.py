from sklearn.svm import SVR

def build():
    # Grille resserrée : avec C ∈ [0.1, 1, 10, 100] et gamma ∈ ['scale', 0.001, 0.01, 0.1], la recherche choisissait
    # C=100 (la borne) et gamma='scale' dans tous les plis, pour ~24 min par tirage. On garde gamma='scale' et on
    # prolonge C au-delà de 100 : 3 combinaisons au lieu de 16.
    return SVR(kernel="rbf", gamma="scale", cache_size=500), {
        "regressor__C": [10.0, 100.0, 1000.0],
    }
