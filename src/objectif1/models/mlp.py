from sklearn.compose import TransformedTargetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SEED = 42


def build():
    """Perceptron multicouche. À utiliser avec --normalisation standard (entrées centrées-réduites).

    - TransformedTargetRegressor : la position du levier est aussi standardisée pendant l'entraînement
      (le MLP est sensible à l'échelle de y), puis les prédictions sont remises à l'échelle d'origine.
    - early_stopping=False : sklearn prendrait 10 % de validation AU HASARD parmi des frames corrélées dans
      le temps -> arrêt trop optimiste. On contrôle plutôt le surapprentissage par alpha (pénalité L2) et
      on arrête quand la perte d'entraînement ne baisse plus (tol / n_iter_no_change).
    - Avec ~1300 variables d'entrée et ~4600 frames, il faut une régularisation forte.
      Test (souris 1382 J1, 2 tirages) avec alpha ∈ {0.01, 1, 10} et (64,) / (128, 64) : alpha=10 (borne) choisi
      9 fois sur 10, (128, 64) 9 fois sur 10 -> grille déplacée vers des alpha plus forts, architecture fixée.
      4 combinaisons x 3 plis internes = 12 fits : une seule vague sur 12 cœurs.
    """
    mlp = MLPRegressor(activation="relu", solver="adam", learning_rate_init=1e-3,
                       batch_size=200, max_iter=200, early_stopping=False,
                       tol=1e-4, n_iter_no_change=10, random_state=SEED)
    model = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    # Pipeline("regressor") -> TransformedTargetRegressor("regressor") -> MLPRegressor
    return model, {
        "regressor__regressor__hidden_layer_sizes": [(128, 64)],
        "regressor__regressor__alpha": [10.0, 30.0, 100.0, 300.0],
    }
