from sklearn.ensemble import RandomForestRegressor

SEED = 42


def build():
    # n_jobs=1 : GridSearchCV parallélise déjà les fits (n_jobs=-1), on évite le parallélisme imbriqué.
    # max_features="sqrt" : ~36 variables testées par split sur ~1300 -> rapide et décorrèle les arbres.
    # 100 arbres : ~2x plus rapide que 200, perte de précision généralement faible
    return RandomForestRegressor(n_estimators=100, max_features="sqrt",
                                 random_state=SEED, n_jobs=1), {
        "regressor__max_depth": [10, None],
        "regressor__min_samples_leaf": [5, 20],
    }
