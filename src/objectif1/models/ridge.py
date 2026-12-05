from sklearn.linear_model import Ridge

def build():
    # Grille élargie vers les fortes régularisations : avec [0.1, 1, 10, 100], alpha=100 (la borne) était
    # choisi à chaque pli -> la recherche était coupée trop tôt (~1300 variables très corrélées, ~4600 frames).
    return Ridge(), {"regressor__alpha": [1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 1e7]}
