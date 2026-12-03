"""Métriques complémentaires de la proposition (Objectif 1) :
  - R² et corrélation dans des fenêtres autour des appuis (le levier est surtout au repos) ;
  - niveau de hasard par décalage circulaire du levier par rapport aux neurones ;
  - profil temporel des poids de la Ridge (l'activité précède-t-elle ou suit-elle le levier ?).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

PRESSES_CSV = Path(__file__).resolve().parents[2] / "results" / "objectif1" / "presses.csv"
PRE, POST = 5, 10        # fenêtre autour de chaque appui : 5 images avant (1 s), 10 après (2 s), à 5 Hz


def load_presses(session):
    """Indices (en images) des appuis de la session, ou None si presses.csv est absent."""
    if not PRESSES_CSV.exists():
        return None
    d = pd.read_csv(PRESSES_CSV)
    return d.loc[d["session"] == session, "idx_press"].to_numpy()


def press_mask(centers, presses, pre=PRE, post=POST):
    """Vrai pour les lignes de X dont l'image centrale est dans [appui − pre, appui + post]."""
    centers = np.asarray(centers)
    mask = np.zeros(len(centers), dtype=bool)
    for p in presses:
        mask |= (centers >= p - pre) & (centers <= p + post)
    return mask


def window_scores(y, pred, mask):
    ok = mask & np.isfinite(pred)
    if ok.sum() < 10:
        return {"r2_press": np.nan, "correlation_press": np.nan, "n_press_frames": int(ok.sum())}
    yy, pp = y[ok], pred[ok]
    corr = float(np.corrcoef(yy, pp)[0, 1]) if np.std(yy) > 0 and np.std(pp) > 0 else np.nan
    return {"r2_press": float(r2_score(yy, pp)), "correlation_press": corr, "n_press_frames": int(ok.sum())}


def circular_shift(lever, presses, rng, min_frac=0.1):
    """Décale le levier (et ses appuis) d'un nombre aléatoire d'images, entre 10 % et 90 % de la session.
    La structure temporelle de chaque signal est gardée, seul leur alignement est détruit."""
    T = len(lever)
    shift = int(rng.integers(int(min_frac * T), int((1 - min_frac) * T)))
    new_presses = None if presses is None else (np.asarray(presses) + shift) % T
    return np.roll(lever, shift), new_presses, shift


def ridge_weight_profile(model, n_neurons, n_offsets):
    """Poids de la Ridge (variables standardisées) remis en (décalage, neurone).
    Décalage -3 = activité 3 images AVANT l'instant prédit, +3 = 3 images APRÈS."""
    coef = np.asarray(model.named_steps["regressor"].coef_).ravel()
    w = coef.reshape(n_offsets, n_neurons)             # même ordre que temporal_features : (offsets, neurones)
    radius = n_offsets // 2
    return pd.DataFrame({"offset": np.repeat(np.arange(-radius, radius + 1), n_neurons),
                         "neuron_pos": np.tile(np.arange(n_neurons), n_offsets),
                         "weight": w.ravel()})
