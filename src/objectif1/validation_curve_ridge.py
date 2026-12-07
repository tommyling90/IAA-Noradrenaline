"""Courbe de validation de Ridge : R² en fonction de alpha, sur l'entraînement et sur le test.

Pour chaque alpha (fixé, sans recherche), on fait la même CV externe par blocs que evaluate_model (5 blocs
contigus, purge temporelle), puis :
  - R² entraînement : moyenne sur les 5 plis du R² sur les blocs d'entraînement ;
  - R² test         : R² des prédictions hors-pli regroupées sur toute la session (comme evaluate_model).
Lecture : alpha petit -> train >> test (surapprentissage) ; alpha trop grand -> les deux baissent
(sous-apprentissage) ; le bon alpha est au pic du R² test.

ATTENTION : cette figure sert à COMPRENDRE le choix de alpha. Elle utilise les blocs test pour tous les alpha,
elle ne doit donc pas servir à choisir alpha (c'est le rôle de la CV interne dans evaluate_model).

Usage : python -m src.objectif1.validation_curve_ridge [--tirages 3]
Sorties : results/objectif1/figures/validation_ridge.png et validation_ridge.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline

from .data_loader import list_all_paths, load_session, minimum_neurons
from .preprocessing import average_lever, sample_neurons, temporal_features
from .evaluation import blocked_splits
from .normalisation.methods import get_normalizer
from .models import ridge
from .run_experiments import SEED, FRACTION
from .cluster.common import parse_session

ALPHAS = np.logspace(-1, 8, 19)          # 0.1 ... 1e8, 2 points par décade
OLD_GRID = (0.1, 100.0)                  # grille d'origine
TEST_COLOR, TRAIN_COLOR, INK, MUTED, GRID = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e", "#e4e3df"


def curve(X, y, centers, normalisation):
    splits = list(blocked_splits(centers, 5, 3))
    rows = []
    for alpha in ALPHAS:
        pred = np.full(len(y), np.nan)
        train_r2 = []
        for train, test in splits:
            model = Pipeline([("normalizer", get_normalizer(normalisation)), ("regressor", Ridge(alpha=alpha))])
            model.fit(X[train], y[train])
            train_r2.append(r2_score(y[train], model.predict(X[train])))
            pred[test] = model.predict(X[test])
        ok = np.isfinite(pred)
        rows.append({"alpha": alpha, "r2_train": float(np.mean(train_r2)), "r2_test": float(r2_score(y[ok], pred[ok]))})
    return rows


def _panel_key(session):
    """Un panneau par groupe (Ctrl / KO) ; si le groupe n'est pas dans le nom, un panneau par session."""
    g = str(parse_session(session)["group"]).lower()
    return "Ctrl" if "ctrl" in g else "KO" if "ko" in g else session


def plot(df, out_path):
    df = df.assign(panel=[_panel_key(s) for s in df["session"]])
    panels = list(dict.fromkeys(sorted(df["panel"])))
    new_grid = ridge.build()[1]["regressor__alpha"]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4), squeeze=False, sharey=True)
    for ax, panel in zip(axes[0], panels):
        sub = df[df["panel"] == panel]
        # Moyenne sur les tirages par session, puis moyenne des sessions du panneau
        per_session = sub.groupby(["session", "alpha"])[["r2_train", "r2_test"]].mean().reset_index()
        g = per_session.groupby("alpha")[["r2_train", "r2_test"]].mean()
        a = g.index.to_numpy()
        n_sessions = per_session["session"].nunique()
        ax.axvspan(*OLD_GRID, color=GRID, alpha=0.7, linewidth=0)
        ax.annotate("ancienne\ngrille", (np.sqrt(OLD_GRID[0] * OLD_GRID[1]), 0.97), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=8, color=MUTED)
        ax.axvspan(min(new_grid), max(new_grid), ymin=0, ymax=0.02, color=TEST_COLOR, alpha=0.5, linewidth=0)
        ax.annotate("nouvelle grille", (np.sqrt(min(new_grid) * max(new_grid)), 0.03), xycoords=("data", "axes fraction"),
                    ha="center", fontsize=8, color=TEST_COLOR)
        for _, s_df in per_session.groupby("session"):       # une ligne fine par session (test)
            ax.plot(s_df["alpha"], s_df["r2_test"], "-", color=TEST_COLOR, alpha=0.18, linewidth=1)
        ax.plot(a, g["r2_train"], "--", color=TRAIN_COLOR, linewidth=2, label="Entraînement (moyenne)")
        ax.plot(a, g["r2_test"], "-", color=TEST_COLOR, linewidth=2.5, label="Test hors-pli (moyenne)")
        best = g["r2_test"].idxmax()
        best_r2 = g.loc[best, "r2_test"]
        ax.plot(best, best_r2, "o", color=TEST_COLOR, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"pic : α={best:.0e}\nR²={best_r2:.3f}", (best, best_r2), xytext=(8, 8), textcoords="offset points",
                    fontsize=8, color=INK)
        if OLD_GRID[1] in g.index:
            old = g.loc[OLD_GRID[1], "r2_test"]
            ax.plot(OLD_GRID[1], old, "o", color=MUTED, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"α=100 : R²={old:.3f}", (OLD_GRID[1], old), xytext=(-8, 10), textcoords="offset points",
                        ha="right", fontsize=8, color=MUTED)
        ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xscale("log")
        ax.set_title(f"{panel} ({n_sessions} session{'s' if n_sessions > 1 else ''})", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("alpha (échelle log)", color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("R²", color=INK)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right")
    ymin = max(df.groupby(["session", "alpha"])["r2_test"].mean().min(), -0.6)
    axes[0][0].set_ylim(ymin - 0.05, 1.02)
    fig.suptitle("Ridge : courbe de validation", x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.04, "Lignes fines = une session (test, moyenne des tirages) ; trait bleu en bas = nouvelle grille. "
             "Figure explicative : alpha est choisi par la CV interne, pas sur cette courbe.", fontsize=8, color=MUTED)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)


def main(args):
    root = Path(__file__).resolve().parents[2]
    paths = list_all_paths(root / "data" / "preprocessed" / "objectif1")
    n_sample = int(np.floor(FRACTION * minimum_neurons(paths)))
    if args.max_sessions:
        paths = paths[:args.max_sessions]
    rows = []
    for path in paths:
        fluo, lever_raw = load_session(path)
        y_all = average_lever(lever_raw)
        for tirage in range(args.tirages):
            sampled, _ = sample_neurons(fluo, n_sample, np.random.default_rng(SEED + tirage))
            X, y, centers = temporal_features(sampled, y_all)
            for r in curve(X, y, centers, args.normalisation):
                rows.append({"session": path.stem, "tirage": tirage + 1, **r})
            print(f"{path.stem} tirage {tirage + 1} fait", flush=True)
    out_dir = root / "results" / "objectif1" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "validation_ridge.csv", index=False)
    plot(df, out_dir / "validation_ridge.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tirages", type=int, default=3)
    p.add_argument("--max-sessions", type=int, default=None)
    p.add_argument("--normalisation", choices=["standard", "none"], default="standard")
    p.add_argument("--replot", action="store_true", help="refaire seulement la figure à partir du CSV")
    a = p.parse_args()
    if a.replot:
        d = Path(__file__).resolve().parents[2] / "results" / "objectif1" / "figures"
        plot(pd.read_csv(d / "validation_ridge.csv"), d / "validation_ridge.png")
    else:
        main(a)
