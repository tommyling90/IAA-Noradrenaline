"""Figures de comparaison pour l'Objectif 1, à partir des sorties de run_experiments / rf_analysis / cluster.merge.

Figures (results/objectif1/figures/) — chacune répond à une question de la proposition :
  1_modeles.png              Quel modèle décode le mieux ? R² et corrélation par modèle (1 point = 1 session)
  2_gain_vs_ridge.png        Gain des modèles non linéaires : R² modèle vs R² Ridge, session par session
  3_apprentissage_r2.png     Le R² augmente-t-il entre début (J1/J2) et fin (J13/J14) ? Ctrl vs KO
  4_delta_apprentissage.png  Changement de R² (fin − début) par champ, par groupe et par modèle
  5_rf_courbe_k.png          Forêt : fraction du R² atteinte avec les k neurones les plus importants
  6_rf_k90.png               Forêt : nombre de neurones pour 90 % du R², début vs fin, Ctrl vs KO
  7_rf_concentration.png     Forêt : part cumulée de l'importance portée par les n premiers neurones
+ resume_sessions.csv        moyenne / écart-type sur les tirages, par session et par modèle

Unité statistique : la SESSION (moyenne des tirages). Les tirages d'une même session ne sont pas indépendants ;
leur écart-type est montré en barre d'erreur, il ne compte pas comme des répétitions.

Sources :
  --source final  : results/objectif1/final/ (produit par cluster.merge)
  --source local  : results/objectif1/scores*.csv, rf_*.csv (produits par run_experiments / rf_analysis)
  --source auto   : final s'il existe (et sans --suffix), sinon local                     [défaut]

Usage :
    python -m src.objectif1.plots
    python -m src.objectif1.plots --source local --suffix _test     # fichiers de test
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cluster.common import RESULTS_DIR, parse_session

MODEL_ORDER = ["ridge", "svr", "rf", "mlp"]
MODEL_LABEL = {"ridge": "Ridge", "svr": "SVR", "rf": "Forêt", "mlp": "MLP"}
# Couleur = groupe (identité fixe, jamais réattribuée). Palette de référence validée, 3 premières places.
GROUP_COLOR = {"Ctrl": "#2a78d6", "KO": "#eb6834", "Groupe ?": "#8a8984"}
PHASE_MARKER = {"Début": "o", "Fin": "s", "Autre": "^"}
PHASE_LINE = {"Début": "--", "Fin": "-", "Autre": ":"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ----------------------------------------------------------------------------------------------- données
def _read(paths):
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    return pd.concat(frames, ignore_index=True) if frames else None


def load_results(source, suffix, results_dir=RESULTS_DIR):
    final = results_dir / "final"
    if source == "auto":
        source = "final" if (final / "scores_all.csv").exists() and not suffix else "local"
    if source == "final":
        d = {"scores": _read([final / "scores_all.csv"]),
             "k_curve": _read([final / "rf_k_curve.csv"]),
             "k90": _read([final / "rf_k90.csv"]),
             "importance": _read([final / "rf_importance.csv"])}
    else:
        r, s = results_dir, suffix
        names = [f"scores{s}.csv", f"scores_rf_analysis{s}.csv"] + [f"scores_{m}{s}.csv" for m in MODEL_ORDER]
        d = {"scores": _read([r / n for n in names]),
             "k_curve": _read([r / f"rf_k_curve{s}.csv"]),
             "k90": _read([r / f"rf_k90{s}.csv"]),
             "importance": _read([r / f"rf_importance{s}.csv"])}
    if d["scores"] is None:
        raise SystemExit(f"Aucun fichier de scores trouvé (source={source}, suffix='{suffix}')")
    # Un même (session, modèle, tirage) peut venir de deux fichiers (ex. rf et rf_analysis) : même graine, on garde 1
    d["scores"] = d["scores"].drop_duplicates(["session", "model", "tirage"], keep="last")
    for key, df in d.items():
        if df is not None:
            d[key] = add_meta(df)
    print(f"source={source}: {d['scores']['session'].nunique()} sessions, modèles={sorted(d['scores']['model'].unique())}")
    return d


def _group_label(g):
    g = str(g).lower() if isinstance(g, str) and g else ""
    if "ctrl" in g or "control" in g:
        return "Ctrl"
    if "ko" in g:
        return "KO"
    return "Groupe ?"


def add_meta(df):
    """Ajoute groupe / souris / champ / jour / phase / champ_id à partir du nom de session."""
    df = df.drop(columns=[c for c in ["group", "mouse", "spot", "day"] if c in df.columns])
    meta = pd.DataFrame([parse_session(s) for s in df["session"]], index=df.index)
    df = pd.concat([df, meta], axis=1)
    df["group"] = df["group"].map(_group_label)
    day = pd.to_numeric(df["day"], errors="coerce")
    df["day"] = day
    df["phase"] = np.where(day <= 2, "Début", np.where(day >= 13, "Fin", "Autre"))
    df["field"] = df["group"] + " · souris " + df["mouse"].astype(str) + " · champ " + df["spot"].astype(str)
    return df


def session_summary(scores):
    keys = ["session", "group", "mouse", "spot", "day", "phase", "field", "model"]
    out = (scores.groupby(keys, dropna=False)
                 .agg(r2=("r2", "mean"), r2_sd=("r2", "std"),
                      correlation=("correlation", "mean"), correlation_sd=("correlation", "std"),
                      n_tirages=("tirage", "nunique"))
                 .reset_index())
    return out


def paired_fields(summary, value):
    """Une ligne par (champ, modèle, paire de jours) : valeur début, valeur fin. J1↔J13 et J2↔J14."""
    rows = []
    for (field, model), g in summary.groupby(["field", "model"]):
        early, late = g[g["phase"] == "Début"], g[g["phase"] == "Fin"]
        for _, e in early.iterrows():
            match = late[late["day"] == e["day"] + 12]
            if match.empty and len(early) == 1 and len(late) == 1:
                match = late          # une seule paire possible dans ce champ
            for _, l in match.iterrows():
                rows.append({"field": field, "group": e["group"], "model": model,
                             "day_early": e["day"], "day_late": l["day"],
                             "early": e[value], "late": l[value], "delta": l[value] - e[value]})
    return pd.DataFrame(rows, columns=["field", "group", "model", "day_early", "day_late", "early", "late", "delta"])


# ----------------------------------------------------------------------------------------------- style
def style_axes(ax, ylabel=None, xlabel=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK)


def log_axis(ax):
    """Axe x logarithmique avec des nombres lisibles (1, 2, 5, 10, 20, 50, 100, ...) au lieu de 10^n."""
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200, 500]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def legend_handles(groups, phases=None):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GROUP_COLOR[g], marker="o", linestyle="", markersize=8, label=g) for g in groups]
    if phases:
        h += [Line2D([], [], color=MUTED, marker=PHASE_MARKER[p], linestyle="", markersize=8, markerfacecolor="none",
                     label=f"{p}") for p in phases]
    return h


def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)


def models_in(df):
    present = set(df["model"])
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


# ----------------------------------------------------------------------------------------------- figures
def fig_models(summary, out_dir):
    models = models_in(summary)
    fig, axes = plt.subplots(1, 2, figsize=(4 + 1.6 * len(models), 4.2))
    rng = np.random.default_rng(0)
    for ax, (metric, label) in zip(axes, [("r2", "R² (hors-pli)"), ("correlation", "Corrélation prédit / réel")]):
        for i, m in enumerate(models):
            g = summary[summary["model"] == m]
            x = i + rng.uniform(-0.15, 0.15, len(g))
            for xi, (_, row) in zip(x, g.iterrows()):
                ax.errorbar(xi, row[metric], yerr=row[f"{metric}_sd"] if row["n_tirages"] > 1 else None,
                            fmt=PHASE_MARKER[row["phase"]], color=GROUP_COLOR[row["group"]], markersize=8,
                            elinewidth=0.8, ecolor=GROUP_COLOR[row["group"]] + "55", capsize=0,
                            markeredgecolor="white", markeredgewidth=1.5)
            med = g[metric].median()
            ax.hlines(med, i - 0.3, i + 0.3, color=INK, linewidth=2)
            ax.annotate(f"{med:.2f}", (i + 0.32, med), va="center", fontsize=8, color=MUTED)
        if metric == "r2":
            ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        style_axes(ax, label)
    axes[0].set_title("Performance de décodage par modèle", loc="left", color=INK)
    axes[1].legend(handles=legend_handles(sorted(summary["group"].unique()), sorted(summary["phase"].unique())),
                   frameon=False, fontsize=8, loc="best")
    fig.text(0.01, -0.03, "1 point = 1 session (moyenne des tirages), barre = écart-type entre tirages, "
             "trait noir = médiane des sessions", fontsize=8, color=MUTED)
    save(fig, out_dir, "1_modeles.png")


def fig_gain_vs_ridge(summary, out_dir):
    others = [m for m in models_in(summary) if m != "ridge"]
    if "ridge" not in set(summary["model"]) or not others:
        print("Figure 2 sautée : il faut Ridge et au moins un autre modèle")
        return
    wide = summary.pivot_table(index=["session", "group", "phase"], columns="model", values="r2").reset_index()
    fig, axes = plt.subplots(1, len(others), figsize=(3.8 * len(others), 3.8), squeeze=False)
    lo = np.nanmin(wide[["ridge"] + others].to_numpy())
    hi = np.nanmax(wide[["ridge"] + others].to_numpy())
    pad = 0.05 * (hi - lo or 1)
    for ax, m in zip(axes[0], others):
        sub = wide.dropna(subset=["ridge", m])
        for _, row in sub.iterrows():
            ax.plot(row["ridge"], row[m], PHASE_MARKER[row["phase"]], color=GROUP_COLOR[row["group"]],
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, linewidth=1, linestyle="--")
        n_above = int((sub[m] > sub["ridge"]).sum())
        ax.set_title(f"{MODEL_LABEL.get(m, m)} > Ridge : {n_above}/{len(sub)} sessions", loc="left",
                     color=INK, fontsize=10)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        style_axes(ax, f"R² {MODEL_LABEL.get(m, m)}", "R² Ridge")
    axes[0][-1].legend(handles=legend_handles(sorted(wide["group"].unique()), sorted(wide["phase"].unique())),
                       frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.04, "Au-dessus de la diagonale : le modèle non linéaire fait mieux que Ridge sur cette session",
             fontsize=8, color=MUTED)
    save(fig, out_dir, "2_gain_vs_ridge.png")


def _paired_panel(ax, pairs, title, ylabel, legend=True):
    """Début → Fin : une ligne fine par champ, une ligne épaisse = moyenne du groupe."""
    for g, sub in pairs.groupby("group"):
        c = GROUP_COLOR[g]
        for _, row in sub.iterrows():
            ax.plot([0, 1], [row["early"], row["late"]], color=c, linewidth=1, alpha=0.45, marker="o",
                    markersize=5)
        ax.plot([0, 1], [sub["early"].mean(), sub["late"].mean()], color=c, linewidth=3, marker="o",
                markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=f"{g} (n={len(sub)} champs)")
    ax.set_xticks([0, 1], ["Début\n(J1/J2)", "Fin\n(J13/J14)"])
    ax.set_xlim(-0.3, 1.3)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    style_axes(ax, ylabel)
    if legend:
        ax.legend(frameon=False, fontsize=8)


def fig_learning(summary, out_dir):
    pairs = paired_fields(summary, "r2")
    if pairs.empty:
        print("Figures 3-4 sautées : aucune paire début/fin (même champ, J1↔J13 ou J2↔J14)")
        return
    models = models_in(pairs)
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.8), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        first = m == models[0]
        _paired_panel(ax, pairs[pairs["model"] == m], MODEL_LABEL.get(m, m), "R² (hors-pli)" if first else None,
                      legend=first)
    fig.suptitle("Évolution du décodage avec l'apprentissage", x=0.01, ha="left", color=INK)
    save(fig, out_dir, "3_apprentissage_r2.png")

    # Delta par groupe et par modèle
    groups = sorted(pairs["group"].unique())
    fig, ax = plt.subplots(figsize=(2 + 1.5 * len(models), 3.8))
    width = 0.6 / max(len(groups), 1)
    rng = np.random.default_rng(0)
    for gi, g in enumerate(groups):
        for i, m in enumerate(models):
            d = pairs[(pairs["group"] == g) & (pairs["model"] == m)]["delta"]
            if d.empty:
                continue
            x0 = i - 0.3 + width * (gi + 0.5)
            ax.plot(x0 + rng.uniform(-width / 4, width / 4, len(d)), d, "o", color=GROUP_COLOR[g], alpha=0.6,
                    markersize=6)
            sem = d.std() / np.sqrt(len(d)) if len(d) > 1 else 0
            ax.errorbar(x0, d.mean(), yerr=sem, fmt="_", color=INK, markersize=14, elinewidth=1.5, capsize=0)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
    style_axes(ax, "ΔR² (fin − début)")
    ax.set_title("Changement de R² avec l'apprentissage", loc="left", color=INK)
    ax.legend(handles=legend_handles(groups), frameon=False, fontsize=8)
    fig.text(0.01, -0.03, "1 point = 1 champ ; trait noir = moyenne ± erreur-type entre champs", fontsize=8,
             color=MUTED)
    save(fig, out_dir, "4_delta_apprentissage.png")


def fig_k_curve(k_curve, out_dir):
    if k_curve is None:
        print("Figure 5 sautée : pas de rf_k_curve")
        return
    kc = (k_curve.groupby(["session", "group", "phase", "k"])["fraction_of_r2_all"].mean().reset_index()
                 .dropna(subset=["fraction_of_r2_all"]))
    if kc.empty:
        print("Figure 5 sautée : R² (tous neurones) ≤ 0 partout, fraction non définie")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for (s, g, p), sub in kc.groupby(["session", "group", "phase"]):
        sub = sub.sort_values("k")
        ax.plot(sub["k"], sub["fraction_of_r2_all"], PHASE_LINE[p], color=GROUP_COLOR[g], linewidth=2, alpha=0.8)
    ax.axhline(0.9, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("90 %", (kc["k"].min(), 0.9), xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUTED)
    log_axis(ax)
    style_axes(ax, "Fraction du R² obtenu avec tous les neurones", "k neurones les plus importants (échelle log)")
    ax.set_title("Forêt : combien de neurones portent l'information ?", loc="left", color=INK)
    from matplotlib.lines import Line2D
    handles = legend_handles(sorted(kc["group"].unique())) + [
        Line2D([], [], color=MUTED, linestyle=PHASE_LINE[p], linewidth=2, label=p) for p in sorted(kc["phase"].unique())]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, "1 ligne = 1 session (moyenne des tirages)", fontsize=8, color=MUTED)
    save(fig, out_dir, "5_rf_courbe_k.png")


def fig_k90(k90, out_dir):
    if k90 is None:
        print("Figure 6 sautée : pas de rf_k90")
        return
    per_session = (k90.groupby(["session", "group", "mouse", "spot", "day", "phase", "field"], dropna=False)["k90"]
                      .mean().reset_index().assign(model="rf"))
    pairs = paired_fields(per_session, "k90").dropna(subset=["early", "late"])
    if pairs.empty:
        print("Figure 6 sautée : aucune paire début/fin avec un k90 défini")
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    _paired_panel(ax, pairs, "Forêt : neurones pour 90 % du R²", "k90 (neurones)")
    save(fig, out_dir, "6_rf_k90.png")


def fig_concentration(importance, out_dir):
    if importance is None:
        print("Figure 7 sautée : pas de rf_importance")
        return
    curves = []
    for (s, g, p, t), sub in importance.groupby(["session", "group", "phase", "tirage"]):
        imp = np.sort(np.clip(sub["importance"].to_numpy(), 0, None))[::-1]
        if imp.sum() <= 0:
            continue
        curves.append(pd.DataFrame({"session": s, "group": g, "phase": p, "n": np.arange(1, len(imp) + 1),
                                    "share": np.cumsum(imp) / imp.sum()}))
    if not curves:
        print("Figure 7 sautée : aucune importance positive")
        return
    cc = pd.concat(curves).groupby(["session", "group", "phase", "n"])["share"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    for (s, g, p), sub in cc.groupby(["session", "group", "phase"]):
        ax.plot(sub["n"], sub["share"], PHASE_LINE[p], color=GROUP_COLOR[g], linewidth=2, alpha=0.8)
    log_axis(ax)
    ax.set_ylim(0, 1.02)
    style_axes(ax, "Part cumulée de l'importance", "n neurones les plus importants (échelle log)")
    ax.set_title("Forêt : concentration de l'information", loc="left", color=INK)
    from matplotlib.lines import Line2D
    handles = legend_handles(sorted(cc["group"].unique())) + [
        Line2D([], [], color=MUTED, linestyle=PHASE_LINE[p], linewidth=2, label=p) for p in sorted(cc["phase"].unique())]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, "Importances négatives ramenées à 0 ; courbe plus à gauche = information plus concentrée",
             fontsize=8, color=MUTED)
    save(fig, out_dir, "7_rf_concentration.png")


# ----------------------------------------------------------------------------------------------- main
def main(args):
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    data = load_results(args.source, args.suffix, results_dir)
    out_dir = Path(args.out) if args.out else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})

    summary = session_summary(data["scores"])
    summary.to_csv(out_dir / "resume_sessions.csv", index=False)
    print("Saved:", out_dir / "resume_sessions.csv")
    if (summary["group"] == "Groupe ?").any():
        print("NB : groupe ctrl/ko absent de certains noms de session -> affichés en gris « Groupe ? »")

    fig_models(summary, out_dir)
    fig_gain_vs_ridge(summary, out_dir)
    fig_learning(summary, out_dir)
    fig_k_curve(data["k_curve"], out_dir)
    fig_k90(data["k90"], out_dir)
    fig_concentration(data["importance"], out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["auto", "final", "local"], default="auto")
    p.add_argument("--suffix", default="", help="ex. _test pour les fichiers de test (source local)")
    p.add_argument("--out", help="dossier de sortie (défaut : <results-dir>/figures)")
    p.add_argument("--results-dir", help="dossier des résultats (défaut : results/objectif1)")
    main(p.parse_args())
