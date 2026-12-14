"""Figures de comparaison pour l'Objectif 1, à partir des sorties de run_experiments / rf_analysis / cluster.merge.

Figures (results/objectif1/figures/) — chacune répond à une question de la proposition :
  1_modeles.png              Quel modèle décode le mieux ? R² et corrélation par modèle (1 point = 1 session)
  2_gain_vs_ridge.png        Gain des modèles non linéaires : R² modèle vs R² Ridge, session par session
  3_apprentissage_r2.png     Le R² augmente-t-il entre début (J1-J4) et fin (J13/J14) ? Ctrl vs KO
  4_delta_apprentissage.png  Changement de R² (fin − début) par champ, par groupe et par modèle
  5_rf_courbe_k.png          Forêt : fraction du R² atteinte avec les k neurones les plus importants
  6_rf_k90.png               Forêt : nombre de neurones pour 90 % du R², début vs fin, Ctrl vs KO
  7_rf_concentration.png     Forêt : part cumulée de l'importance portée par les n premiers neurones
  8_hasard.png               Ridge vs hasard (levier décalé circulairement), session par session
  9_appuis_modeles.png       Comme 1, mais R² / corrélation calculés seulement autour des appuis (−1 s, +2 s)
 10_appuis_apprentissage.png Comme 3, autour des appuis
 11_ridge_profil.png         Ridge : part des |poids| par décalage (l'activité précède-t-elle le levier ?)
 12_ridge_avant_apres.png    Ridge : indice avant − après, début vs fin, Ctrl vs KO
 13_traces_exemple.png       Levier réel et prédit (tirage 1), un champ Ctrl, début et fin, chaque modèle
+ resume_sessions.csv        moyenne / écart-type sur les tirages, par session et par modèle
+ stats_objectif1.csv        tests (Wilcoxon apparié, Mann-Whitney) : début vs fin, Ctrl vs KO, modèle vs Ridge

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Police Arial et texte réel dans les PDF/SVG (appliqué dès l'import du module)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

try:
    from .cluster.common import RESULTS_DIR, parse_session
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.objectif1.cluster.common import RESULTS_DIR, parse_session

MODEL_ORDER = ["ridge", "svr", "rf", "mlp"]
MODEL_LABEL = {"ridge": "Ridge", "svr": "SVR", "rf": "Forest", "mlp": "MLP"}
# Couleur = groupe (identité fixe, jamais réattribuée). Palette de référence validée, 3 premières places.
GROUP_COLOR = {"Ctrl": "#7a7a7a", "KO": "#17acad", "Group ?": "#b07cc6"}
PHASE_MARKER = {"Early": "o", "Late": "s", "Other": "^"}
PHASE_LINE = {"Early": "--", "Late": "-", "Other": ":"}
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
             "importance": _read([final / "rf_importance.csv"]),
             "weights": _read([final / "ridge_weight_profile.csv"])}
    else:
        r, s = results_dir, suffix
        names = [f"scores{s}.csv", f"scores_rf_analysis{s}.csv"] + [f"scores_{m}{s}.csv" for m in MODEL_ORDER]
        d = {"scores": _read([r / n for n in names]),
             "k_curve": _read([r / f"rf_k_curve{s}.csv"]),
             "k90": _read([r / f"rf_k90{s}.csv"]),
             "importance": _read([r / f"rf_importance{s}.csv"]),
             "weights": None}
    if d["scores"] is None:
        raise SystemExit(f"Aucun fichier de scores trouvé (source={source}, suffix='{suffix}')")
    # Un même (session, modèle, tirage) peut venir de deux fichiers (ex. rf et rf_analysis) : même graine, on garde 1
    d["scores"] = d["scores"].drop_duplicates(["session", "model", "tirage"], keep="last")
    # Le hasard (ridge_chance) n'est pas un modèle : on le met à part
    chance = d["scores"]["model"] == "ridge_chance"
    d["chance"] = d["scores"][chance] if chance.any() else None
    d["scores"] = d["scores"][~chance]
    for key, df in d.items():
        if df is not None:
            d[key] = add_meta(df)
    print(f"source={source}: {d['scores']['session'].nunique()} sessions, models={sorted(d['scores']['model'].unique())}")
    return d


def _group_label(g):
    g = str(g).lower() if isinstance(g, str) and g else ""
    if "ctrl" in g or "control" in g:
        return "Ctrl"
    if "ko" in g:
        return "KO"
    return "Group ?"


def add_meta(df):
    """Ajoute groupe / souris / champ / jour / phase / champ_id à partir du nom de session."""
    df = df.drop(columns=[c for c in ["group", "mouse", "spot", "day"] if c in df.columns])
    meta = pd.DataFrame([parse_session(s) for s in df["session"]], index=df.index)
    df = pd.concat([df, meta], axis=1)
    df["group"] = df["group"].map(_group_label)
    day = pd.to_numeric(df["day"], errors="coerce")
    df["day"] = day
    df["phase"] = np.where(day <= 4, "Early", np.where(day >= 12, "Late", "Other"))   # début : J1, J2 (J4 pour KO 1447 champ 2) ; fin : J13, J14
    df["field"] = df["group"] + " · souris " + df["mouse"].astype(str) + " · champ " + df["spot"].astype(str)
    return df


def session_summary(scores):
    keys = ["session", "group", "mouse", "spot", "day", "phase", "field", "model"]
    agg = dict(r2=("r2", "mean"), r2_sd=("r2", "std"),
               correlation=("correlation", "mean"), correlation_sd=("correlation", "std"),
               n_tirages=("tirage", "nunique"))
    for c in ("r2_press", "correlation_press"):
        if c in scores.columns:
            agg[c], agg[f"{c}_sd"] = (c, "mean"), (c, "std")
    return scores.groupby(keys, dropna=False).agg(**agg).reset_index()


def paired_fields(summary, value):
    """Une ligne par (champ, modèle, paire de jours) : valeur début, valeur fin. J1↔J13 et J2↔J14 ; sinon la seule paire du champ (ex. J4↔J14 pour KO 1447 champ 2)."""
    rows = []
    for (field, model), g in summary.groupby(["field", "model"]):
        early, late = g[g["phase"] == "Early"], g[g["phase"] == "Late"]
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
    # Enregistre la figure dans out_dir ET la laisse ouverte : elle s'affiche dans Spyder / une fenêtre au plt.show() final de main()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / name, dpi=200, bbox_inches="tight")
    try:                                     # nom du fichier dans la barre de titre de la fenêtre (pas sur la figure)
        fig.canvas.manager.set_window_title(name)
    except Exception:
        pass
    print("Figure:", name)


def models_in(df):
    present = set(df["model"])
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


# ----------------------------------------------------------------------------------------------- figures
def stars(p):
    """* p < 0,05 ; ** p < 0,01 ; *** p < 0,005 ; ns sinon."""
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.005 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def _wilcoxon(d, alternative="two-sided"):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 5 or not np.any(d != 0):
        return np.nan
    return wilcoxon(d, alternative=alternative).pvalue


def holm(pvals):
    """Correction de Holm sur plusieurs tests (un par modèle). Les NaN sont conservés."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    run = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok])]):
        run = max(run, (len(ok) - rank) * p[i])
        out[i] = min(1.0, run)
    return out


def pooled_chance_stars(pairs_by_panel, alternative="greater"):
    """Une étoile par panneau : Wilcoxon apparié sur TOUTES les sessions (les groupes et les phases sont mélangés),
    corrigé par Holm sur l'ensemble des panneaux d'une rangée (un par modèle)."""
    keys = list(pairs_by_panel)
    p = [_wilcoxon(pairs_by_panel[k]["late"] - pairs_by_panel[k]["early"], alternative) for k in keys]
    return {k: stars(a) for k, a in zip(keys, holm(p))}


def stars_vs_chance(summary, chance, metric, models):
    """Modèle > hasard : Wilcoxon apparié unilatéral sur les sessions (valeur du modèle - médiane du hasard de la session).
    Le hasard (levier décalé) n'existe que pour Ridge : on l'applique comme référence commune à tous les modèles."""
    out = {}
    if chance is None or metric not in chance.columns:
        return out
    ref = chance.groupby("session")[metric].median()
    for m in models:
        v = summary[summary["model"] == m].set_index("session")[metric]
        out[m] = stars(_wilcoxon((v - ref.reindex(v.index)).dropna(), "greater"))
    return out


def counts_vs_chance(summary, chance, metric, models):
    """Par modèle, nombre de sessions dont la valeur dépasse tous les décalages du hasard (p empirique < 0,05 avec 20 décalages)."""
    out = {}
    if chance is None or metric not in chance.columns:
        return out
    ch = {s: g[metric].to_numpy() for s, g in chance.groupby("session")}
    for m in models:
        v = summary[summary["model"] == m].set_index("session")[metric].dropna()
        k = sum(((1 + np.sum(ch[s] >= r)) / (len(ch[s]) + 1)) < 0.05 for s, r in v.items() if s in ch)
        out[m] = f"{k}/{len(v)}"
    return out


def stars_vs_ridge(summary, metric, models):
    """Modèle différent de Ridge : Wilcoxon apparié bilatéral sur les sessions."""
    out = {}
    wide = summary.pivot_table(index="session", columns="model", values=metric)
    if "ridge" not in wide:
        return out
    for m in models:
        if m != "ridge" and m in wide:
            out[m] = stars(_wilcoxon((wide[m] - wide["ridge"]).dropna()))
    return out


def _models_panel(ax, summary, metric, label, models, chance, star_map, rng, count_map=None):
    """Un point par session et par modèle, à gauche ; distribution du hasard (violon gris) à droite de chaque modèle."""
    c = chance[metric].dropna().to_numpy() if chance is not None and metric in chance.columns else np.array([])
    for i, m in enumerate(models):
        if len(c) > 1:
            vp = ax.violinplot(c, positions=[i + 0.3], widths=0.3, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor("#bdbcb7")
                body.set_edgecolor(MUTED)
                body.set_alpha(0.8)
        g = summary[summary["model"] == m]
        x = i - 0.15 + rng.uniform(-0.1, 0.1, len(g))
        for xi, (_, row) in zip(x, g.iterrows()):
            ax.errorbar(xi, row[metric], yerr=row[f"{metric}_sd"] if row["n_tirages"] > 1 else None,
                        fmt=PHASE_MARKER[row["phase"]], color=GROUP_COLOR[row["group"]], markersize=8,
                        elinewidth=0.8, ecolor=GROUP_COLOR[row["group"]] + "55", capsize=0,
                        markeredgecolor="white", markeredgewidth=1.5)
        ax.hlines(g[metric].median(), i - 0.33, i + 0.03, color=INK, linewidth=2)
    if len(c) > 1:
        ax.annotate("chance", (0.3, np.nanmax(c)), xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=7, color=MUTED)
    if metric.startswith("r2"):
        ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + (0.2 if count_map else 0.12) * (ymax - ymin))          # place pour les étoiles
    for i, m in enumerate(models):
        if star_map.get(m):
            ax.text(i, 0.985, star_map[m], transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=14 if star_map[m] != "ns" else 9, color=INK if star_map[m] != "ns" else MUTED)
    for i, m in enumerate(models):
        if count_map and count_map.get(m):
            ax.text(i, 0.90, count_map[m], transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8, color=MUTED)
    ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
    ax.set_xlim(-0.6, len(models) - 0.4)
    style_axes(ax, label)


def fig_models(summary, out_dir, chance=None, suffix="", name="1_modeles.png",
               title="Decoding performance by model"):
    if f"r2{suffix}" not in summary.columns or summary[f"r2{suffix}"].isna().all():
        print(f"Figure {name} skipped: no r2{suffix}")
        return
    models = models_in(summary)
    fig, axes = plt.subplots(1, 2, figsize=(4 + 1.8 * len(models), 4.4))
    rng = np.random.default_rng(0)
    for ax, (metric, label) in zip(axes, [(f"r2{suffix}", "R² (out of fold)"),
                                          (f"correlation{suffix}", "Correlation predicted / actual")]):
        _models_panel(ax, summary, metric, label, models, chance,
                      stars_vs_chance(summary, chance, metric, models), rng,
                      count_map=counts_vs_chance(summary, chance, metric, models))
    axes[0].set_title(title, loc="left", color=INK)
    axes[1].legend(handles=legend_handles(sorted(summary["group"].unique()), sorted(summary["phase"].unique())),
                   frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.01, -0.06, "1 point = 1 session (mean over draws), bar = SD across draws, black line = median. "
             "Grey violin = chance (Ridge, shifted lever, all sessions), shared by all models.\n"
             "Stars = model > chance (one-sided paired Wilcoxon across sessions): * p < 0.05, ** p < 0.01, "
             "*** p < 0.005, ns = not significant.\nSmall number = sessions above all 20 chance shifts (empirical p < 0.05).", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_gain_vs_ridge(summary, out_dir, chance=None, suffix="", name="2_gain_vs_ridge.png",
                      title="Performance by model; star = different from Ridge"):
    from matplotlib.gridspec import GridSpec
    if f"r2{suffix}" not in summary.columns or summary[f"r2{suffix}"].isna().all():
        print(f"Figure {name} skipped: no r2{suffix}")
        return
    models = models_in(summary)
    others = [m for m in models if m != "ridge"]
    if "ridge" not in set(summary["model"]) or not others:
        print("Figure 2 skipped: needs Ridge and at least one other model")
        return
    n = len(others)
    fig = plt.figure(figsize=(max(9, 4.2 * n), 9.2))
    gs = GridSpec(2, 2 * n, figure=fig, hspace=0.45, wspace=0.9)
    rng = np.random.default_rng(0)
    # Ligne 1 : comme la figure 1 (étoiles = différent de Ridge)
    top = [fig.add_subplot(gs[0, :n]), fig.add_subplot(gs[0, n:])]
    for ax, (metric, label) in zip(top, [(f"r2{suffix}", "R² around presses" if suffix else "R² (out of fold)"), (f"correlation{suffix}", "Correlation predicted / actual")]):
        _models_panel(ax, summary, metric, label, models, None, stars_vs_ridge(summary, metric, models), rng)
    top[0].set_title(title, loc="left", color=INK)
    top[1].legend(handles=legend_handles(sorted(summary["group"].unique()), sorted(summary["phase"].unique())),
                  frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    # Ligne 2 : chaque modèle contre Ridge, session par session
    wide = summary.pivot_table(index=["session", "group", "phase"], columns="model", values=f"r2{suffix}").reset_index()
    lo = np.nanmin(wide[["ridge"] + others].to_numpy())
    hi = np.nanmax(wide[["ridge"] + others].to_numpy())
    pad = 0.05 * (hi - lo or 1)
    star_r2 = stars_vs_ridge(summary, f"r2{suffix}", others)
    for j, m in enumerate(others):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        sub = wide.dropna(subset=["ridge", m])
        for _, row in sub.iterrows():
            ax.plot(row["ridge"], row[m], PHASE_MARKER[row["phase"]], color=GROUP_COLOR[row["group"]],
                    markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, linewidth=1, linestyle="--")
        n_above = int((sub[m] > sub["ridge"]).sum())
        ax.set_title(f"{MODEL_LABEL.get(m, m)} > Ridge : {n_above}/{len(sub)}  {star_r2.get(m, '')}",
                     loc="left", color=INK, fontsize=10)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        style_axes(ax, f"R² {MODEL_LABEL.get(m, m)}" + (" (presses)" if suffix else ""), "R² Ridge" + (" (presses)" if suffix else ""))
    fig.text(0.01, 0.02, "Bottom row: above the diagonal, the model beats Ridge on that session. "
             "Stars = different from Ridge (two-sided paired Wilcoxon across sessions): * p < 0.05, ** p < 0.01, "
             "*** p < 0.005, ns = not significant.",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def _paired_panel(ax, pairs, title, ylabel, legend=True, alternative="greater", xlabels=None, unit="fields", markers=("o", "s"), line_alpha=0.45, point_alpha=0.6,
                  phase_markers=False, mean_marker=None, pooled_star=None):
    """Gauche → droite : une ligne fine par champ (ou session), une ligne épaisse = moyenne du groupe.
    Étoiles à droite = test de Wilcoxon apparié sur (droite - gauche), unilatéral selon `alternative` :
    "greater" = la droite (fin) est plus grande ; "less" = elle est plus petite.
    * p < 0,05, ** p < 0,01, *** p < 0,005, ns = non significatif."""
    for g, sub in pairs.groupby("group"):
        c = GROUP_COLOR[g]
        for _, row in sub.iterrows():
            ax.plot([0, 1], [row["early"], row["late"]], color=c, linewidth=1, alpha=line_alpha, zorder=1)
            # phase_markers : le marqueur suit la phase de la session (cercle = Early, carré = Late), aux deux bouts
            mk = (PHASE_MARKER.get(row["phase"], "o"),) * 2 if phase_markers and "phase" in row else markers
            ax.plot(0, row["early"], mk[0], color=c, alpha=point_alpha, markersize=5, zorder=1)
            ax.plot(1, row["late"], mk[1], color=c, alpha=point_alpha, markersize=5, zorder=1)
        if pooled_star is None:
            ax.plot([0, 1], [sub["early"].mean(), sub["late"].mean()], color=c, linewidth=3, marker=mean_marker or markers[0],
                    markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=f"{g} (n={len(sub)} {unit})", zorder=10)
            ax.plot(1, sub["late"].mean(), mean_marker or markers[1], color=c, markersize=10, markeredgecolor="white", markeredgewidth=1.5, zorder=11)
        else:       # on garde les lignes des sessions en couleur (une entrée de légende par groupe), sans moyenne par groupe
            ax.plot([], [], color=c, linewidth=1.5, label=f"{g} {unit} (n={len(sub)})")
        st = stars(_wilcoxon(sub["late"] - sub["early"], alternative)) if pooled_star is None else ""
        if st:
            ax.text(1.07, sub["late"].mean(), st, color=c, ha="left", va="center", zorder=12,
                    fontsize=14 if st != "ns" else 9)
    if pooled_star is not None:       # test unique sur toutes les sessions : barre noire = moyenne de toutes les sessions
        ax.plot([0, 1], [pairs["early"].mean(), pairs["late"].mean()], color=INK, linewidth=3, marker="^", markersize=11,
                markeredgecolor="white", markeredgewidth=1.5, zorder=13, label=f"Mean of all {unit} (n={len(pairs)})")
        if pooled_star:
            ax.annotate(pooled_star, (1.07, pairs["late"].mean()), color=INK, ha="left", va="center", zorder=12,
                        fontsize=14 if pooled_star != "ns" else 9)
    ax.set_xticks([0, 1], xlabels or ["Early\n(D1-D4)", "Late\n(D13/D14)"])
    ax.set_xlim(-0.3, 1.45)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    style_axes(ax, ylabel)
    if legend:
        ax.legend(frameon=False, fontsize=8)


def fig_learning(summary, out_dir, value="r2", name="3_apprentissage_r2.png", delta_name="4_delta_apprentissage.png",
                 title="Decoding over learning"):
    if value not in summary.columns:
        print(f"Figure {name} skipped: no {value}")
        return
    pairs = paired_fields(summary, value).dropna(subset=["early", "late"])
    if pairs.empty:
        print(f"Figure {name} skipped: no early/late pair (same field, D1↔D13 or D2↔D14)")
        return
    models = models_in(pairs)
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.8), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        first = m == models[0]
        _paired_panel(ax, pairs[pairs["model"] == m], MODEL_LABEL.get(m, m),
                      ("R² around presses" if value == "r2_press" else "R² (out of fold)") if first else None,
                      legend=first)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.03, "Stars = late > early, one-sided paired Wilcoxon across fields of each group: "
             "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant", fontsize=8, color=MUTED)
    save(fig, out_dir, name)
    if not delta_name:
        return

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
    style_axes(ax, "ΔR² (late − early)")
    ax.set_title("Change in R² over learning", loc="left", color=INK)
    ax.legend(handles=legend_handles(groups), frameon=False, fontsize=8)
    fig.text(0.01, -0.03, "1 point = 1 field; black bar = mean ± SEM across fields", fontsize=8,
             color=MUTED)
    save(fig, out_dir, "4_delta_apprentissage.png")


def fig_k_curve(k_curve, out_dir):
    if k_curve is None:
        print("Figure 5 skipped: no rf_k_curve")
        return
    kc = (k_curve.groupby(["session", "group", "phase", "k"])["fraction_of_r2_all"].mean().reset_index()
                 .dropna(subset=["fraction_of_r2_all"]))
    if kc.empty:
        print("Figure 5 skipped: R² (all neurons) <= 0 everywhere, fraction undefined")
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for (s, g, p), sub in kc.groupby(["session", "group", "phase"]):
        sub = sub.sort_values("k")
        ax.plot(sub["k"], sub["fraction_of_r2_all"], PHASE_LINE[p], color=GROUP_COLOR[g], linewidth=2, alpha=0.8)
    ax.axhline(0.9, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate("90 %", (kc["k"].min(), 0.9), xytext=(0, 3), textcoords="offset points", fontsize=8, color=MUTED)
    log_axis(ax)
    style_axes(ax, "Fraction of R² obtained with all neurons", "k most important neurons (log scale)")
    ax.set_title("Forest: how many neurons carry the information?", loc="left", color=INK)
    from matplotlib.lines import Line2D
    handles = legend_handles(sorted(kc["group"].unique())) + [
        Line2D([], [], color=MUTED, linestyle=PHASE_LINE[p], linewidth=2, label=p) for p in sorted(kc["phase"].unique())]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, "1 line = 1 session (mean over draws)", fontsize=8, color=MUTED)
    save(fig, out_dir, "5_rf_courbe_k.png")


def fig_k90(k90, out_dir):
    if k90 is None:
        print("Figure 6 skipped: no rf_k90")
        return
    per_session = (k90.groupby(["session", "group", "mouse", "spot", "day", "phase", "field"], dropna=False)["k90"]
                      .mean().reset_index().assign(model="rf"))
    pairs = paired_fields(per_session, "k90").dropna(subset=["early", "late"])
    if pairs.empty:
        print("Figure 6 skipped: no early/late pair with a defined k90")
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    _paired_panel(ax, pairs, "Forest: neurons for 90% of R²", "k90 (neurons)", alternative="less")
    fig.text(0.01, -0.03, "Stars = late < early (decrease), one-sided paired Wilcoxon across fields:\n"
             "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, "6_rf_k90.png")


def _all_ctrl_ko(pairs, out_dir, name, title, ylabel, alternative, note, n_drawn=None):
    """Trois panneaux : tous les champs ensemble (un seul test, ligne noire = moyenne), puis Ctrl seul, puis KO seul."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2), sharey=True)
    st = stars(_wilcoxon(pairs["late"] - pairs["early"], alternative))
    _paired_panel(axes[0], pairs, f"All fields (n={len(pairs)})", ylabel, legend=True, alternative=alternative,
                  unit="fields", pooled_star=st)
    for ax, g in zip(axes[1:], ["Ctrl", "KO"]):
        sub = pairs[pairs["group"] == g]
        if sub.empty:
            ax.set_axis_off()
            continue
        _paired_panel(ax, sub, f"{g} (n={len(sub)} fields)", None, legend=False, alternative=alternative, unit="fields")
    if n_drawn is not None:
        for ax in axes:
            ax.axhline(n_drawn, color=MUTED, linewidth=1, linestyle=":")
        axes[0].set_ylim(0, n_drawn * 1.08)
    fig.suptitle(title, x=0.01, y=1.03, ha="left", color=INK)
    fig.text(0.01, -0.02, note, fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_learning_all(summary, out_dir, value="r2", name="3b_apprentissage_toutes_sessions.png",
                     title="Decoding over learning, all fields together"):
    """Début vs fin sans distinguer Ctrl et KO : un seul test par modèle sur tous les champs (Holm sur les modèles)."""
    if value not in summary.columns:
        return
    pairs = paired_fields(summary, value).dropna(subset=["early", "late"])
    if pairs.empty:
        print(f"Figure {name} skipped: no early/late pair")
        return
    models = models_in(pairs)
    pb = {m: pairs[pairs["model"] == m] for m in models}
    st = pooled_chance_stars(pb)
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.9), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        first = m == models[0]
        _paired_panel(ax, pb[m], MODEL_LABEL.get(m, m),
                      ("R² around presses" if value == "r2_press" else "R² (out of fold)") if first else None,
                      legend=first, unit="fields", pooled_star=st[m])
    fig.suptitle(title, x=0.01, y=1.03, ha="left", color=INK)
    fig.text(0.01, -0.03, "1 line = 1 field imaged early and late. Black line = mean of all fields. Black star = late > early, "
             "one-sided paired Wilcoxon across all fields (Ctrl and KO together), Holm corrected over the models:\n"
             "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant. Ctrl and KO separately are in the previous figure.",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_k90_all(k90, out_dir):
    """Nombre de neurones pour 90 % du R² (forêt), début vs fin : tous les champs, puis Ctrl, puis KO."""
    if k90 is None:
        return
    per_session = (k90.groupby(["session", "group", "mouse", "spot", "day", "phase", "field"], dropna=False)["k90"]
                      .mean().reset_index().assign(model="rf"))
    pairs = paired_fields(per_session, "k90").dropna(subset=["early", "late"])
    if pairs.empty:
        print("Figure 6b skipped: no early/late pair with a defined k90")
        return
    _all_ctrl_ko(pairs, out_dir, "6b_rf_k90_all_ctrl_ko.png", "Forest: neurons needed for 90% of R², early vs late",
                 "k90 (neurons)", "less",
                 "1 line = 1 field. Left = all fields together (black line = mean, black star = one test across all fields), then Ctrl and KO alone.\n"
                 "Stars = late < early (fewer neurons needed), one-sided paired Wilcoxon: * p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant.")


def fig_concentration(importance, out_dir):
    if importance is None:
        print("Figure 7 skipped: no rf_importance")
        return
    curves = []
    for (s, g, p, t), sub in importance.groupby(["session", "group", "phase", "tirage"]):
        imp = np.sort(np.clip(sub["importance"].to_numpy(), 0, None))[::-1]
        if imp.sum() <= 0:
            continue
        curves.append(pd.DataFrame({"session": s, "group": g, "phase": p, "n": np.arange(1, len(imp) + 1),
                                    "share": np.cumsum(imp) / imp.sum()}))
    if not curves:
        print("Figure 7 skipped: no positive importance")
        return
    cc = pd.concat(curves).groupby(["session", "group", "phase", "n"])["share"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    for (s, g, p), sub in cc.groupby(["session", "group", "phase"]):
        ax.plot(sub["n"], sub["share"], PHASE_LINE[p], color=GROUP_COLOR[g], linewidth=2, alpha=0.8)
    log_axis(ax)
    ax.set_ylim(0, 1.02)
    style_axes(ax, "Cumulative share of importance", "n most important neurons (log scale)")
    ax.set_title("Forest: concentration of information", loc="left", color=INK)
    from matplotlib.lines import Line2D
    handles = legend_handles(sorted(cc["group"].unique())) + [
        Line2D([], [], color=MUTED, linestyle=PHASE_LINE[p], linewidth=2, label=p) for p in sorted(cc["phase"].unique())]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.03, "Negative importances set to 0; curve further left = more concentrated information",
             fontsize=8, color=MUTED)
    save(fig, out_dir, "7_rf_concentration.png")


def fig_chance(summary, chance, out_dir):
    if chance is None:
        print("Figure 8 skipped: no ridge_chance")
        return
    real = summary[summary["model"] == "ridge"].set_index("session")
    if real.empty:
        print("Figure 8 skipped: no Ridge")
        return
    sessions = real.sort_values(["group", "r2"]).index.tolist()
    fig, ax = plt.subplots(figsize=(max(6, 0.32 * len(sessions) + 2), 4))
    n_sig = n_above = 0
    for i, s in enumerate(sessions):
        c = chance[chance["session"] == s]["r2"].to_numpy()
        row = real.loc[s]
        if len(c):
            ax.plot(np.full(len(c), i), c, "_", color=MUTED, markersize=8, alpha=0.6)
            p = (1 + np.sum(c >= row["r2"])) / (len(c) + 1)
            n_sig += p < 0.05
            n_above += bool(np.all(c < row["r2"]))
        ax.plot(i, row["r2"], PHASE_MARKER[row["phase"]], color=GROUP_COLOR[row["group"]], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    ax.set_xticks(range(len(sessions)), [s.replace("1a_ko_", "ko_").replace("_Spot_", "_S") for s in sessions],
                  rotation=90, fontsize=7)
    style_axes(ax, "Ridge R² (out of fold)")
    n_shift = int(chance.groupby("session")["r2"].size().min())
    head = (f"{n_sig}/{len(sessions)} sessions above chance (p < 0.05)" if n_shift >= 19 else
            f"{n_above}/{len(sessions)} sessions above all shifts ({n_shift} shifts: too few for p < 0.05)")
    fig.suptitle(f"Ridge vs chance: {head}", x=0.01, ha="left", color=INK)
    ax.set_title("Grey dashes = R² with the circularly shifted lever (1 per shift); "
                 "empirical p = (1 + number of shifts >= actual) / (n + 1)", loc="left", fontsize=8, color=MUTED)
    ax.legend(handles=legend_handles(sorted(real["group"].unique()), sorted(real["phase"].unique())),
              frameon=False, fontsize=8, loc="upper left")
    save(fig, out_dir, "8_hasard.png")


def fig_chance_paired(summary, chance, out_dir):
    """Comme la figure 3, mais gauche = hasard (levier décalé), droite = vraie prédiction (Ridge), 1 ligne par session."""
    if chance is None:
        print("Figure 8 skipped: no ridge_chance")
        return
    real = summary[summary["model"] == "ridge"]
    if real.empty:
        print("Figure 8 skipped: no Ridge")
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    panels = [("r2", "R² (out of fold)"), ("correlation", "Correlation predicted / actual")]
    pb = {}
    for metric, title in panels:
        ch = chance.groupby("session")[metric].mean()          # hasard d'une session = moyenne sur les décalages
        pairs = real[["session", "group", metric]].copy()
        pairs["early"] = pairs["session"].map(ch)
        pairs["late"] = pairs[metric]
        pb[metric] = pairs.dropna(subset=["early", "late"])
    st = pooled_chance_stars(pb)                               # Holm sur les deux mesures
    for ax, (metric, title) in zip(axes, panels):
        _paired_panel(ax, pb[metric], title, title, legend=(metric == "r2"), alternative="greater",
                      xlabels=["Chance\n(shifted lever)", "True prediction\n(Ridge)"], unit="sessions",
                      pooled_star=st[metric])
    cnt = counts_vs_chance(summary, chance, "r2", ["ridge"]).get("ridge", "")
    fig.suptitle(f"Ridge: true prediction vs chance ({cnt} sessions above chance, empirical p < 0.05)",
                 x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.03, "1 line = 1 session (chance = mean over circular shifts). Black star = prediction > chance, "
             "one-sided paired Wilcoxon\nacross all sessions, Holm corrected over the two measures: * p < 0.05, ** p < 0.01, "
             "*** p < 0.005, ns = not significant", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, "8_hasard.png")


def fig_chance_paired_models(summary, chance, out_dir, suffix="_press", name="8b_chance_vs_prediction.png", phase=None):
    """Comme la figure 8, pour tous les modèles ; R² et corrélation calculés autour des appuis (ou sur la session si suffix='')."""
    if chance is None or f"r2{suffix}" not in chance.columns or f"r2{suffix}" not in summary.columns:
        print(f"Figure {name} skipped: no chance values for r2{suffix}")
        return
    if phase is not None:                       # une seule phase (Early ou Late) : cercles pour Early, carrés pour Late
        summary = summary[summary["phase"] == phase]
        if summary.empty:
            print(f"Figure {name} skipped: no {phase} sessions")
            return
    markers = ("o", "o") if phase == "Early" else ("s", "s") if phase == "Late" else ("o", "s")
    models = models_in(summary)
    rows = [(f"r2{suffix}", "R² around presses" if suffix else "R² (out of fold)"),
            (f"correlation{suffix}", "Correlation predicted / actual")]
    fig, axes = plt.subplots(2, len(models), figsize=(3.7 * len(models), 7.6), squeeze=False, sharey="row")
    for r, (metric, label) in enumerate(rows):
        ch = chance.groupby("session")[metric].mean()          # hasard d'une session = moyenne sur les décalages
        cnt = counts_vs_chance(summary, chance, metric, models)
        pb = {}
        for m in models:
            pairs = summary[summary["model"] == m][["session", "group", "phase", metric]].copy()
            pairs["early"] = pairs["session"].map(ch)
            pairs["late"] = pairs[metric]
            pb[m] = pairs.dropna(subset=["early", "late"])
        st = pooled_chance_stars(pb)
        for ax, m in zip(axes[r], models):
            pairs = pb[m]
            _paired_panel(ax, pairs, f"{MODEL_LABEL.get(m, m)}  ({cnt.get(m, '')} sessions p < 0.05)" if r == 0
                          else MODEL_LABEL.get(m, m), label if m == models[0] else None,
                          legend=(r == 0 and m == models[0]), alternative="greater",
                          xlabels=["Chance", "Prediction"], unit="sessions", markers=markers,
                          line_alpha=0.12, point_alpha=0.25, phase_markers=(phase is None),
                          mean_marker="^" if phase is None else None, pooled_star=st[m])
    fig.subplots_adjust(hspace=0.45)
    ph = f" ({'early, D1-D4' if phase == 'Early' else 'late, D13/D14'} sessions only)" if phase else ""
    fig.suptitle(("True prediction vs chance, around presses (−1 s, +2 s)" if suffix else
                  "True prediction vs chance") + ph, x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.0, "1 line = 1 session. Left = chance (mean over circular shifts, Ridge, shared by all models), "
             + ("right = true prediction; pale circles = early sessions, pale squares = late sessions, triangles = group means" if not phase else "right = true prediction; " + ("circles = early sessions" if phase == "Early" else "squares = late sessions")) + ". Stars = prediction > chance, one-sided paired Wilcoxon across all sessions (black star, Holm corrected over the models; sessions are not independent, 4 mice per group): "
             "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant.\n"
             "Number in the title = sessions above all 20 chance shifts (empirical p < 0.05).",
             fontsize=8, color=MUTED, va="top", wrap=True)
    save(fig, out_dir, name)


def _precedence(weights):
    """Par (session, tirage) : part des |poids| avant (décalage < 0) moins après (> 0)."""
    w = weights.copy()
    w["side"] = np.sign(w["offset"])
    piv = w.pivot_table(index=["session", "tirage"], columns="side", values="abs_share", aggfunc="sum").fillna(0)
    out = (piv.get(-1, 0) - piv.get(1, 0)).rename("precedence").reset_index()
    return add_meta(out.groupby("session")["precedence"].mean().reset_index())


def ridge_lag_tests(weights, n_perm=20000, seed=0):
    """Test late > early de la part des |poids| Ridge à chaque décalage NÉGATIF (activité avant l'instant du levier).
    Unité = champ (paire début/fin). Permutation par inversion de signe des différences (fin − début) ; statistique =
    t apparié, p corrigé pour les décalages négatifs par le maximum de t (max T), unilatéral (fin > début).
    Exact si n <= 16 champs (2^n inversions), sinon n_perm tirages. Ajoute un test de la part totale avant (somme des
    décalages négatifs, Wilcoxon apparié unilatéral). Retourne {"adj": {groupe: {décalage: (p_corrigé, delta_moyen)}},
    "before": {groupe: p}, "rows": [lignes pour stats_objectif1.csv]}."""
    import itertools
    per = (weights.groupby(["session", "group", "mouse", "spot", "day", "phase", "field", "offset"])["abs_share"]
           .mean().reset_index())
    frames = []
    for off, d in per.groupby("offset"):
        pr = paired_fields(d.assign(model="ridge"), "abs_share").dropna(subset=["early", "late"])
        if not pr.empty:
            frames.append(pr.assign(offset=int(off)))
    if not frames:
        return None
    pr = pd.concat(frames)
    cnt = pr.groupby("field")["offset"].nunique()
    pr = pr[pr["field"].isin(cnt[cnt == pr["offset"].nunique()].index)]
    neg = sorted(o for o in pr["offset"].unique() if o < 0)
    rng = np.random.default_rng(seed)
    res = {"adj": {}, "before": {}, "rows": []}
    for g, pg in list(pr.groupby("group")) + [("Ctrl + KO", pr)]:
        piv = {v: pg.pivot_table(index="field", columns="offset", values=v)[neg] for v in ("delta", "early", "late")}
        X = piv["delta"].to_numpy(float)
        n, k = X.shape
        if n < 5:
            continue
        if n <= 16:
            S = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
        else:
            S = np.vstack([np.ones(n), rng.choice([-1.0, 1.0], size=(n_perm, n))])
        ss = (X ** 2).sum(0)

        def tstat(m):
            var = np.maximum((ss - n * m ** 2) / (n - 1), 1e-18)
            return m / np.sqrt(var / n)
        t_obs = tstat(X.mean(0))
        t_perm = tstat(S @ X / n)
        tmax = t_perm.max(1)
        adj = {}
        for j, off in enumerate(neg):
            p_adj = float(np.mean(tmax >= t_obs[j] - 1e-12))
            adj[off] = (p_adj, float(X[:, j].mean()))
            res["rows"].append({"question": "late > early weight at negative lag", "measure": f"Ridge |weight| share, lag {off * 200} ms",
                                "model": "ridge", "group": g, "n": n, "early_mean": float(piv["early"].iloc[:, j].mean()),
                                "late_mean": float(piv["late"].iloc[:, j].mean()), "delta_mean": float(X[:, j].mean()),
                                "test": "paired sign-flip permutation, max t over negative lags (one-sided)", "p": p_adj})
        res["adj"][g] = adj
        before_d = X.sum(1)
        p_before = _wilcoxon(before_d, "greater")
        res["before"][g] = p_before
        res["rows"].append({"question": "late > early weight before the movement", "measure": "Ridge |weight| share, sum of negative lags",
                            "model": "ridge", "group": g, "n": n, "early_mean": float(piv["early"].sum(1).mean()),
                            "late_mean": float(piv["late"].sum(1).mean()), "delta_mean": float(before_d.mean()),
                            "test": "paired Wilcoxon (one-sided)", "p": p_before})
    return res


def fig_ridge_profile(weights, out_dir):
    if weights is None:
        print("Figures 11-12 skipped: no ridge_weight_profile")
        return
    per_session = weights.groupby(["session", "group", "phase", "offset"])["abs_share"].mean().reset_index()
    groups = sorted(per_session["group"].unique())
    panels = ["Ctrl + KO"] + groups if len(groups) > 1 else groups   # tous d'abord, puis chaque groupe
    tests = ridge_lag_tests(weights)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8), squeeze=False, sharey=True)
    for ax, g in zip(axes[0], panels):
        pooled = g == "Ctrl + KO"
        col = INK if pooled else GROUP_COLOR[g]
        base = per_session if pooled else per_session[per_session["group"] == g]
        ytop = {}
        ax.axvspan(-700, -100, color=MUTED, alpha=0.08, linewidth=0)          # décalages négatifs testés
        for p in ["Early", "Late"]:
            sub = base[base["phase"] == p]
            if sub.empty:
                continue
            for _, ss in sub.groupby("session"):
                ax.plot(ss["offset"] * 200, ss["abs_share"], PHASE_LINE[p], color=col, linewidth=0.8, alpha=0.25)
            m = sub.groupby("offset")["abs_share"].agg(["mean", "sem"]).fillna(0)
            ax.errorbar(m.index * 200, m["mean"], yerr=m["sem"], fmt=PHASE_LINE[p], color=col,
                        linewidth=2.5, capsize=0, label=f"{p} (n={sub['session'].nunique()})")
            for off, v in (m["mean"] + m["sem"]).items():
                ytop[off] = max(ytop.get(off, -np.inf), v)
        if tests and g in tests["adj"]:
            for off, (p_adj, d) in tests["adj"][g].items():
                st = stars(p_adj)
                ax.annotate(st, (off * 200, ytop.get(off, 0)), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=14 if st != "ns" else 9,
                            color=col if st != "ns" else MUTED)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(g, loc="left", color=INK, fontsize=10)
        style_axes(ax, "Share of Ridge |weights|" if g == panels[0] else None, "Activity lag (ms)")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Ridge: when does activity inform about the lever?", x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.04, "Negative = activity BEFORE the predicted instant; positive = AFTER (GCaMP calcium lags the "
             "signal). Standardized variables; thin lines = sessions.\nStars at negative lags (shaded) = late > early, paired "
             "sign flip permutation test across fields, max t corrected for the 3 lags, one sided: "
             "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant.",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, "11_ridge_profil.png")

    prec = _precedence(weights).assign(model="ridge")
    pairs = paired_fields(prec, "precedence").dropna(subset=["early", "late"])
    if pairs.empty:
        print("Figure 12 skipped: no early/late pair")
        return
    fig, ax = plt.subplots(figsize=(4, 4))
    _paired_panel(ax, pairs, "Ridge: weight before − after", "Share of |weights| before − after")
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    fig.text(0.01, -0.03, "Stars = late > early (more weight before the movement), one-sided paired Wilcoxon\n"
             "across fields: * p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, "12_ridge_avant_apres.png")


def fig_traces(summary, results_dir, out_dir, seconds=60):
    """Levier réel vs prédit pour le champ Ctrl le mieux décodé par Ridge (début et fin), tirage 1."""
    raw = results_dir / "raw"
    ridge = summary[(summary["model"] == "ridge") & (summary["phase"].isin(["Early", "Late"]))]
    if ridge.empty or not raw.exists():
        print("Figure 13 skipped: no Ridge or no raw/ folder")
        return
    try:
        from .extra_metrics import load_presses
    except ImportError:                      # script lancé directement (pas avec python -m)
        from src.objectif1.extra_metrics import load_presses
    by_field = ridge.groupby(["field", "group"]).filter(lambda g: g["phase"].nunique() == 2)
    if by_field.empty:
        print("Figure 13 skipped: no field with both early and late")
        return
    prefer = by_field[by_field["group"] == "Ctrl"] if (by_field["group"] == "Ctrl").any() else by_field
    field = prefer.groupby("field")["r2"].mean().idxmax()
    sessions = prefer[prefer["field"] == field].sort_values("day")[["session", "phase", "group"]].values.tolist()
    models = [m for m in models_in(summary) if (raw / m / sessions[0][0] / "tirage_01_pred.npz").exists()
              or (m == "rf" and (raw / "rf_analysis" / sessions[0][0] / "tirage_01_pred.npz").exists())]
    if not models:
        print("Figure 13 skipped: no predictions (tirage_01_pred.npz)")
        return
    n = int(seconds * 5)
    fig, axes = plt.subplots(len(models), len(sessions), figsize=(6.5 * len(sessions), 2.0 * len(models) + 0.8),
                             squeeze=False, sharex="col")
    for j, (s, phase, g) in enumerate(sessions):
        presses = load_presses(s)
        for i, m in enumerate(models):
            ax = axes[i][j]
            f = raw / m / s / "tirage_01_pred.npz"
            if not f.exists():
                f = raw / "rf_analysis" / s / "tirage_01_pred.npz"
            if not f.exists():
                ax.set_axis_off()
                continue
            d = np.load(f)
            c, y, pr = d["centers"], d["y"], d["pred"]
            if i == 0:   # fenêtre de `seconds` s contenant le plus d'appuis (la même pour tous les modèles)
                starts = np.arange(c.min(), max(c.min() + 1, c.max() - n))
                counts = [np.sum((presses >= a) & (presses < a + n)) for a in starts] if presses is not None else [0]
                a0 = starts[int(np.argmax(counts))]
            sel = (c >= a0) & (c < a0 + n)
            t = (c[sel] - a0) / 5
            ax.plot(t, y[sel], color=INK, linewidth=1.2, label="Actual lever")
            ax.plot(t, pr[sel], color=GROUP_COLOR[g], linewidth=1.2, label="Prediction")
            if presses is not None:
                for p_ in presses[(presses >= a0) & (presses < a0 + n)]:
                    ax.axvline((p_ - a0) / 5, color=MUTED, linewidth=0.6, linestyle=":")
            r2 = summary[(summary["session"] == s) & (summary["model"] == m)]["r2"]
            label = f"{MODEL_LABEL.get(m, m)} · R² moyen {r2.iloc[0]:.2f}" if len(r2) else MODEL_LABEL.get(m, m)
            ax.set_title(f"{phase} · {s}\n{label}" if i == 0 else label, loc="left", fontsize=9, color=INK)
            style_axes(ax, "Position" if j == 0 else None)
        axes[-1][j].set_xlabel("Time (s)", color=INK)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.suptitle("Example of lever decoding", x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.02, "Out of fold predictions, draw 1; dotted lines = presses", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, out_dir, "13_traces_exemple.png")


def stats_table(summary, chance, weights, k90, out_dir):
    """Non parametric tests, unit = field (early/late pairs) or session. Small n: read with caution."""
    from scipy.stats import mannwhitneyu, wilcoxon

    def wil(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan

    rows = []

    def learning(df, value, label):
        pairs = paired_fields(df, value).dropna(subset=["early", "late"])
        for m, pm in pairs.groupby("model"):
            for g, pg in pm.groupby("group"):
                rows.append({"question": "late vs early (same field)", "measure": label, "model": m, "group": g,
                             "n": len(pg), "early_mean": pg["early"].mean(), "late_mean": pg["late"].mean(),
                             "delta_mean": pg["delta"].mean(), "test": "paired Wilcoxon", "p": wil(pg["delta"])})
            c, k = pm[pm["group"] == "Ctrl"]["delta"], pm[pm["group"] == "KO"]["delta"]
            if len(c) >= 3 and len(k) >= 3:
                rows.append({"question": "Δ(late − early) Ctrl vs KO", "measure": label, "model": m, "group": "Ctrl vs KO",
                             "n": f"{len(c)} vs {len(k)}", "delta_mean": c.mean() - k.mean(),
                             "test": "Mann-Whitney", "p": mannwhitneyu(c, k).pvalue})

    for value, label in [("r2", "R²"), ("correlation", "correlation"), ("r2_press", "R² around presses")]:
        if value in summary.columns:
            learning(summary, value, label)
    wide = summary.pivot_table(index="session", columns="model", values="r2")
    if "ridge" in wide:
        for m in [c for c in wide.columns if c != "ridge"]:
            d = (wide[m] - wide["ridge"]).dropna()
            rows.append({"question": "model − Ridge (same session)", "measure": "R²", "model": m, "group": "all",
                         "n": len(d), "delta_mean": d.mean(), "sessions_better": int((d > 0).sum()),
                         "test": "paired Wilcoxon", "p": wil(d)})
    if chance is not None and "ridge" in wide:
        ps = []
        for s, r in wide["ridge"].dropna().items():
            c = chance[chance["session"] == s]["r2"].to_numpy()
            if len(c):
                ps.append((1 + np.sum(c >= r)) / (len(c) + 1))
        rows.append({"question": "Ridge above chance", "measure": "R²", "model": "ridge", "group": "all",
                     "n": len(ps), "sessions_better": int(np.sum(np.array(ps) < 0.05)),
                     "test": "circular shift (empirical p < 0.05)", "p": np.nan})
    if k90 is not None:
        ks = (k90.groupby(["session", "group", "mouse", "spot", "day", "phase", "field"], dropna=False)["k90"].mean()
                 .reset_index().assign(model="rf"))
        learning(ks, "k90", "k90 (forest)")
    if weights is not None:
        learning(_precedence(weights).assign(model="ridge"), "precedence", "weight before − after (Ridge)")
        lt = ridge_lag_tests(weights)
        if lt:
            rows.extend(lt["rows"])
    if not rows:
        return
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "stats_objectif1.csv", index=False, float_format="%.4g")
    print("Saved:", out_dir / "stats_objectif1.csv")


# ----------------------------------------------------------------------------------------------- main
def main(args):
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    data = load_results(args.source, args.suffix, results_dir)
    out_dir = Path(args.out) if args.out else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11,
                         "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],   # Arial partout
                         "pdf.fonttype": 42, "ps.fonttype": 42,                      # PDF : texte réel (zones de texte), pas des contours
                         "svg.fonttype": "none"})

    summary = session_summary(data["scores"])
    summary.to_csv(out_dir / "resume_sessions.csv", index=False)
    print("Saved:", out_dir / "resume_sessions.csv")
    if (summary["group"] == "Group ?").any():
        print("NB: ctrl/ko group missing from some session names -> shown as 'Group ?'")

    chance = data["chance"]
    fig_models(summary, out_dir, chance)
    fig_gain_vs_ridge(summary, out_dir, chance)
    fig_learning(summary, out_dir)
    fig_learning_all(summary, out_dir)
    fig_k_curve(data["k_curve"], out_dir)
    fig_k90(data["k90"], out_dir)
    fig_k90_all(data["k90"], out_dir)
    fig_concentration(data["importance"], out_dir)
    fig_chance_paired(summary, chance, out_dir)
    fig_chance_paired_models(summary, chance, out_dir)
    fig_gain_vs_ridge(summary, out_dir, chance, suffix="_press", name="2b_gain_vs_ridge_appuis.png",
                      title="Around presses (−1 s, +2 s); star = different from Ridge")
    fig_models(summary, out_dir, chance, suffix="_press", name="9_appuis_modeles.png",
               title="Decoding around presses (−1 s, +2 s)")
    fig_learning(summary, out_dir, value="r2_press", name="10_appuis_apprentissage.png", delta_name=None,
                 title="Decoding over learning, around presses")
    fig_learning_all(summary, out_dir, value="r2_press", name="10b_appuis_apprentissage_toutes.png",
                     title="Decoding over learning around presses, all fields together")
    fig_ridge_profile(data["weights"], out_dir)
    fig_traces(summary, results_dir, out_dir)
    stats_table(summary, chance, data["weights"], data["k90"], out_dir)
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["auto", "final", "local"], default="auto")
    p.add_argument("--suffix", default="", help="ex. _test pour les fichiers de test (source local)")
    p.add_argument("--out", help="dossier de sortie (défaut : <results-dir>/figures)")
    p.add_argument("--results-dir", help="dossier des résultats (défaut : results/objectif1)")
    main(p.parse_args())
