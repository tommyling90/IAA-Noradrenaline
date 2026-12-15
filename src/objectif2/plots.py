"""Figures de l'Objectif 2 (prédire l'issue de l'essai, succès ou échec), à partir des fichiers de results/objectif2/.

Figures (enregistrées dans <results-dir>/figures ET affichées dans des fenêtres matplotlib, ex. dans Spyder) :
  1_hasard.png                 Balanced accuracy (BA) et AUC : prédiction vs hasard, session par session, pour chaque modèle
  2_apprentissage.png          BA et AUC début vs fin, par champ, Ctrl vs KO, pour chaque modèle
  3_delta_ctrl_ko.png          Changement de BA et d'AUC (fin − début), Ctrl vs KO (Mann-Whitney)
  4_modeles_vs_svm.png         Les trois autres modèles contre le SVM linéaire, session par session
  5_svm_images_vs_moyenne.png  SVM linéaire : 15 images vs activité moyenne sur la fenêtre
  6_poids_concentration.png    SVM linéaire : neurones nécessaires pour 80 % du poids total, début vs fin
  7_comportement.png           Taux de succès, essais valides et appuis précoces (lus dans run_log.txt)
+ resume_sessions_obj2.csv     une ligne par session et par modèle
+ stats_objectif2.csv          tous les tests (Wilcoxon apparié, Mann-Whitney)

Unités statistiques : la SESSION pour prédiction vs hasard et modèle vs SVM linéaire ; le CHAMP (paire début/fin) pour
début vs fin et Ctrl vs KO. Le hasard est la moyenne des permutations d'étiquettes enregistrée par session (la
distribution complète n'est pas sauvegardée) : on ne peut donc pas calculer de p empirique par session.

Usage :
    python -m src.objectif2.plots
    python src/objectif2/plots.py --results-dir results/objectif2
"""
import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Police Arial et texte réel dans les PDF/SVG (appliqué dès l'import du module)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "objectif2"   # 4 Ctrl (1384, 1387, 1439, 1446) + 4 KO

MODEL_ORDER = ["svm_linear", "logistic_l2", "logistic_lowrank", "svm_rbf_pca"]
MODEL_LABEL = {"svm_linear": "Linear SVM", "logistic_l2": "L2 logistic", "logistic_lowrank": "Low rank logistic",
               "svm_rbf_pca": "RBF SVM + PCA", "behavior": "Behavior"}
GROUP_LABEL = {"ctrl": "Ctrl", "1a ko": "KO", "ko": "KO"}
# Couleur = groupe (identique à l'objectif 1)
GROUP_COLOR = {"Ctrl": "#7a7a7a", "KO": "#17acad", "Group ?": "#b07cc6"}
PHASE_MARKER = {"Early": "o", "Late": "s", "Other": "^"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
N_NEURONS_DRAWN = 133            # 80 % × 167 neurones (plus petite session)


# ----------------------------------------------------------------------------------------------- données
def _group(g):
    return GROUP_LABEL.get(str(g).lower().strip(), "Group ?")


def _phase(day):
    """Début : J1, J2 (J4) ; fin : J12 à J14 (même règle que l'objectif 1)."""
    day = float(day)
    return "Early" if day <= 4 else "Late" if day >= 12 else "Other"


def _field(group, mouse, spot):
    return f"{group} · mouse {mouse} · field {str(spot).split()[-1]}"


def _meta(group, mouse, spot, day):
    g = _group(group)
    return {"group": g, "mouse": str(mouse), "spot": str(spot), "day": int(day), "phase": _phase(day),
            "field": _field(g, mouse, spot)}


def load_models(results_dir):
    """Une ligne par (modèle, session) avec BA, AUC, hasard (moyenne des permutations) et écart-type des tirages."""
    rows = []
    for m in MODEL_ORDER:
        f = results_dir / f"{m}_results.json"
        if not f.exists():
            print(f"{f.name} not found, model skipped")
            continue
        for r in json.load(open(f, encoding="utf-8")):
            all_ba = np.asarray(r.get("all_ba", []), float)
            rows.append({"model": m, "session": r["session"], **_meta(r["group"], r["mouse"], r["spot"], r["day"]),
                         "ba": r["mean_ba"], "ba_sd": float(np.std(all_ba, ddof=1)) if len(all_ba) > 1 else np.nan,
                         "auc": r.get("mean_auc"), "chance": r["chance"],
                         "constant": bool(len(all_ba) and np.ptp(all_ba) == 0)})   # même BA à tous les tirages
    if not rows:
        raise SystemExit(f"Aucun fichier *_results.json trouvé dans {results_dir}")
    df = pd.DataFrame(rows)
    df["auc"] = pd.to_numeric(df["auc"], errors="coerce")
    return df


def load_comparison(results_dir):
    """SVM linéaire : 15 images vs moyenne de la fenêtre (svm_comparison_mean_vs_15frames.json)."""
    f = results_dir / "svm_comparison_mean_vs_15frames.json"
    if not f.exists():
        return None
    rows = []
    for r in json.load(open(f, encoding="utf-8")):
        rows.append({"model": "svm_linear", "session": r["session"], **_meta(r["group"], r["mouse"], r["spot"], r["day"]),
                     "ba15": r["svm_15frames"]["mean_ba"], "auc15": r["svm_15frames"]["mean_auc"],
                     "ba_mean": r["svm_mean"]["mean_ba"], "auc_mean": r["svm_mean"]["mean_auc"]})
    return pd.DataFrame(rows)


def load_weights(results_dir):
    f = results_dir / "svm_linear_weights.json"
    if not f.exists():
        return None
    rows = []
    for r in json.load(open(f, encoding="utf-8")):
        if r.get("mean_n_neurons_80pct") is None:
            continue
        rows.append({"model": "svm_linear", "session": r["session"], **_meta(r["group"], r["mouse"], r["spot"], r["day"]),
                     "n80": r["mean_n_neurons_80pct"], "n_drawn": r.get("n_subsamples", N_NEURONS_DRAWN)})
    return pd.DataFrame(rows)


def load_weights_noise(results_dir):
    """Référence « bruit pur » (weight_noise_null.py) : même procédure sur de l'activité remplacée par du bruit gaussien."""
    f = results_dir / "svm_linear_weights_noise.json"
    if not f.exists():
        return None
    rows = [{"session": r["session"], "group": _group(r["group"]), "n80_noise": r["mean_n_neurons_80pct"]}
            for r in json.load(open(f, encoding="utf-8"))]
    return pd.DataFrame(rows)


def load_counts(results_dir):
    """Essais par session, lus dans run_log.txt (lignes « ✓ groupe/souris/Spot N/Dj — n neurones, {...} »)."""
    f = results_dir / "run_log.txt"
    if not f.exists():
        return None
    rows = []
    pat = re.compile(r"^\S+ (.+?)/(\d+)/(Spot \d)/D(\d+) \S+ (\d+) neurones, (\{.*\})\s*$")
    for line in f.read_text(encoding="utf-8").splitlines():
        m = pat.match(line)
        if not m:
            continue
        c = ast.literal_eval(m.group(6))
        hit, miss = c.get("hit", 0), c.get("miss", 0)
        rows.append({"model": "behavior", "session": f"{m.group(1)}/{m.group(2)}/{m.group(3)}/D{m.group(4)}",
                     **_meta(m.group(1), m.group(2), m.group(3), m.group(4)),
                     "n_neurons": int(m.group(5)), "hit": hit, "miss": miss, "early_press": c.get("early_press", 0),
                     "n_valid": hit + miss, "hit_rate": hit / (hit + miss) if hit + miss else np.nan})
    return pd.DataFrame(rows) if rows else None


def paired_fields(df, value):
    """Une ligne par (champ, modèle) : valeur début, valeur fin (J1↔J13, J2↔J14). Un champ sans les deux phases est ignoré."""
    rows = []
    for (field, model), g in df.groupby(["field", "model"]):
        e, l = g[g["phase"] == "Early"], g[g["phase"] == "Late"]
        if len(e) != 1 or len(l) != 1:
            continue
        e, l = e.iloc[0], l.iloc[0]
        if np.isfinite(e[value]) and np.isfinite(l[value]):
            rows.append({"field": field, "group": e["group"], "mouse": e["mouse"], "model": model,
                         "day_early": e["day"], "day_late": l["day"], "early": float(e[value]), "late": float(l[value]),
                         "delta": float(l[value] - e[value])})
    return pd.DataFrame(rows, columns=["field", "group", "mouse", "model", "day_early", "day_late", "early", "late", "delta"])


def models_in(df):
    present = set(df["model"])
    return [m for m in MODEL_ORDER if m in present] + sorted(present - set(MODEL_ORDER))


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


def legend_handles(groups, phases=None):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GROUP_COLOR[g], marker="o", linestyle="", markersize=8, label=g) for g in groups]
    if phases:
        h += [Line2D([], [], color=MUTED, marker=PHASE_MARKER[p], linestyle="", markersize=8, markerfacecolor="none",
                     label=p) for p in phases]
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


def _mannwhitney(a, b):
    from scipy.stats import mannwhitneyu
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return mannwhitneyu(a, b, alternative="two-sided").pvalue


def _min_mw_p(n1, n2):
    """Plus petit p bilatéral possible du Mann-Whitney exact avec n1 contre n2 (pas d'ex aequo)."""
    from math import comb
    return 2 / comb(n1 + n2, n1) if n1 and n2 else np.nan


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


def _empty_panel(ax, title, text="not computed"):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, transform=ax.transAxes)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    style_axes(ax)
    ax.set_xticks([])


def _paired_panel(ax, pairs, title, ylabel, legend=True, alternative="greater", xlabels=None, unit="fields",
                  markers=("o", "s"), line_alpha=0.45, point_alpha=0.6, phase_markers=False, mean_marker=None, pooled_star=None):
    """Gauche → droite : une ligne fine par champ (ou session), une ligne épaisse = moyenne du groupe.
    Étoiles à droite = test de Wilcoxon apparié sur (droite − gauche), unilatéral selon `alternative`
    ("greater" : la droite est plus grande ; "less" : plus petite ; "two-sided").
    * p < 0,05, ** p < 0,01, *** p < 0,005, ns = non significatif."""
    means = pairs.groupby("group")["late"].mean()
    span = max(float(np.ptp(pairs[["early", "late"]].to_numpy(float))), 1e-9) if len(pairs) else 1.0
    for g, sub in pairs.groupby("group"):
        c = GROUP_COLOR[g]
        for _, row in sub.iterrows():
            ax.plot([0, 1], [row["early"], row["late"]], color=c, linewidth=1, alpha=line_alpha, zorder=1)
            mk = (PHASE_MARKER.get(row["phase"], "o"),) * 2 if phase_markers and "phase" in row else markers
            ax.plot(0, row["early"], mk[0], color=c, alpha=point_alpha, markersize=5, zorder=1)
            ax.plot(1, row["late"], mk[1], color=c, alpha=point_alpha, markersize=5, zorder=1)
        if pooled_star is None:
            ax.plot([0, 1], [sub["early"].mean(), sub["late"].mean()], color=c, linewidth=3, marker=mean_marker or markers[0],
                    markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=f"{g} (n={len(sub)} {unit})", zorder=10)
            ax.plot(1, sub["late"].mean(), mean_marker or markers[1], color=c, markersize=10, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=11)
        else:       # on garde les lignes des sessions en couleur (une entrée de légende par groupe), sans moyenne par groupe
            ax.plot([], [], color=c, linewidth=1.5, label=f"{g} {unit} (n={len(sub)})")
        st = stars(_wilcoxon(sub["late"] - sub["early"], alternative)) if pooled_star is None else ""
        if st:
            others = [v for k, v in means.items() if k != g]
            close = any(abs(means[g] - o) < 0.06 * span for o in others)       # deux étoiles proches : on les écarte
            above = means[g] > others[0] or (means[g] == others[0] and g == "KO") if others else True
            ax.annotate(st, (1.07, sub["late"].mean()), xytext=(0, (7 if above else -7) if close else 0),
                        textcoords="offset points", color=c, ha="left", va="center", zorder=12,
                        fontsize=14 if st != "ns" else 9)
    if pooled_star is not None:       # test unique sur toutes les sessions : barre noire = moyenne de toutes les sessions
        ax.plot([0, 1], [pairs["early"].mean(), pairs["late"].mean()], color=INK, linewidth=3, marker="^", markersize=11,
                markeredgecolor="white", markeredgewidth=1.5, zorder=13, label=f"Mean of all {unit} (n={len(pairs)})")
        if pooled_star:
            ax.annotate(pooled_star, (1.07, pairs["late"].mean()), color=INK, ha="left", va="center", zorder=12,
                        fontsize=14 if pooled_star != "ns" else 9)
    ax.set_xticks([0, 1], xlabels or ["Early\n(D1/2/4)", "Late\n(D13/14)"])
    ax.set_xlim(-0.3, 1.45)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    style_axes(ax, ylabel)
    if legend:
        ax.legend(frameon=False, fontsize=8)


# ----------------------------------------------------------------------------------------------- figures
METRICS = [("ba", "Balanced accuracy"), ("auc", "AUC")]
STAR_NOTE = "* p < 0.05, ** p < 0.01, *** p < 0.005, ns = not significant"


def fig_chance(df, out_dir, name="1_hasard.png"):
    """Prédiction vs hasard, session par session. Hasard BA = moyenne des permutations ; hasard AUC = 0,5."""
    models = models_in(df)
    fig, axes = plt.subplots(2, len(models), figsize=(3.7 * len(models), 7.6), squeeze=False, sharey="row")
    for r, (metric, label) in enumerate(METRICS):
        pb = {}
        for m in models:
            sub = df[(df["model"] == m)].dropna(subset=[metric])
            if sub.empty:
                continue
            pairs = sub[["session", "group", "phase"]].copy()
            pairs["early"] = sub["chance"] if metric == "ba" else 0.5
            pairs["late"] = sub[metric]
            pb[m] = pairs
        st = pooled_chance_stars(pb)
        for ax, m in zip(axes[r], models):
            if m not in pb:
                _empty_panel(ax, MODEL_LABEL.get(m, m), f"{label} not computed")
                continue
            pairs = pb[m]
            above = int((pairs["late"] > pairs["early"]).sum())
            _paired_panel(ax, pairs, f"{MODEL_LABEL.get(m, m)}\n{above}/{len(pairs)} sessions above chance",
                          label if m == models[0] else None, legend=(r == 0 and m == models[0]),
                          alternative="greater", xlabels=["Chance", "Prediction"], unit="sessions",
                          line_alpha=0.12, point_alpha=0.25, phase_markers=True, mean_marker="^", pooled_star=st[m])
    fig.subplots_adjust(hspace=0.45)
    n_const = df.groupby("model")["constant"].sum()
    const = ", ".join(f"{MODEL_LABEL.get(m, m)} {int(n)}" for m, n in n_const.items() if n)
    fig.suptitle("Prediction of trial outcome vs chance", x=0.01, ha="left", color=INK)
    fig.text(0.01, 0.0, "1 line = 1 session. Left = chance (mean over label permutations; 0.5 for AUC), right = prediction "
             "(mean over 20 neuron draws).\nPale circles = early sessions, pale squares = late sessions, black line = mean of "
             "all sessions. Black star = prediction > chance, one-sided paired Wilcoxon across all sessions, Holm corrected over the models;\n"
             "Sessions are not independent (4 mice per group, 2 fields each, early and late). " + STAR_NOTE +
             ". Number in the title = sessions above chance (descriptive, no per session test).\n"
             + (f"Sessions with a constant prediction (BA = 0.500 at every draw), {const}." if const else ""),
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_learning(df, out_dir, name="2_apprentissage.png"):
    models = models_in(df)
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 7.4), squeeze=False, sharey="row")
    for r, (metric, label) in enumerate(METRICS):
        for ax, m in zip(axes[r], models):
            pairs = paired_fields(df[df["model"] == m], metric)
            if pairs.empty:
                _empty_panel(ax, MODEL_LABEL.get(m, m), f"{label} not computed")
                continue
            _paired_panel(ax, pairs, MODEL_LABEL.get(m, m), label if m == models[0] else None,
                          legend=(r == 0), alternative="greater")
    fig.subplots_adjust(hspace=0.4)
    fig.suptitle("Outcome decoding over learning", x=0.01, ha="left", color=INK)
    few = [MODEL_LABEL.get(m, m) for m in models
           if any((paired_fields(df[df["model"] == m], "ba")["group"] == g).sum() < 5 for g in ("Ctrl", "KO"))]
    fig.text(0.01, 0.0, "1 line = 1 field imaged early and late. Stars = late > early, one-sided paired Wilcoxon across "
             "fields of each group: " + STAR_NOTE + "."
             + (f"\nFewer than 5 fields in a group for {', '.join(few)}: no test for that group." if few else ""),
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_delta(df, out_dir, name="3_delta_ctrl_ko.png"):
    models = models_in(df)
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 7.2), squeeze=False, sharey="row")
    rng = np.random.default_rng(0)
    for r, (metric, label) in enumerate(METRICS):
        for ax, m in zip(axes[r], models):
            pairs = paired_fields(df[df["model"] == m], metric)
            if pairs.empty:
                _empty_panel(ax, MODEL_LABEL.get(m, m), f"{label} not computed")
                continue
            d = {g: pairs[pairs["group"] == g]["delta"].to_numpy() for g in ("Ctrl", "KO")}
            for gi, g in enumerate(("Ctrl", "KO")):
                if len(d[g]) == 0:
                    continue
                ax.plot(gi + rng.uniform(-0.12, 0.12, len(d[g])), d[g], "o", color=GROUP_COLOR[g], alpha=0.6, markersize=6)
                sem = d[g].std(ddof=1) / np.sqrt(len(d[g])) if len(d[g]) > 1 else 0
                ax.errorbar(gi, d[g].mean(), yerr=sem, fmt="_", color=INK, markersize=18, elinewidth=1.5, capsize=0)
            ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
            ax.set_xticks([0, 1], [f"Ctrl\n(n={len(d['Ctrl'])})", f"KO\n(n={len(d['KO'])})"])
            ax.set_xlim(-0.6, 1.6)
            p = _mannwhitney(d["Ctrl"], d["KO"])
            note = f"Mann Whitney p = {p:.2f}" if np.isfinite(p) else "no test (n < 3 in a group)"
            ax.set_title(f"{MODEL_LABEL.get(m, m)}\n{note}", loc="left", color=INK, fontsize=10)
            style_axes(ax, f"Δ {label.lower() if metric == 'ba' else label} (late − early)" if m == models[0] else None)
    fig.subplots_adjust(hspace=0.5)
    fig.suptitle("Change over learning, Ctrl vs KO", x=0.01, ha="left", color=INK)
    ref = paired_fields(df[df["model"] == models[0]], "ba")
    nf = {g: int((ref["group"] == g).sum()) for g in ("Ctrl", "KO")}
    nm = {g: int(ref[ref["group"] == g]["mouse"].nunique()) for g in ("Ctrl", "KO")}
    fig.text(0.01, 0.0, "1 point = 1 field; black bar = mean ± SEM across fields. Two-sided Mann Whitney test between groups, "
             f"with fields as units ({nf['Ctrl']} Ctrl and {nf['KO']} KO fields, from {nm['Ctrl']} and {nm['KO']} mice).\n"
             f"The unit is the field, not the mouse, so the test is optimistic; with mice as units the smallest possible p is "
             f"{_min_mw_p(nm['Ctrl'], nm['KO']):.3f}.", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_vs_svm(df, out_dir, name="4_modeles_vs_svm.png"):
    """Gain des autres modèles par rapport au SVM linéaire (référence de la proposition), session par session."""
    others = [m for m in models_in(df) if m != "svm_linear"]
    wide = df.pivot_table(index="session", columns="model", values="ba")
    if "svm_linear" not in wide or not others:
        print(f"Figure {name} skipped: no linear SVM or no other model")
        return
    meta = df.drop_duplicates("session").set_index("session")[["group", "phase"]]
    lo, hi = df["ba"].min() - 0.02, df["ba"].max() + 0.02
    fig, axes = plt.subplots(1, len(others), figsize=(3.9 * len(others), 4.4), squeeze=False, sharex=True, sharey=True)
    for ax, m in zip(axes[0], others):
        both = wide[["svm_linear", m]].dropna()
        d = both[m] - both["svm_linear"]
        p = _wilcoxon(d, "two-sided")
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle=":")
        for s, row in both.iterrows():
            g, ph = meta.loc[s, "group"], meta.loc[s, "phase"]
            ax.plot(row["svm_linear"], row[m], PHASE_MARKER[ph], color=GROUP_COLOR[g], alpha=0.75, markersize=7)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(f"{MODEL_LABEL.get(m, m)}  ({int((d > 0).sum())}/{len(d)} above, {stars(p) or 'n < 5'})",
                     loc="left", color=INK, fontsize=10)
        style_axes(ax, "Balanced accuracy of the model" if m == others[0] else None, "Balanced accuracy of the linear SVM")
    axes[0][0].legend(handles=legend_handles(["Ctrl", "KO"], ["Early", "Late"]), frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Other models vs linear SVM", x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.02, "1 point = 1 session; above the diagonal = better than the linear SVM. Stars = different from the "
             "linear SVM, two-sided paired Wilcoxon across the sessions both models share: " + STAR_NOTE + ".",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_models_vs_svm(df, out_dir, name="4b_performance_par_modele.png"):
    """Même style que le panneau D de l'objectif 1 : un point par session et par modèle, trait noir = médiane,
    étoiles = différent du SVM linéaire (Wilcoxon apparié bilatéral sur toutes les sessions, Holm sur les 3 comparaisons)."""
    models = models_in(df)
    if "svm_linear" not in models or len(models) < 2:
        print(f"Figure {name} skipped: no linear SVM or no other model")
        return
    others = [m for m in models if m != "svm_linear"]
    fig, axes = plt.subplots(1, 2, figsize=(4 + 1.8 * len(models), 4.4))
    rng = np.random.default_rng(0)
    for ax, (metric, label) in zip(axes, METRICS):
        wide = df.pivot_table(index="session", columns="model", values=metric)
        p = [_wilcoxon(wide[m] - wide["svm_linear"], "two-sided") if m in wide else np.nan for m in others]
        star = dict(zip(others, [stars(a) for a in holm(p)]))
        for i, m in enumerate(models):
            g = df[df["model"] == m].dropna(subset=[metric])
            x = i + rng.uniform(-0.18, 0.18, len(g))
            for xi, (_, row) in zip(x, g.iterrows()):
                ax.plot(xi, row[metric], PHASE_MARKER.get(row["phase"], "o"), color=GROUP_COLOR[row["group"]],
                        markersize=8, markeredgecolor="white", markeredgewidth=1.5, alpha=0.9)
            ax.hlines(g[metric].median(), i - 0.33, i + 0.33, color=INK, linewidth=2, zorder=5)
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.12 * (ymax - ymin))          # place pour les étoiles
        for i, m in enumerate(models):
            if star.get(m):
                ax.text(i, 0.985, star[m], transform=ax.get_xaxis_transform(), ha="center", va="top",
                        fontsize=14 if star[m] != "ns" else 9, color=INK if star[m] != "ns" else MUTED)
        ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m).replace(" ", "\n", 1) for m in models])
        ax.set_xlim(-0.6, len(models) - 0.4)
        style_axes(ax, label)
    axes[0].set_title("Performance by model; star = different from the linear SVM", loc="left", color=INK)
    axes[1].legend(handles=legend_handles(["Ctrl", "KO"], ["Early", "Late"]), frameon=False, fontsize=8,
                   loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.01, -0.04, "1 point = 1 session (mean over 20 neuron draws), black line = median, dotted line = chance level (0.5). "
             "Stars = different from the linear SVM (two-sided paired Wilcoxon across all sessions,\n"
             "Holm corrected over the 3 comparisons; the star does not indicate the direction): " + STAR_NOTE + ".",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_temporal(comp, out_dir, name="5_svm_images_vs_moyenne.png"):
    """SVM linéaire avec les 15 images vs la moyenne de la fenêtre, un seul test sur TOUTES les sessions (Holm sur BA et AUC)."""
    if comp is None:
        print(f"Figure {name} skipped: no svm_comparison_mean_vs_15frames.json")
        return
    pb = {}
    for metric, label in METRICS:
        sub = comp.dropna(subset=[f"{metric}15", f"{metric}_mean"])
        pairs = sub[["session", "group", "phase"]].copy()
        pairs["early"], pairs["late"] = sub[f"{metric}_mean"], sub[f"{metric}15"]
        pb[metric] = pairs
    st = pooled_chance_stars(pb)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2), squeeze=False)
    for ax, (metric, label) in zip(axes[0], METRICS):
        pairs = pb[metric]
        above = int((pairs["late"] > pairs["early"]).sum())
        _paired_panel(ax, pairs, f"{label}\n{above}/{len(pairs)} sessions better with 15 frames", label,
                      legend=False, alternative="greater", xlabels=["Mean\nactivity", "15 frames"],
                      unit="sessions", line_alpha=0.25, point_alpha=0.5, phase_markers=True, mean_marker="^",
                      pooled_star=st[metric])
    fig.subplots_adjust(wspace=0.4)
    axes[0][1].legend(handles=legend_handles(["Ctrl", "KO"], ["Early", "Late"]) + [plt.Line2D([], [], color=INK, marker="^", linewidth=2.5, label="Mean of all sessions")],
                      frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Linear SVM, temporal information vs mean activity", x=0.01, y=1.04, ha="left", color=INK)
    fig.text(0.01, -0.02, "1 line = 1 session. Left = one value per neuron (mean over the window), right = all 15 frames "
             "(−1 s to +2 s around the tone).\nBlack line = mean of all sessions. Black star = 15 frames > mean, one-sided paired "
             "Wilcoxon across all sessions, Holm corrected over the two measures.\nSessions are not independent (4 mice per group, "
             "2 fields each, early and late). " + STAR_NOTE + ".", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_weights(w, out_dir, name="6_poids_concentration.png"):
    if w is None or w.empty:
        print(f"Figure {name} skipped: no svm_linear_weights.json")
        return
    pairs = paired_fields(w, "n80")
    if pairs.empty:
        print(f"Figure {name} skipped: no early/late pair")
        return
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    _paired_panel(ax, pairs, "Linear SVM, weight concentration", "Neurons needed for 80 % of the total weight",
                  alternative="less")
    n_drawn = int(w["n_drawn"].iloc[0])
    ax.axhline(n_drawn, color=MUTED, linewidth=1, linestyle=":")
    ax.text(1.4, n_drawn, f"{n_drawn} neurons drawn", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_ylim(0, n_drawn * 1.08)
    fig.text(0.01, -0.02, "1 line = 1 field. Stars = late < early (weights concentrated on fewer neurons), one-sided paired "
             "Wilcoxon\nacross fields of each group: " + STAR_NOTE + ". A value close to the dotted line means diffuse weights.",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def _all_ctrl_ko(pairs, out_dir, name, title, ylabel, alternative, note, n_drawn=None, noise=None, ylim=None):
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
    if noise is not None:       # bande = moyenne ± écart type du bruit pur (une valeur par session), à côté des données réelles
        for ax, g in zip(axes, [None, "Ctrl", "KO"]):
            v = noise["n80_noise"] if g is None else noise.loc[noise["group"] == g, "n80_noise"]
            if len(v) == 0:
                continue
            m, sd = float(v.mean()), float(v.std())
            ax.axhspan(m - sd, m + sd, color="#d9d9d9", alpha=0.7, zorder=0, linewidth=0)
            ax.axhline(m, color=MUTED, linewidth=1.2, linestyle="--", zorder=1)
            ax.annotate("pure noise", (0.5, m), xytext=(0, -9), textcoords="offset points", color=MUTED, fontsize=8,
                        ha="center", va="top")
    if ylim is not None:        # zoom (axes partagés)
        axes[0].set_ylim(*ylim)
    fig.suptitle(title, x=0.01, y=1.03, ha="left", color=INK)
    fig.text(0.01, -0.02, note, fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_learning_all(df, out_dir, name="2b_apprentissage_toutes_sessions.png"):
    """Début vs fin sans distinguer Ctrl et KO : un seul test par modèle sur tous les champs (Holm sur les modèles)."""
    models = models_in(df)
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 7.6), squeeze=False, sharey="row")
    for r, (metric, label) in enumerate(METRICS):
        pb = {m: paired_fields(df[df["model"] == m], metric) for m in models}
        st = pooled_chance_stars({m: p for m, p in pb.items() if not p.empty})
        for ax, m in zip(axes[r], models):
            if pb[m].empty:
                _empty_panel(ax, MODEL_LABEL.get(m, m), f"{label} not computed")
                continue
            _paired_panel(ax, pb[m], MODEL_LABEL.get(m, m), label if m == models[0] else None,
                          legend=(r == 0 and m == models[0]), unit="fields", pooled_star=st[m])
    fig.subplots_adjust(hspace=0.4)
    fig.suptitle("Outcome decoding over learning, all fields together", x=0.01, y=0.98, ha="left", color=INK)
    fig.text(0.01, 0.0, "1 line = 1 field imaged early and late. Black line = mean of all fields. Black star = late > early, one-sided paired "
             "Wilcoxon across all fields\n(Ctrl and KO together), Holm corrected over the models: " + STAR_NOTE +
             ". Ctrl and KO separately are in the previous figure.", fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


def fig_weights_all(w, out_dir, name="6b_poids_concentration_all_ctrl_ko.png", noise=None):
    """Neurones portant 80 % du poids du SVM linéaire, début vs fin : tous les champs, puis Ctrl, puis KO."""
    if w is None or w.empty:
        return
    pairs = paired_fields(w, "n80")
    if pairs.empty:
        print(f"Figure {name} skipped: no early/late pair")
        return
    n_drawn = int(w["n_drawn"].iloc[0])
    extra = ""
    if noise is not None:
        j = w.merge(noise[["session", "n80_noise"]], on="session")
        if len(j):
            p = _wilcoxon(j["n80"] - j["n80_noise"], "two-sided")
            extra = (f"\nGrey band and dashed line = pure noise with the same trial counts (mean ± SD across sessions).\nReal data {j['n80'].mean():.1f} "
                     f"vs noise {j['n80_noise'].mean():.1f} neurons out of {n_drawn}, a difference of {abs(j['n80'].mean() - j['n80_noise'].mean()):.1f} neuron "
                     f"(paired Wilcoxon across {len(j)} sessions, p = {p:.2g}).")
    _all_ctrl_ko(pairs, out_dir, name, "Linear SVM: neurons carrying 80 % of the weight, early vs late",
                 "Neurons needed for 80 % of the total weight", "less",
                 "1 line = 1 field. Left = all fields together (black line = mean, black star = one test across all fields), then Ctrl and KO alone.\n"
                 "Stars = late < early (fewer neurons carry the weights), one-sided paired Wilcoxon: " + STAR_NOTE +
                 f".\nY axis zoomed on 95 to 105 neurons (133 neurons were drawn, so 133 would mean fully diffuse weights)." + extra,
                 n_drawn=None, noise=noise, ylim=(95, 105))


def fig_behavior(counts, out_dir, name="7_comportement.png"):
    if counts is None or counts.empty:
        print(f"Figure {name} skipped: no run_log.txt")
        return
    panels = [("hit_rate", "Success rate, hit / (hit + miss)", "greater"),
              ("n_valid", "Valid trials (hit + miss)", "two-sided"),
              ("early_press", "Early presses (excluded)", "two-sided")]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.4), squeeze=False)
    for ax, (metric, label, alt) in zip(axes[0], panels):
        pairs = paired_fields(counts, metric)
        if pairs.empty:
            _empty_panel(ax, label)
            continue
        _paired_panel(ax, pairs, label, None, legend=(metric == "hit_rate"), alternative=alt)
    fig.suptitle("Trials per session, from the run log", x=0.01, ha="left", color=INK)
    fig.text(0.01, -0.02, "1 line = 1 field. Stars = late > early for the success rate (one-sided) and late ≠ early for the "
             "counts (two-sided), paired Wilcoxon across fields of each group: " + STAR_NOTE + ".\n"
             "Early presses are excluded from the decoding; unbalanced classes are why BA and AUC are used.",
             fontsize=8, color=MUTED, va="top")
    save(fig, out_dir, name)


# ----------------------------------------------------------------------------------------------- statistiques
def stats_table(df, comp, weights, counts, out_dir):
    """Tests non paramétriques. Petits n : à lire avec prudence, pas de correction pour les comparaisons multiples."""
    rows = []

    def add(question, measure, model, group, n, test, p, **kw):
        rows.append({"question": question, "measure": measure, "model": model, "group": group, "n": n, **kw,
                     "test": test, "p": p})

    def per_group(frame):
        yield "all", frame
        for g in ("Ctrl", "KO"):
            yield g, frame[frame["group"] == g]

    # 1. prédiction vs hasard (session)
    for m in models_in(df):
        for metric, label in METRICS:
            sub = df[df["model"] == m].dropna(subset=[metric])
            ref = sub["chance"] if metric == "ba" else pd.Series(0.5, index=sub.index)
            for g, s in per_group(sub.assign(ref=ref)):
                d = s[metric] - s["ref"]
                add("prediction > chance (same session)", label, m, g, len(s), "paired Wilcoxon (one-sided)",
                    _wilcoxon(d, "greater"), early_mean=s["ref"].mean(), late_mean=s[metric].mean(),
                    delta_mean=d.mean(), sessions_better=int((d > 0).sum()))
    # 2. début vs fin (champ), Ctrl vs KO
    for m in models_in(df):
        for metric, label in METRICS:
            pairs = paired_fields(df[df["model"] == m], metric)
            for g, s in per_group(pairs):
                add("late > early (same field)", label, m, g, len(s), "paired Wilcoxon (one-sided)",
                    _wilcoxon(s["delta"], "greater"), early_mean=s["early"].mean(), late_mean=s["late"].mean(),
                    delta_mean=s["delta"].mean(), sessions_better=int((s["delta"] > 0).sum()))
            c, k = pairs[pairs["group"] == "Ctrl"], pairs[pairs["group"] == "KO"]
            add("Δ(late − early) Ctrl vs KO, unit = field", label, m, "Ctrl vs KO", f"{len(c)} vs {len(k)}",
                "Mann Whitney (two-sided)", _mannwhitney(c["delta"], k["delta"]),
                delta_mean=c["delta"].mean() - k["delta"].mean() if len(c) and len(k) else np.nan)
            cm, km = c.groupby("mouse")["delta"].mean(), k.groupby("mouse")["delta"].mean()
            add("Δ(late − early) Ctrl vs KO, unit = mouse", label, m, "Ctrl vs KO", f"{len(cm)} vs {len(km)}",
                "Mann Whitney (two-sided)", _mannwhitney(cm, km), note=f"smallest possible p is {_min_mw_p(len(cm), len(km)):.3f} with {len(cm)} vs {len(km)} mice",
                delta_mean=cm.mean() - km.mean() if len(cm) and len(km) else np.nan)
    # 3. autres modèles vs SVM linéaire (session)
    wide = df.pivot_table(index="session", columns="model", values="ba")
    if "svm_linear" in wide:
        for m in [c for c in wide.columns if c != "svm_linear"]:
            d = (wide[m] - wide["svm_linear"]).dropna()
            add("model − linear SVM (same session)", "Balanced accuracy", m, "all", len(d), "paired Wilcoxon (two-sided)",
                _wilcoxon(d, "two-sided"), delta_mean=d.mean(), sessions_better=int((d > 0).sum()))
    # 4. 15 images vs moyenne
    if comp is not None:
        for metric, label in METRICS:
            for ph in ("Early", "Late", "Early + Late"):
                sub = comp if ph == "Early + Late" else comp[comp["phase"] == ph]
                sub = sub.dropna(subset=[f"{metric}15", f"{metric}_mean"])
                for g, s in per_group(sub):
                    d = s[f"{metric}15"] - s[f"{metric}_mean"]
                    add(f"15 frames > mean activity ({ph})", label, "svm_linear", g, len(s),
                        "paired Wilcoxon (one-sided)", _wilcoxon(d, "greater"), early_mean=s[f"{metric}_mean"].mean(),
                        late_mean=s[f"{metric}15"].mean(), delta_mean=d.mean(), sessions_better=int((d > 0).sum()))
    # 5. concentration des poids et comportement : début vs fin, Ctrl vs KO
    for frame, metric, label, alt in [(weights, "n80", "neurons for 80 % of weight", "less"),
                                      (counts, "hit_rate", "success rate", "greater"),
                                      (counts, "n_valid", "valid trials", "two-sided"),
                                      (counts, "early_press", "early presses", "two-sided")]:
        if frame is None or frame.empty:
            continue
        pairs = paired_fields(frame, metric)
        model = pairs["model"].iloc[0] if len(pairs) else ""
        for g, s in per_group(pairs):
            add("late vs early (same field)", label, model, g, len(s), f"paired Wilcoxon ({alt})",
                _wilcoxon(s["delta"], alt), early_mean=s["early"].mean(), late_mean=s["late"].mean(),
                delta_mean=s["delta"].mean(), sessions_better=int((s["delta"] > 0).sum()))
        c, k = pairs[pairs["group"] == "Ctrl"], pairs[pairs["group"] == "KO"]
        add("Δ(late − early) Ctrl vs KO, unit = field", label, model, "Ctrl vs KO", f"{len(c)} vs {len(k)}",
            "Mann Whitney (two-sided)", _mannwhitney(c["delta"], k["delta"]))
    # 6. prédictions constantes
    for m in models_in(df):
        sub = df[df["model"] == m]
        add("sessions with a constant prediction (BA = 0.500 at every draw)", "count", m, "all", len(sub),
            "count", np.nan, sessions_better=int(sub["constant"].sum()))
    out = pd.DataFrame(rows)
    sel = (out["question"] == "prediction > chance (same session)") & (out["group"] == "all")
    for _, idx in out[sel].groupby("measure").groups.items():         # Holm sur les 4 modèles, par mesure
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].to_numpy())
    out.to_csv(out_dir / "stats_objectif2.csv", index=False, float_format="%.4g")
    print("Saved:", out_dir / "stats_objectif2.csv")


def check_days(df):
    """Avertit si le jour de fin d'un champ n'est pas le même pour tous les modèles (ex. D12 au lieu de D14)."""
    late = df[df["phase"] == "Late"].groupby("field")["day"].agg(lambda s: sorted(set(s)))
    for field, days in late.items():
        if len(days) > 1:
            by_model = df[(df["field"] == field) & (df["phase"] == "Late")].groupby("model")["day"].first().to_dict()
            print(f"NB: late day differs between models for {field}: {by_model}")


# ----------------------------------------------------------------------------------------------- main
def main(args):
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    out_dir = Path(args.out) if args.out else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})

    df = load_models(results_dir)
    comp, weights, counts = load_comparison(results_dir), load_weights(results_dir), load_counts(results_dir)
    print(f"{df['session'].nunique()} sessions, models={models_in(df)}")
    if (df["group"] == "Group ?").any():
        print("NB: group missing from some session names -> shown as 'Group ?'")
    check_days(df)
    df.to_csv(out_dir / "resume_sessions_obj2.csv", index=False)
    print("Saved:", out_dir / "resume_sessions_obj2.csv")

    fig_chance(df, out_dir)
    fig_learning(df, out_dir)
    fig_learning_all(df, out_dir)
    fig_delta(df, out_dir)
    fig_vs_svm(df, out_dir)
    fig_models_vs_svm(df, out_dir)
    fig_temporal(comp, out_dir)
    fig_weights(weights, out_dir)
    fig_weights_all(weights, out_dir, noise=load_weights_noise(results_dir))
    fig_behavior(counts, out_dir)
    stats_table(df, comp, weights, counts, out_dir)
    plt.show()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", help="dossier de sortie (défaut : <results-dir>/figures)")
    p.add_argument("--results-dir", help="dossier des résultats (défaut : results/objectif2)")
    main(p.parse_args())
