"""Fusionne les petites sorties de run_job (results/objectif1/raw/) en fichiers finaux (results/objectif1/final/).

  scores_<modèle>.csv           une ligne par (session, tirage), avec groupe / souris / champ / jour
  scores_all.csv                tous les modèles ensemble (pratique pour les figures)
  rf_importance.csv, rf_k_curve.csv, rf_importance_stability.csv
  completeness.csv              combien de tirages sont faits par (modèle, session) -> voir ce qui manque
  ridge_weight_profile.csv      Ridge : part des |poids| par décalage temporel (-3..+3 images), par (session, tirage)

Les scores de "rf_analysis" sont des scores rf (mêmes graines) : ils sont fusionnés dans scores_rf.csv.

Usage : python -m src.objectif1.cluster.merge
"""
import pandas as pd

from .common import FINAL_DIR, RAW_DIR, add_session_columns, load_config, write_atomic


def read_all(model, kind):
    files = sorted((RAW_DIR / model).glob(f"*/tirage_*_{kind}.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def main():
    from ..rf_analysis import stability_summary

    config = load_config()
    if not RAW_DIR.exists():
        raise SystemExit(f"Rien à fusionner : {RAW_DIR} n'existe pas")
    models = sorted(d.name for d in RAW_DIR.iterdir() if d.is_dir())
    scores = {m: read_all(m, "score") for m in models}

    # rf + rf_analysis -> un seul scores_rf (les tirages communs doivent donner le même R²)
    if scores.get("rf_analysis") is not None:
        ana = scores.pop("rf_analysis")
        k90 = ana[["session", "tirage", "n_neurons", "r2", "k90"]].rename(columns={"r2": "r2_all"})
        write_atomic(add_session_columns(k90.sort_values(["session", "tirage"])), FINAL_DIR / "rf_k90.csv")
        ana = ana.drop(columns=["k90"])
        both = pd.concat([d for d in (scores.get("rf"), ana) if d is not None], ignore_index=True)
        dup = both[both.duplicated(["session", "tirage"], keep=False)]
        if not dup.empty:
            spread = dup.groupby(["session", "tirage"])["r2"].agg(lambda r: r.max() - r.min()).max()
            if spread > 1e-6:
                print(f"ATTENTION : rf et rf_analysis diffèrent sur des tirages communs (écart R² max {spread:.2g})")
        scores["rf"] = both.drop_duplicates(["session", "tirage"]).reset_index(drop=True)

    expected = len(config["sessions"])
    completeness, all_scores = [], []
    for model, df in scores.items():
        if df is None:
            continue
        df = add_session_columns(df.sort_values(["session", "tirage"]).reset_index(drop=True))
        write_atomic(df, FINAL_DIR / f"scores_{model}.csv")
        all_scores.append(df)
        counts = df.groupby("session")["tirage"].nunique()
        for s in config["sessions"]:
            completeness.append({"model": model, "session": s, "tirages_done": int(counts.get(s, 0)),
                                 "tirages_expected": config["n_tirages"]})
        n_complete = sum(counts.get(s, 0) >= config["n_tirages"] for s in config["sessions"])
        print(f"{model:6s}: {len(df)} lignes, {n_complete}/{expected} sessions complètes")
    if all_scores:
        write_atomic(pd.concat(all_scores, ignore_index=True), FINAL_DIR / "scores_all.csv")
        write_atomic(pd.DataFrame(completeness), FINAL_DIR / "completeness.csv")

    imp = read_all("rf_analysis", "importance")
    if imp is not None:
        write_atomic(add_session_columns(imp), FINAL_DIR / "rf_importance.csv")
        write_atomic(add_session_columns(stability_summary(imp)), FINAL_DIR / "rf_importance_stability.csv")
        write_atomic(add_session_columns(read_all("rf_analysis", "k_curve")), FINAL_DIR / "rf_k_curve.csv")
        print(f"rf_analysis: {imp.groupby(['session', 'tirage']).ngroups} tirages d'importance")
    w = read_all("ridge", "weights")
    if w is not None:
        w["abs_w"] = w["weight"].abs()
        prof = w.groupby(["session", "tirage", "offset"]).agg(abs_w=("abs_w", "sum"), mean_w=("weight", "mean"),
                                                               alpha=("alpha", "first")).reset_index()
        prof["abs_share"] = prof["abs_w"] / prof.groupby(["session", "tirage"])["abs_w"].transform("sum")
        write_atomic(add_session_columns(prof), FINAL_DIR / "ridge_weight_profile.csv")
        print(f"ridge poids : {prof.groupby(['session', 'tirage']).ngroups} tirages")
    print("Saved in:", FINAL_DIR)


if __name__ == "__main__":
    main()
