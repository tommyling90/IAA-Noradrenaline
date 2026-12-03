"""Outils communs pour le lancement sur grappe de calcul (Objectif 1).

Ce dossier ne modifie aucun fichier existant : il réutilise data_loader, preprocessing, evaluation et les modèles
tels quels, et ajoute seulement le découpage en tâches, la reprise et la fusion des résultats.
"""
import json
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "preprocessed" / "objectif1"
RESULTS_DIR = ROOT / "results" / "objectif1"
CONFIG_PATH = RESULTS_DIR / "cluster_config.json"
RAW_DIR = RESULTS_DIR / "raw"        # une petite sortie par (modèle, session, tirage)
FINAL_DIR = RESULTS_DIR / "final"    # fichiers fusionnés

# Format actuel (data_loader) : "1a_ko_1382_Spot_1_D1", "ctrl_1384_Spot_2_D14".
# Ancien format accepté aussi : "mouse1382_spot1_D1", "ko_mouse1382_spot1_D1".
SESSION_RE = re.compile(r"^(?:(?P<group>.+?)_)?(?:mouse)?(?P<mouse>\d{3,})_spot_?(?P<spot>\d+)_D(?P<day>\d+)$",
                        re.IGNORECASE)


def parse_session(name):
    """Extrait groupe / souris / champ / jour du nom de session (groupe vide s'il n'est pas dans le nom)."""
    m = SESSION_RE.match(name)
    if not m:
        return {"group": "", "mouse": "", "spot": "", "day": ""}
    d = m.groupdict()
    return {"group": d["group"] or "", "mouse": int(d["mouse"]), "spot": int(d["spot"]), "day": int(d["day"])}


def load_config():
    if not CONFIG_PATH.exists():
        raise SystemExit(f"{CONFIG_PATH} introuvable : lancer d'abord `python -m src.objectif1.cluster.prepare`")
    return json.loads(CONFIG_PATH.read_text())


def set_n_cpus(n_cpus):
    """Limite le nombre de cœurs utilisés par joblib (GridSearchCV n_jobs=-1, forêt n_jobs=-1).

    n_jobs=-1 veut dire « tous les cœurs que joblib voit ». LOKY_MAX_CPU_COUNT plafonne ce nombre.
    Sur SLURM, on prend SLURM_CPUS_PER_TASK par défaut. Doit être appelé avant tout calcul.
    """
    n = n_cpus or os.environ.get("SLURM_CPUS_PER_TASK")
    if n:
        os.environ["LOKY_MAX_CPU_COUNT"] = str(int(n))
    return n


def write_atomic(df, path):
    """Écrit un CSV d'un coup (fichier temporaire puis renommage) : une tâche coupée en plein milieu
    ne laisse jamais un fichier à moitié écrit qui serait pris pour un résultat terminé."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def add_session_columns(df):
    parsed = pd.DataFrame([parse_session(s) for s in df["session"]], index=df.index)
    return pd.concat([df[["session"]], parsed, df.drop(columns="session")], axis=1)
