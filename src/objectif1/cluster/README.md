# Objectif 1 — lancement sur grappe de calcul

Ce dossier découpe le calcul de l'Objectif 1 en petites tâches indépendantes (un modèle × une session).
Il **ne modifie aucun fichier existant** : il réutilise `data_loader`, `preprocessing`, `evaluation` et les modèles tels quels.
Les résultats sont identiques à ceux de `run_experiments.py` (mêmes graines, même échantillonnage de neurones).

## Étapes

```bash
# 0. Une seule fois, quand TOUTES les sessions sont extraites dans data/preprocessed/objectif1/
python -m src.objectif1.cluster.prepare          # -> results/objectif1/cluster_config.json
python -m src.objectif1.cluster.run_job --list   # numéros des sessions (0..N-1)

# 1. Calcul, en local (une session) ...
python -m src.objectif1.cluster.run_job --model rf --session-index 0 --tirages 1-2 --n-cpus 6

# ... ou sur SLURM (une tâche par session). Créer d'abord le dossier logs/ (SLURM ne le crée pas).
mkdir -p logs
sbatch --array=0-35 src/objectif1/cluster/submit_array.sh rf_analysis 1-5
sbatch --array=0-35 src/objectif1/cluster/submit_array.sh rf 6-20
sbatch --array=0-35 src/objectif1/cluster/submit_array.sh mlp

# 2. Fusion (à relancer autant de fois que voulu, même si tout n'est pas fini)
python -m src.objectif1.cluster.merge             # -> results/objectif1/final/
```

## Ce qui est garanti

| Problème | Solution |
|---|---|
| `n_min` change quand on ajoute des sessions | figé une fois dans `cluster_config.json` ; `prepare` refuse de l'écraser si les données ont changé |
| Deux tâches qui écrivent le même fichier | un fichier par (modèle, session, tirage) dans `results/objectif1/raw/` |
| Tâche coupée par la limite de temps | relancer la même commande : les tirages déjà écrits sont sautés ; écriture atomique (pas de fichier à moitié écrit) |
| `n_jobs=-1` prend tous les cœurs du nœud | plafonné aux cœurs alloués (`--n-cpus` ou `SLURM_CPUS_PER_TASK`) |
| Comparer Ctrl / KO, J1 / J13 | `merge` ajoute les colonnes `group`, `mouse`, `spot`, `day` à partir du nom de session. **Le groupe n'apparaît que si le nom des `.npz` le contient** (ex. `ko_mouse1382_spot1_D1`) |
| Savoir ce qui manque | `final/completeness.csv` : tirages faits / attendus par (modèle, session) |

`rf_analysis` (importance + courbe top-k, tirages 1-5) produit aussi les scores rf de ces tirages :
il suffit de lancer `rf` sur les tirages 6-20, `merge` réunit les deux dans `scores_rf.csv`.

## À faire avant le vrai lancement

- Fixer l'environnement : Python 3.11 et versions exactes (`pip freeze > requirements-lock.txt` une fois que tout marche).
- Un essai court sur la grappe (`--tirages 1-2`) pour ajuster `--time`, `--mem`, `--cpus-per-task` dans `submit_array.sh`
  à partir de la colonne `seconds`.
- Accès : grappes de l'Alliance / Calcul Québec via le compte d'allocation du professeur (`--account=def-...`).
