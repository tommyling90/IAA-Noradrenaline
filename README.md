# Décoder l’apprentissage moteur dans le cortex, avec et sans noradrénaline 

Machine-learning project using experimental data related to noradrenaline.

Python 3.11 required.

## Project structure

```text
IAA-noradrenaline/
├── data/
│   ├── raw/                 # Original experimental data (not tracked by Git)
│   │   ├── ctrl/
│   │   │   └── 1387/
│   │   │       └── Spot 1/
│   │   │           ├── D1_lever.npy
│   │   │           └── D1_2PHData.npy
│   │   └── 1a_ko/
│   │       └── 1382/
│   │           └── Spot 2/
│   │               ├── D2_lever.npy
│   │               └── D2_2PHData.npy
│   └── processed/           # Generated/processed data (not tracked by Git)
├── notebooks/               # Data exploration and experiments
├── src/                     # Preprocessing and modeling code
├── results/                 # Evaluation results and figures
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Create and activate a venv
```bash
python3 -m venv .venv
source .venv/bin/activate
```
For Windows:
```bash
.venv\Scripts\activate
```

Install the required dependencies
```bash
python -m pip install -r requirements.txt
```

## Data setup

1. Download the experimental data folders shared by the team (e.g., `ctrl/` and `1a_ko/`) from OneDrive.
2. Place these folders inside **`data/raw/`**.
3. **Preserve the original subfolder structure and `.npy` filenames** (subject ID, spot, day, etc.).

Example path: `data/raw/ctrl/1387/Spot 1/D1_lever.npy`.

Raw experimental data should stay on your computer/shared drive and **must not be committed to GitHub**.

Run the `exploration.ipynb` code to make sure the data can be read.

## Workflow for Objective 1:
```bash
Notebook: extract_data
    ↓
Save raw fluo + lever_2p to .npz #these 2 steps are already executed by notebook and data saved into data/preprocessed/objectif1
    ↓
data_loader.py #only functions here
    ├── Load sessions
    └── Find minimum number of neurons
    ↓
preprocessing.py #only functions here
    ├── Average 5 lever positions (nanmean)
    ├── Sample 80% × min_neurons
    └── Construct temporal features (t ± 3)
    ↓
evaluation.py
    ├── 5-fold outer CV
    ├── 3-fold inner CV
    └── Train / predict / evaluate #all steps until here should be shared by all ML methods
           ↓
    normalization/methods.py # normalize AFTER the fold! To prevent training data leakage
    ├── standard
    └── none
           ↓
    models/
    ├── svr.py
    └── ridge.py
```
### Pour tester sur Objectif 1, exécuter

`python -m src.objectif1.run_experiments --models your_model_name --normalisation your_norm_method`.
Noter que l'argument `--models` permet une liste de modèles (e.g. `ridge svr`).

Modèles disponibles : `ridge`, `svr`, `rf` (forêt aléatoire), `mlp` (perceptron multicouche, à lancer avec `--normalisation standard`, la valeur par défaut). Pour en ajouter un : créer `src/objectif1/models/<nom>.py` avec une fonction `build()` qui renvoie `(estimateur, grille)`, puis l'ajouter au dictionnaire `MODELS` de `run_experiments.py`.

Par défaut, les scores sont écrits dans `results/objectif1/scores.csv` comme avant. Avec `--split-by-model`, chaque modèle a son propre fichier `scores_<modèle>.csv` (lancer un modèle n'écrase plus les autres).
Options de test rapide : `--max-sessions 1 --tirages 2 --suffix _test`. Options pour compléter des tirages : `--first-tirage 6` (tirages 6 à 20).

Pour le calcul complet sur grappe (toutes les sessions, une tâche par session et par modèle), voir `src/objectif1/cluster/README.md`.

### Analyses de la forêt aléatoire (importance des neurones, k pour 90 % du R²)

`python -m src.objectif1.rf_analysis --tirages 5`

- `rf_importance.csv` : importance par permutation de chaque neurone (ses 7 colonnes t-3..t+3 permutées ensemble), calculée sur les blocs de validation internes.
- `rf_k_curve.csv` : R² hors-pli avec les k neurones les plus importants.
- `rf_k90.csv` : plus petit k atteignant 90 % du R² obtenu avec tous les neurones (NaN si ce R² est ≤ 0).

Le classement des neurones utilisé dans un pli externe ne voit jamais le bloc test de ce pli (pas de fuite).
- `rf_importance_stability.csv` : par neurone, nombre de tirages où il apparaît, importance et rang moyens, fraction des tirages où il est dans le top 10.
- `scores_rf_analysis.csv` : scores de la forêt pour ces tirages, au même format que `scores_rf.csv` (mêmes graines, donc mêmes neurones).

Pour ne pas recalculer ces tirages, compléter seulement les suivants :
`python -m src.objectif1.run_experiments --models rf --first-tirage 6 --split-by-model` (tirages 6 à 20, dans `scores_rf.csv`).

Note : `evaluate_model` réentraîne maintenant le meilleur modèle avec `n_jobs=-1` quand le régresseur le permet (forêt). Aucun changement pour Ridge/SVR.

### Figures de comparaison (Objectif 1)

`python -m src.objectif1.plots` lit les résultats (`results/objectif1/final/` produit par `cluster.merge` s'il existe, sinon les `scores*.csv` / `rf_*.csv` locaux) et écrit dans `results/objectif1/figures/` :

| Figure | Question |
|---|---|
| `1_modeles.png` | Quel modèle décode le mieux ? (R² et corrélation, 1 point = 1 session) |
| `2_gain_vs_ridge.png` | Combien de sessions où chaque modèle non linéaire bat Ridge ? |
| `3_apprentissage_r2.png` | Le R² augmente-t-il entre début (J1-J4) et fin (J13/J14) ? Ctrl vs KO |
| `4_delta_apprentissage.png` | ΔR² (fin − début) par champ, groupe et modèle |
| `5_rf_courbe_k.png`, `6_rf_k90.png` | Forêt : combien de neurones pour 90 % du R², et évolution avec l'apprentissage |
| `7_rf_concentration.png` | Forêt : l'information se concentre-t-elle sur moins de neurones ? |
| `8_hasard.png` | Ridge fait-il mieux que le hasard (levier décalé circulairement) ? session par session |
| `9_appuis_modeles.png`, `10_appuis_apprentissage.png` | Mêmes questions que 1 et 3, autour des appuis (−1 s, +2 s) |
| `11_ridge_profil.png`, `12_ridge_avant_apres.png` | Ridge : l'activité informative précède-t-elle le levier ? évolution avec l'apprentissage |
| `13_traces_exemple.png` | Levier réel vs prédit (exemple pour poster) |
| `stats_objectif1.csv` | Tests : fin vs début (Wilcoxon apparié), Δ Ctrl vs KO (Mann-Whitney), modèle vs Ridge, hasard |

Options : `--source local --suffix _test` pour les fichiers de test. Les groupes Ctrl/KO sont lus dans le nom de session (ex. `ko_mouse1382_spot1_D1`) ; sinon ils apparaissent en gris « Groupe ? ». Les paires début/fin associent J1↔J13 et J2↔J14 d'un même champ (souris + spot).

## Lancer tout l'Objectif 1 (32 sessions)

1. Extraire les sessions : données brutes dans `data/raw/<groupe>/<souris>/<Spot N>/`, puis exécuter `notebooks/extract_data_obj_1.ipynb` (écrit les 32 `.npz` dans `data/preprocessed/objectif1/`, dossier non suivi par git : le copier tel quel sur une autre machine).
2. Tout lancer en repartant de zéro :
   ```bash
   FRESH=1 bash src/objectif1/run_all.sh                       # portable : une tâche à la fois
   FRESH=1 PARALLEL=4 N_CPUS=8 bash src/objectif1/run_all.sh   # serveur 32 fils : 4 tâches de 8 cœurs
   ```
   Interrompu ? relancer la même commande **sans** `FRESH=1` : les tirages finis sont sautés.
   Options : `MODELS="ridge rf"` (sous-ensemble), `TIRAGES=1-5` (moins de tirages, mêmes graines).
   Temps mesurés par tirage sur un portable 12 fils (133 neurones) : Ridge 20 s, SVR 300 s ; forêt ~70 s (+ ~240 s pour les tirages 1-5 avec analyses), MLP ~400 s.
3. Résultats : `results/objectif1/final/` (tableaux) et `results/objectif1/figures/` (figures).

## Workflow for Objective 2:
```bash
Notebook: exploration_obj2
    ↓
data_loader.py #only functions here
    ├── Load sessions from data/raw/ (ctrl/ and 1a ko/)
    ├── Extract trials from trial_matrix (hit/miss only, exclude early_press)
    └── Find minimum number of neurons across all sessions
    ↓
preprocessing.py #only functions here
    ├── Sample 80% × min_neurons (20 random draws)
    ├── Flatten trials (n_trials, n_neurons × n_frames)
    └── Compute class weights (imbalanced hit/miss ratio)
    ↓
evaluation.py
    ├── 5-fold consecutive CV (no random split — adjacent trials are similar)
    ├── Class weighting at training time
    ├── Train / predict / evaluate
    └── 100 permutations for chance level
           ↓
    normalization/
    └── standardize AFTER the fold! To prevent data leakage
           ↓
    models/
    ├── svm_linear.py      # LinearSVC + CalibratedClassifierCV (Levy et al. 2020)
    ├── logistic_l2.py     # Logistic Regression L2 (probabilistic linear baseline)
    ├── logistic_lowrank.py # Low-rank logistic (TruncatedSVD + LR, reduces overfitting)
    └── svm_rbf_pca.py     # SVM RBF after PCA (non-linear boundary in reduced space)
```

### Pour tester sur Objectif 2, exécuter

`python -m src.objectif2.run_experiments --models svm_linear logistic_l2 logistic_lowrank svm_rbf_pca --n_draws 20 --n_perm 100 --normalisation standard`

Noter que l'argument `--models` permet une liste de modèles (e.g. `svm_linear logistic_l2`).

Résultats sauvegardés dans `results/objectif2/` sous format JSON.