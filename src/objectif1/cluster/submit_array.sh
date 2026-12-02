#!/bin/bash
# Tableau de tâches SLURM : une tâche par session pour UN modèle.
#
# Avant (une seule fois, sur le nœud de connexion) :
#   python -m src.objectif1.cluster.prepare                 # fige n_sample + ordre des sessions
#   python -m src.objectif1.cluster.run_job --list          # N sessions -> indices 0..N-1
#
# Lancer (depuis la racine du dépôt) :
#   sbatch --array=0-35 src/objectif1/cluster/submit_array.sh rf_analysis 1-5
#   sbatch --array=0-35 src/objectif1/cluster/submit_array.sh rf 6-20
#   sbatch --array=0-35 src/objectif1/cluster/submit_array.sh mlp
#   sbatch --array=0-35 src/objectif1/cluster/submit_array.sh ridge
#   sbatch --array=0-35 src/objectif1/cluster/submit_array.sh svr
# Une tâche coupée par la limite de temps : relancer la même commande, les tirages faits sont sautés.
# Ensuite : python -m src.objectif1.cluster.merge
#
# Ressources : À AJUSTER après un premier essai court (colonne "seconds" des fichiers raw/).
# Les valeurs ci-dessous sont des points de départ, pas des mesures sur la grappe.
#SBATCH --job-name=obj1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/obj1_%x_%A_%a.out
# Sur les grappes de l'Alliance, il faut aussi un compte d'allocation :
##SBATCH --account=def-NOMDUPROF

set -euo pipefail
MODEL="${1:?usage: sbatch --array=0-N submit_array.sh <modele> [tirages]}"
TIRAGES="${2:-}"

# Environnement : adapter (ex. Alliance : module load python/3.11 ; virtualenv créé à l'avance)
# module load python/3.11
source .venv/bin/activate

# Pas de parallélisme caché en plus de joblib : chaque worker utilise 1 thread BLAS,
# joblib (n_jobs=-1) est plafonné au nombre de cœurs alloués via LOKY_MAX_CPU_COUNT (run_job --n-cpus).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

ARGS=(--model "$MODEL" --session-index "$SLURM_ARRAY_TASK_ID" --n-cpus "$SLURM_CPUS_PER_TASK")
[ -n "$TIRAGES" ] && ARGS+=(--tirages "$TIRAGES")
python -m src.objectif1.cluster.run_job "${ARGS[@]}"
