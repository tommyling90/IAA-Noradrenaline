#!/bin/bash
# Objectif 1 : tout le calcul, sur TOUTES les sessions de data/preprocessed/objectif1/, puis fusion et figures.
#
# Usage (depuis la racine du dépôt, venv activé) :
#   bash src/objectif1/run_all.sh                      # tout : ridge, svr, rf (+ analyses), mlp
#   MODELS="ridge rf" bash src/objectif1/run_all.sh    # seulement certains modèles
#   FRESH=1 bash src/objectif1/run_all.sh              # nouvelles données : efface les anciens résultats et recommence
#   N_CPUS=6 bash src/objectif1/run_all.sh             # limiter le nombre de cœurs
#
# Peut être interrompu (Ctrl+C, coupure) et relancé : les tirages déjà calculés sont sautés.
# Sur une grappe SLURM, utiliser plutôt src/objectif1/cluster/submit_array.sh (une tâche par session).
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS="${MODELS:-ridge svr rf mlp}"
N_CPUS_ARG=()
[ -n "${N_CPUS:-}" ] && N_CPUS_ARG=(--n-cpus "$N_CPUS")
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

if [ "${FRESH:-0}" = "1" ]; then
    echo ">> FRESH=1 : suppression des anciens résultats (raw/, final/, cluster_config.json)"
    rm -rf results/objectif1/raw results/objectif1/final results/objectif1/cluster_config.json
fi

echo ">> 0. Configuration commune (n_min, ordre des sessions)"
python -m src.objectif1.cluster.prepare
N=$(python -m src.objectif1.cluster.run_job --list | wc -l)
echo ">> $N sessions, modèles : $MODELS"

for model in $MODELS; do
    for ((i = 0; i < N; i++)); do
        if [ "$model" = "rf" ]; then
            # Tirages 1-5 : forêt + importance + courbe top-k (donne aussi le score rf) ; 6-20 : score seul
            python -m src.objectif1.cluster.run_job --model rf_analysis --session-index "$i" --tirages 1-5 "${N_CPUS_ARG[@]}"
            python -m src.objectif1.cluster.run_job --model rf --session-index "$i" --tirages 6-20 "${N_CPUS_ARG[@]}"
        else
            python -m src.objectif1.cluster.run_job --model "$model" --session-index "$i" "${N_CPUS_ARG[@]}"
        fi
    done
done

echo ">> Fusion"
python -m src.objectif1.cluster.merge
echo ">> Figures"
python -m src.objectif1.plots --source final
python -m src.objectif1.validation_curve_ridge --tirages 3
echo ">> Terminé : results/objectif1/final/ et results/objectif1/figures/"
