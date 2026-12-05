#!/bin/bash
# Objectif 1 : tout le calcul, sur TOUTES les sessions de data/preprocessed/objectif1/, puis fusion et figures.
#
# Usage (depuis la racine du dépôt, venv activé) :
#   bash src/objectif1/run_all.sh                      # tout : ridge, svr, rf (+ analyses), mlp
#   MODELS="ridge rf" bash src/objectif1/run_all.sh    # seulement certains modèles
#   FRESH=1 bash src/objectif1/run_all.sh              # nouvelles données : efface les anciens résultats et recommence
#   N_CPUS=6 bash src/objectif1/run_all.sh             # limiter le nombre de cœurs
#   PARALLEL=4 N_CPUS=8 bash src/objectif1/run_all.sh  # gros serveur : 4 tâches (session, modèle) à la fois, 8 cœurs chacune
#   TIRAGES=1-5 MODELS="svr mlp" bash ...               # moins de tirages pour les modèles lents (défaut 1-20)
#   CHANCE=1-20                                         # décalages circulaires pour le hasard (Ridge) ; CHANCE=0 : aucun
#
# Peut être interrompu (Ctrl+C, coupure) et relancé : les tirages déjà calculés sont sautés.
# Sur une grappe SLURM, utiliser plutôt src/objectif1/cluster/submit_array.sh (une tâche par session).
set -euo pipefail
cd "$(dirname "$0")/../.."

MODELS="${MODELS:-ridge svr rf mlp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

if [ "${FRESH:-0}" = "1" ]; then
    echo ">> FRESH=1 : suppression des anciens résultats (raw/, final/, cluster_config.json)"
    rm -rf results/objectif1/raw results/objectif1/final results/objectif1/cluster_config.json
fi

if [ ! -f results/objectif1/presses.csv ] && [ -d data/raw ]; then
    echo ">> Instants des appuis (données brutes -> results/objectif1/presses.csv)"
    python -m src.objectif1.extract_presses
fi

echo ">> 0. Configuration commune (n_min, ordre des sessions)"
python -m src.objectif1.cluster.prepare
N=$(python -m src.objectif1.cluster.run_job --list | wc -l)
echo ">> $N sessions, modèles : $MODELS"

# Liste des tâches « modèle session tirages », puis exécution PARALLEL à la fois (1 par défaut = séquentiel).
# La forêt est coupée en deux : tirages 1-5 avec les analyses (importance, courbe top-k ; donne aussi le score rf),
# tirages 6-20 score seul.
TIRAGES="${TIRAGES:-1-20}"
CHANCE="${CHANCE:-1-20}"
jobs_list() {
    if [ "$CHANCE" != "0" ]; then      # hasard en premier : rapide (≈ Ridge)
        for ((i = 0; i < N; i++)); do echo "ridge_chance $i $CHANCE"; done
    fi
    for model in $MODELS; do
        for ((i = 0; i < N; i++)); do
            if [ "$model" = "rf" ]; then
                echo "rf_analysis $i 1-5"
                [ "$TIRAGES" = "1-5" ] || echo "rf $i 6-${TIRAGES#*-}"
            else
                echo "$model $i $TIRAGES"
            fi
        done
    done
}
export N_CPUS_FLAG="${N_CPUS:+--n-cpus $N_CPUS}"
jobs_list | xargs -P "${PARALLEL:-1}" -L 1 bash -c \
    'python -m src.objectif1.cluster.run_job --model "$0" --session-index "$1" --tirages "$2" $N_CPUS_FLAG' \
    || echo "!! Certaines tâches ont échoué : relancer le script (les tirages finis sont sautés), voir final/completeness.csv"

echo ">> Fusion"
python -m src.objectif1.cluster.merge
echo ">> Figures"
python -m src.objectif1.plots --source final
python -m src.objectif1.validation_curve_ridge --tirages 3
echo ">> Terminé : results/objectif1/final/ et results/objectif1/figures/"
