#!/bin/bash
set -e

cd "$(dirname "$0")"

mkdir -p logs

LOG="logs/hyperspectral_$(date +%Y%m%d_%H%M%S).log"

DATASETS="indian_pines_c01 indian_pines_c02 indian_pines_c03 indian_pines_c04 indian_pines_c05 indian_pines_c06 indian_pines_c07 indian_pines_c08 indian_pines_c09 indian_pines_c10 indian_pines_c11 indian_pines_c12 indian_pines_c13 indian_pines_c14 indian_pines_c15 indian_pines_c16 salinas_c01 salinas_c02 salinas_c03 salinas_c04 salinas_c05 salinas_c06 salinas_c07 salinas_c08 salinas_c09 salinas_c10 salinas_c11 salinas_c12 salinas_c13 salinas_c14 salinas_c15 salinas_c16 pavia_university_c01 pavia_university_c02 pavia_university_c03 pavia_university_c04 pavia_university_c05 pavia_university_c06 pavia_university_c07 pavia_university_c08 pavia_university_c09 ksc_c01 ksc_c02 ksc_c03 ksc_c04 ksc_c05 ksc_c06 ksc_c07 ksc_c08 ksc_c09 ksc_c10 ksc_c11 ksc_c12 ksc_c13"

nohup python -u src/artigo2/run_all_experiments.py \
    --preset hyperspectral \
    --datasets $DATASETS \
    --methods hopfield_pooling attention_mil \
    --epochs 80 \
    > "$LOG" 2>&1 &

echo $! > logs/pid_hyperspectral.txt
echo "Rodando em background. PID: $(cat logs/pid_hyperspectral.txt)"
echo "Log: $LOG"
echo ""
echo "Acompanhar progresso:  tail -f $LOG"
echo "Experimentos prontos:  find results/ -name final_metrics.json | wc -l"
echo "Parar:                 kill \$(cat logs/pid_hyperspectral.txt)"
