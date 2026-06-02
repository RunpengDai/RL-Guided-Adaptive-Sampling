#!/bin/bash

# ============================================================
# Training sweep for CoTEnv (multi-sample action space)
# Two penalty dimensions: penalty_time and penalty_compute
# Multiple seeds per setting for statistical confidence intervals
# ============================================================
#  0.001 0.002 0.003 0.005 0.01 0.02 0.05
PENALTY_TIME=(0)
PENALTY_COMPUTE=(0.0005 0.0002)
SEEDS=(0 1 2 3 4 5)  # leave empty to auto-discover all seed dirs

# WANDB_FLAG="--use_wandb"  # comment this line to disable wandb
FORCE_RETRAIN=1  # uncomment to retrain even if final_model.zip already exists

# Training Configuration
TRAIN_DATA=(dapo)
EVAL_DATA=(dapo)
MODEL="qwen3-4b-instruct"

# Mirror train.py's path layout:
#   models/{train_dataset_tag}_{train_model_tag}/pt{PT}_pc{PC}/seed{SEED}/final_model.zip
# Tags are lowercase, list-joined by '_' (see utils._safe_tag).
_join_lower() {
    local IFS=_; local s="$*"; echo "${s,,}"
}
TRAIN_TAG=$(_join_lower "${TRAIN_DATA[@]}")
MODEL_TAG=$(_join_lower "$MODEL")
MODEL_GROUP="${TRAIN_TAG}_${MODEL_TAG}"

echo "Submitting training jobs..."
echo "  penalty_time:    ${PENALTY_TIME[*]}"
echo "  penalty_compute: ${PENALTY_COMPUTE[*]}"
echo "  seeds:           ${SEEDS[*]}"
echo "  model_group:     ${MODEL_GROUP}"

job_idx=0
skipped=0
for SEED in "${SEEDS[@]}"; do
    for PT in "${PENALTY_TIME[@]}"; do
        for PC in "${PENALTY_COMPUTE[@]}"; do
            # train.py formats PT/PC with %g, so strip trailing zeros the same way
            PT_TAG=$(awk -v v="$PT" 'BEGIN{printf "%g", v}')
            PC_TAG=$(awk -v v="$PC" 'BEGIN{printf "%g", v}')
            FINAL="models/${MODEL_GROUP}/pt${PT_TAG}_pc${PC_TAG}/seed${SEED}/final_model.zip"

            if [ -z "${FORCE_RETRAIN-}" ] && [ -f "$FINAL" ]; then
                echo "  [skip] already trained: $FINAL"
                skipped=$((skipped + 1))
                continue
            fi

            echo "  [$job_idx] seed=$SEED penalty_time=$PT  penalty_compute=$PC"
            python train.py \
                --train_dataset "${TRAIN_DATA[@]}" \
                --eval_dataset "${EVAL_DATA[@]}" \
                --train_model "$MODEL" \
                --eval_model "$MODEL" \
                --penalty_time $PT \
                --penalty_compute $PC \
                --seed $SEED \
                --steps 1000000 \
                ${WANDB_FLAG-} &

            job_idx=$((job_idx + 1))
        done
    done
done

echo "Launched ${job_idx} job(s); skipped ${skipped} already-trained run(s)."

wait
echo "All training jobs completed."