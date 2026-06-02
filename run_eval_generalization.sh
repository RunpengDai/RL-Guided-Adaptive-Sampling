#!/bin/bash

# ============================================================
# Cross-model generalization study.
# For a fixed EVAL_MODEL (and its eval datasets) compare RL adapters
# trained on DIFFERENT base models (TRAIN_MODELS).
#
# Phase 1: run evaluate_scaling.py once per TRAIN_MODEL with
#          --train_model=TM --eval_model=EVAL_MODEL.  Each run writes
#          its own figures dir + scaling_results_final.csv.
#          (When TRAIN == EVAL the in-distribution run is reused.)
# Phase 2: call plot_generalization.py to overlay all train-model
#          curves on one figure, with one shared set of baselines.
# ============================================================

# --- Eval targets (one row per model in the final figure) ---
EVAL_MODELS=("gpt-4.1-nano" "qwen3-4b-instruct")
EVAL_DATASETS="aime24 aime25"

# --- Train models to compare (one curve per entry) ---
TRAIN_MODELS=("qwen3-0.6b" "qwen3-4b-instruct" "gpt-4.1-nano")

# --- Per-model penalty sweep ---
# For each train model, define PENALTY_TIME_<safe> and PENALTY_COMPUTE_<safe>
# where <safe> is the model name with '-' and '.' replaced by '_'.
# If a model-specific array is absent, the DEFAULT arrays are used.
PENALTY_TIME_DEFAULT=(0)
PENALTY_COMPUTE_DEFAULT=(0.005 0.0075 0.015 0.02 0.03)

PENALTY_TIME_qwen3_0_6b=(0)
PENALTY_COMPUTE_qwen3_0_6b=(0.005 0.0075 0.015 0.02 0.03)

PENALTY_TIME_qwen3_4b_instruct=(0)
PENALTY_COMPUTE_qwen3_4b_instruct=(0.001 0.005 0.0075 0.015 0.02 0.03)

PENALTY_TIME_gpt_4_1_nano=(0)
PENALTY_COMPUTE_gpt_4_1_nano=(0.005 0.0075 0.015 0.02 0.03)

SEEDS=(0 1 2 3 4)   # leave empty to auto-discover all seed dirs

BASE="models"
MAX_STEPS=32
NUM_SEEDS=100
NUM_WORKERS=64
CHECKPOINT_PARALLEL=64
OUTPUT_PREFIX="scaling"
USE_RL_CACHE_FLAG="--use_rl_cache"             # comment out to force re-eval
HIDE_PARAM_LABELS_FLAG="--hide_param_labels"   # comment out to show tiny labels

# Output figure for plot_generalization.py
GEN_FIG_DIR="figures/generalization"
GEN_PREFIX="generalization"

# ------------------------------------------------------------
# Build seed directory list
# ------------------------------------------------------------
if [ ${#SEEDS[@]} -eq 0 ]; then
    SEED_DIRS=("seed*")
else
    SEED_DIRS=()
    for S in "${SEEDS[@]}"; do
        SEED_DIRS+=("seed${S}")
    done
fi

# ------------------------------------------------------------
# Phase 1: per (eval model, train model) -> populate results CSVs
# ------------------------------------------------------------
for EM in "${EVAL_MODELS[@]}"; do
for TM in "${TRAIN_MODELS[@]}"; do
    echo
    echo "############################################################"
    echo "## Train=${TM}  Eval=${EM}"
    echo "############################################################"

    MODEL_SUBFOLDER="dapo_${TM}"
    # Resolve per-model penalty arrays (fall back to DEFAULT).
    TM_SAFE="${TM//-/_}"
    TM_SAFE="${TM_SAFE//./_}"
    pt_var="PENALTY_TIME_${TM_SAFE}[@]"
    pc_var="PENALTY_COMPUTE_${TM_SAFE}[@]"
    if [ -n "${!pt_var+x}" ]; then
        PT_LIST=("${!pt_var}")
    else
        PT_LIST=("${PENALTY_TIME_DEFAULT[@]}")
    fi
    if [ -n "${!pc_var+x}" ]; then
        PC_LIST=("${!pc_var}")
    else
        PC_LIST=("${PENALTY_COMPUTE_DEFAULT[@]}")
    fi

    RL_MODELS=()
    for PT in "${PT_LIST[@]}"; do
        for PC in "${PC_LIST[@]}"; do
            run_dir="${BASE}/${MODEL_SUBFOLDER}/pt${PT}_pc${PC}"
            for SD in "${SEED_DIRS[@]}"; do
                for candidate in \
                    ${run_dir}/${SD}/best/best_model.zip \
                    ${run_dir}/${SD}/best/best_model \
                    ${run_dir}/${SD}/final_model.zip \
                    ${run_dir}/${SD}/final_model; do
                    [ -f "$candidate" ] && RL_MODELS+=("$candidate")
                done
            done
            # legacy layout (no seed dir)
            for candidate in \
                ${run_dir}/best/best_model.zip \
                ${run_dir}/best/best_model \
                ${run_dir}/final_model.zip \
                ${run_dir}/final_model; do
                [ -f "$candidate" ] && RL_MODELS+=("$candidate")
            done
        done
    done

    if [ ${#RL_MODELS[@]} -eq 0 ]; then
        echo "  [skip] no RL checkpoints found under ${BASE}/${MODEL_SUBFOLDER}/"
        continue
    fi
    echo "  Found ${#RL_MODELS[@]} checkpoints."

    python evaluate_scaling.py \
        --eval_dataset $EVAL_DATASETS \
        --eval_model "$EM" \
        --train_model "$TM" \
        --max_steps $MAX_STEPS \
        --models_root "$BASE" \
        --model_subfolder "$MODEL_SUBFOLDER" \
        --rl_models "${RL_MODELS[@]}" \
        --output_prefix "$OUTPUT_PREFIX" \
        --num_seeds $NUM_SEEDS \
        --num_workers $NUM_WORKERS \
        --deterministic \
        --checkpoint_parallel $CHECKPOINT_PARALLEL \
        ${HIDE_PARAM_LABELS_FLAG-} \
        ${USE_RL_CACHE_FLAG-}

    # Per-model scaling figures from the results CSV evaluate just wrote.
    python plot/plot_scaling.py \
        --eval_dataset $EVAL_DATASETS \
        --eval_model "$EM" \
        --train_model "$TM" \
        --output_prefix "$OUTPUT_PREFIX" \
        --ckpt final \
        ${HIDE_PARAM_LABELS_FLAG-}
done  # TM
done  # EM

# ------------------------------------------------------------
# Phase 2: overlay all train models on one plot
# ------------------------------------------------------------
echo
echo "############################################################"
echo "## Overlay plot -> ${GEN_FIG_DIR}/"
echo "############################################################"

python plot/plot_generalization.py \
    --eval_models "${EVAL_MODELS[@]}" \
    --eval_dataset $EVAL_DATASETS \
    --train_models "${TRAIN_MODELS[@]}" \
    --figures_root figures \
    --results_csv "${OUTPUT_PREFIX}_results_final.csv" \
    --out_dir "$GEN_FIG_DIR" \
    --out_prefix "$GEN_PREFIX"
