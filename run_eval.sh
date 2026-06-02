#!/bin/bash

# ============================================================
# Evaluate RL models on Scaling frontier
# Filter by PENALTY_TIME / PENALTY_COMPUTE grid.
# Discovers both best and final checkpoints; plots separately.
# ============================================================

# --- Penalty sweep (edit to match your training runs) ---
PENALTY_TIME=(0)
PENALTY_COMPUTE=(0.001 0.005 0.0075 0.015 0.02 0.03 0.04)
SEEDS=(0 2 3 4 5)  # leave empty to auto-discover all seed dirs

# --- Configuration ---
# TRAIN_MODEL: which model's CoT pool the RL policy was trained on.
#              This controls model discovery (models/dapo_${TRAIN_MODEL}/...).
# EVAL_MODEL:  which model's CoT pool to evaluate on.
# Setting them equal is the standard in-distribution eval; setting them
# different runs a cross-model generalization study. Caches and figures are
# tagged separately so the two never collide.
TRAIN_MODEL="qwen3-0.6b"  # controls which models are discovered by the script
EVAL_MODEL="qwen3-0.6b"
MODEL="$EVAL_MODEL"          # legacy alias used by a few variables below
BASE="models"
MODEL_SUBFOLDER="dapo_${TRAIN_MODEL}"
EVAL_DATASETS="aime24 aime25"
NUM_SEEDS=100
NUM_WORKERS=64           # baseline phase: parallel eval seeds per param
CHECKPOINT_PARALLEL=64   # RL phase: parallel checkpoints (each uses 1 worker)
OUTPUT_PREFIX="scaling"
USE_RL_CACHE_FLAG="--use_rl_cache"   # comment this line to force re-evaluation
HIDE_PARAM_LABELS_FLAG="--hide_param_labels"  # uncomment to hide tiny parameter annotations

# Label / decoding mode for downstream cache lookups. Must match what the
# eval pass writes (LABEL_MODES=['real'] and stochastic by default).
LABEL="real"
# DETERMINISTIC_FLAG="--deterministic"  # uncomment if eval is run with --deterministic

# --- Discover models matching the penalty grid ---
RL_MODELS=()
# Build list of seed subdir names (e.g. seed0 seed1 ...) or fall back to a glob.
if [ ${#SEEDS[@]} -eq 0 ]; then
    SEED_DIRS=("seed*")
else
    SEED_DIRS=()
    for S in "${SEEDS[@]}"; do
        SEED_DIRS+=("seed${S}")
    done
fi
for PT in "${PENALTY_TIME[@]}"; do
    for PC in "${PENALTY_COMPUTE[@]}"; do
        run_dir="${BASE}/${MODEL_SUBFOLDER}/pt${PT}_pc${PC}"
        if [ "$PC" \< "0" ] && [ "$PT" \< "0" ]; then
            continue
        fi
        # Collect both best and final checkpoints across all matching seed dirs.
        # Also support legacy layouts without a seed dir.
        for SD in "${SEED_DIRS[@]}"; do
            for candidate in \
                ${run_dir}/${SD}/best/best_model.zip \
                ${run_dir}/${SD}/best/best_model \
                ${run_dir}/${SD}/final_model.zip \
                ${run_dir}/${SD}/final_model; do
                if [ -f "$candidate" ]; then
                    RL_MODELS+=("$candidate")
                fi
            done
        done
        for candidate in \
            ${run_dir}/best/best_model.zip \
            ${run_dir}/best/best_model \
            ${run_dir}/final_model.zip \
            ${run_dir}/final_model; do
            if [ -f "$candidate" ]; then
                RL_MODELS+=("$candidate")
            fi
        done
    done
done

# --- Manually add extra checkpoints (e.g. constrained PPO) ---
EXTRA_MODELS=(
)

for m in "${EXTRA_MODELS[@]}"; do
    [ -f "$m" ] && RL_MODELS+=("$m")
done

if [ ${#RL_MODELS[@]} -eq 0 ]; then
    echo "No RL models found; running baseline-only evaluation."
else
    echo "Found ${#RL_MODELS[@]} RL models:"
    for m in "${RL_MODELS[@]}"; do echo "  $m"; done
fi

RL_MODELS_ARGS=()
if [ ${#RL_MODELS[@]} -gt 0 ]; then
    RL_MODELS_ARGS=(--rl_models "${RL_MODELS[@]}")
fi

python evaluate_scaling.py \
    --eval_dataset $EVAL_DATASETS \
    --eval_model "$EVAL_MODEL" \
    --train_model "$TRAIN_MODEL" \
    --max_steps 32 \
    --models_root "$BASE" \
    --model_subfolder "$MODEL_SUBFOLDER" \
    "${RL_MODELS_ARGS[@]}" \
    --output_prefix "$OUTPUT_PREFIX" \
    --num_seeds $NUM_SEEDS \
    --num_workers $NUM_WORKERS \
    --deterministic \
    --checkpoint_parallel $CHECKPOINT_PARALLEL \
    ${HIDE_PARAM_LABELS_FLAG-} \
    ${USE_RL_CACHE_FLAG-}

# --- Plot the scaling frontier from the results CSV evaluate just wrote ---
python plot/plot_scaling.py \
    --eval_dataset $EVAL_DATASETS \
    --eval_model "$EVAL_MODEL" \
    --train_model "$TRAIN_MODEL" \
    --output_prefix "$OUTPUT_PREFIX" \
    --ckpt final \
    ${HIDE_PARAM_LABELS_FLAG-}

# # ============================================================
# # Per-question compute vs. pool-difficulty scatter.
# # For each (dataset, penalty setting, ckpt): one PNG with avg_compute vs
# # pool_entropy and avg_compute vs pool_accuracy (per-question, averaged
# # across train+eval seeds). Requires the *new* 8-tuple cache format;
# # delete stale caches and rerun eval for any setting that is skipped.
# # ============================================================
# PER_Q_OUT_DIR="per_question_scatter"
# LABEL="real"
# # The eval above already passes --deterministic, so the caches use the
# # 'det' tag; mirror that here.
# DETERMINISTIC_FLAG="--deterministic"

# echo "==> Per-question scatter plots -> ${PER_Q_OUT_DIR}/"
# python plot/per_question_scatter.py \
#     --cache_dir cache_scaling \
#     --data_path data/processed_cot_pool.pkl \
#     --dataset $EVAL_DATASETS \
#     --model "$EVAL_MODEL" \
#     --train_model "$TRAIN_MODEL" \
#     --num_seeds $NUM_SEEDS \
#     --max_steps 32 \
#     --label "$LABEL" \
#     --ckpt best final \
#     --out_dir "$PER_Q_OUT_DIR" \
#     ${DETERMINISTIC_FLAG-}

# # ============================================================
# # Temporal action-dynamics plots (trajectory mosaic).
# # ============================================================
# TEMPORAL_OUT_DIR="temporal_dynamics"
# echo "==> Temporal action-dynamics plots -> ${TEMPORAL_OUT_DIR}/"
# python plot_temporal_action_dynamics.py \
#     --cache_dir cache_scaling \
#     --dataset $EVAL_DATASETS \
#     --model "$EVAL_MODEL" \
#     --train_model "$TRAIN_MODEL" \
#     --num_seeds $NUM_SEEDS \
#     --max_steps 32 \
#     --label "$LABEL" \
#     --ckpt best final \
#     --out_dir "$TEMPORAL_OUT_DIR" \
#     ${DETERMINISTIC_FLAG-}