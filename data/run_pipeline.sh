#!/bin/bash
set -e

# Process generated samples into the RL training pool.
# Stages: merge shards (Step 1) -> refine answers (Step 2) -> build pool (Step 3).
# Steps 1-2 are commented out by default; uncomment them to run the full chain.

# ============================================
# Configuration
# ============================================
# SCRIPT_DIR is this data/ folder; REPO_ROOT is its parent (the repo root).
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "${SCRIPT_DIR}")"
RAW_DATA_DIR="${REPO_ROOT}/raw_data"

# Define models and datasets
MODELS=("Qwen3-0.6B" "Qwen3-1.7B" "gpt-4.1-nano" "Qwen3-4B-Instruct-2507")
DATASETS=("DAPO-Math-17k-Processed" "APO_AIME24" "APO_AIME25" "hmmt_feb_2025")

# Rename mappings (folder name -> clean name for training data)
declare -A DATASET_RENAME=(
    ["DAPO-Math-17k-Processed"]="dapo"
    ["APO_AIME24"]="aime24"
    ["APO_AIME25"]="aime25"
    ["hmmt_feb_2025"]="hmmt25"
)
declare -A MODEL_RENAME=(
    ["gpt-4.1-nano"]="gpt-4.1-nano"
    ["Qwen3-0.6B"]="qwen3-0.6b"
    ["Qwen3-1.7B"]="qwen3-1.7b"
    ["Qwen3-4B-Instruct-2507"]="qwen3-4b-instruct"
)

# Tokenizer for computing response token lengths (set to empty string to skip)
TOKENIZER="Qwen/Qwen3-0.6B"
# Branch count (used in detailed_refine filename pattern)
BR=128

# # ============================================
# # Step 1: Merge partial result files
# # ============================================
# echo "========== Step 1: Merging partial result files =========="
# for model in "${MODELS[@]}"; do
#     for dataset in "${DATASETS[@]}"; do
#         INPUT_PATTERN="${RAW_DATA_DIR}/${model}/${dataset}/*_part_*.json"
#         MERGE_FILE="${RAW_DATA_DIR}/${model}/${dataset}/merged.json"
#         PROCESSED_FILE="${RAW_DATA_DIR}/${model}/${dataset}/processed.json"

#         # Check if there are partial files to merge
#         shopt -s nullglob
#         files=( ${INPUT_PATTERN} )
#         shopt -u nullglob

#         if [ ${#files[@]} -gt 0 ]; then
#             echo "Merging ${#files[@]} files for ${model}/${dataset}..."
#             python "${SCRIPT_DIR}/merge_results.py" \
#                 --input_pattern "${INPUT_PATTERN}" \
#                 --output_file "${MERGE_FILE}"
#         else
#             echo "No partial files for ${model}/${dataset}, skipping merge."
#         fi

#         echo ""
#         echo "========== Step 2: Refining data with detailed_refine =========="
#         REFINE_CMD="python ${SCRIPT_DIR}/detailed_refine.py \
#             --input_file ${MERGE_FILE} \
#             --output_file ${PROCESSED_FILE}"
#         if [ -n "${TOKENIZER}" ]; then
#             REFINE_CMD="${REFINE_CMD} --tokenizer ${TOKENIZER}"
#         fi
#         eval ${REFINE_CMD}

#     done
# done

# ============================================
# Step 3: Process into training data
# ============================================
echo ""
echo "========== Step 3: Processing into training data =========="

# Build extra_files list from processed files
EXTRA_FILES=()
for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        PROCESSED_FILE="${RAW_DATA_DIR}/${model}/${dataset}/processed.json"

        # Apply rename mappings (fall back to original name if no mapping)
        CLEAN_DATASET="${DATASET_RENAME[$dataset]:-$dataset}"
        CLEAN_MODEL="${MODEL_RENAME[$model]:-$model}"

        if [ -f "${PROCESSED_FILE}" ]; then
            EXTRA_FILES+=("${PROCESSED_FILE}:${CLEAN_DATASET}:${CLEAN_MODEL}")
        else
            echo "Warning: ${PROCESSED_FILE} not found, skipping."
        fi
    done
done

python "${SCRIPT_DIR}/data_processing.py" \
    --output "${SCRIPT_DIR}/processed_cot_pool.pkl" \
    --models NONE \
    --datasets NONE \
    --extra_files "${EXTRA_FILES[@]}"

echo ""
echo "========== Pipeline complete! =========="
