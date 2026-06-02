#!/bin/bash

# Local multi-GPU sample generation with vLLM (see inference.py).
# Shards the question range [GLOBAL_START, GLOBAL_END) evenly across GPU_IDS,
# one process per GPU, then waits for all of them.

# Alternative datasets: math-ai/aime25, MathArena/hmmt_feb_2025
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this data/ folder
MODEL_PATH="Qwen/Qwen3-4B-Instruct-2507"
MODEL_name=${MODEL_PATH##*/}  # Extract model name from path
DATA_PATH="math-ai/aime25"
DATA_name=${DATA_PATH##*/}  # Extract dataset name from path
OUTPUT_DIR="raw_data/${MODEL_name}/"
NUM_SAMPLES_N=128 # Number of samples per question

# Range Configuration
GLOBAL_START=0
GLOBAL_END=30     # Total questions to process in this run

# --- GPU selection ---
# Edit this list to choose which physical GPUs to use, e.g. (0 2 5 7).
# NUM_GPUS is derived from the length of GPU_IDS.
GPU_IDS=(0 1 2 3)
NUM_GPUS=${#GPU_IDS[@]}

# Calculate total items and chunk size
TOTAL_ITEMS=$((GLOBAL_END - GLOBAL_START))
CHUNK_SIZE=$(( (TOTAL_ITEMS + NUM_GPUS - 1) / NUM_GPUS )) # Ceiling division

# Create output directory
mkdir -p "${OUTPUT_DIR}/${DATA_name}"
LOG_DIR="${OUTPUT_DIR}/${DATA_name}/logs"
mkdir -p "$LOG_DIR"

echo "Starting inference on GPUs [${GPU_IDS[*]}] for range $GLOBAL_START to $GLOBAL_END..."
echo "Per-GPU logs will be written to: $LOG_DIR"

for ((i=0; i<NUM_GPUS; i++)); do
    GPU_ID=${GPU_IDS[$i]}
    # Calculate local start and end
    GPU_START=$((GLOBAL_START + i * CHUNK_SIZE))
    GPU_END=$((GPU_START + CHUNK_SIZE))

    # Cap the end index at GLOBAL_END
    if [ $GPU_END -gt $GLOBAL_END ]; then
        GPU_END=$GLOBAL_END
    fi

    # If start is already beyond global end, break (happens if num_gpus > total_items)
    if [ $GPU_START -ge $GLOBAL_END ]; then
        break
    fi

    OUTPUT_FILE="${OUTPUT_DIR}/${DATA_name}/${GLOBAL_START}_${GLOBAL_END}_result_part_${i}.json"
    LOG_FILE="${LOG_DIR}/${GLOBAL_START}_${GLOBAL_END}_part_${i}.log"

    echo "Launching physical GPU $GPU_ID (slot $i) processing indices $GPU_START to $GPU_END (log: $LOG_FILE)..."

    CUDA_VISIBLE_DEVICES=$GPU_ID stdbuf -oL -eL python -u "${SCRIPT_DIR}/inference.py" \
        --model $MODEL_PATH \
        --data_path $DATA_PATH \
        --output_path $OUTPUT_FILE \
        --num_samples $NUM_SAMPLES_N \
        --max_tokens 32768 \
        --temperature 0.6 \
        --top_p 0.95 \
        --top_k 20 \
        --min_p 0 \
        --start_idx $GPU_START \
        --end_idx $GPU_END \
        --tensor_parallel_size 1 \
        > "$LOG_FILE" 2>&1 &
done

wait

echo "All inference jobs finished."
