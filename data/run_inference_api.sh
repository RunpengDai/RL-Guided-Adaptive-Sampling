#!/bin/bash

# Hosted-API sample generation (OpenAI / OpenRouter) via inference.py.
# Shards each dataset's question range across NUM_WORKERS parallel processes.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # this data/ folder

# --- Strong interrupt protection: kill all child workers on Ctrl+C ---
cleanup() {
    echo ""
    echo "========================================================"
    echo "🚨 CAUGHT INTERRUPT (Ctrl+C). KILLING ALL CHILD PROCESSES..."
    echo "========================================================"
    pkill -P $$
    exit 1
}
trap cleanup SIGINT SIGTERM

# ============================================================
# Provider switch: openai or openrouter
#   PROVIDER=openai     ./run_inference_api.sh
#   PROVIDER=openrouter ./run_inference_api.sh
# ============================================================
PROVIDER="${PROVIDER:-openai}"

# API keys for each provider (set via env vars; placeholders left empty on purpose)
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENROUTER_API_KEY="${OPENROUTER_API_KEY:-}"

case "$PROVIDER" in
    openai)
        API_BASE="https://api.openai.com/v1"
        API_KEY="$OPENAI_API_KEY"
        # Native OpenAI model names, e.g.: gpt-4.1-nano / gpt-4o-mini / o3-mini
        MODEL_NAME="${MODEL_NAME:-gpt-4.1-nano}"
        ;;
    openrouter)
        API_BASE="https://openrouter.ai/api/v1"
        API_KEY="$OPENROUTER_API_KEY"
        # OpenRouter model name format provider/model, e.g.:
        #   openai/gpt-4.1-nano / anthropic/claude-3.5-sonnet / deepseek/deepseek-chat
        MODEL_NAME="${MODEL_NAME:-qwen/qwen3-1.7b}"
        ;;
    *)
        echo "❌ Unknown PROVIDER='$PROVIDER' (use 'openai' or 'openrouter')"
        exit 1
        ;;
esac

# Output dir uses the last segment of model (stripping any provider/ prefix)
MODEL_TAG="$(basename "$MODEL_NAME")"

NUM_SAMPLES_N=128
NUM_WORKERS=5
OUTPUT_BASE="raw_data/${MODEL_TAG}"

echo "🔌 Provider: $PROVIDER"
echo "🧠 Model:    $MODEL_NAME"
echo "🌐 API base: $API_BASE"

# ============================================================
# Dataset list: "DATA_PATH START END"
# One dataset per line, space-separated: data_path  start_index  end_index
# ============================================================
DATASETS=(
    "open-r1/DAPO-Math-17k-Processed           250  400"
)

# ============================================================
# Loop over datasets
# ============================================================
for ENTRY in "${DATASETS[@]}"; do
    # Parse each line.
    read -r DATA_PATH GLOBAL_START GLOBAL_END <<< "$ENTRY"

    # Use the last segment of the dataset name as the subdirectory.
    DS_NAME=$(basename "$DATA_PATH")
    OUTPUT_DIR="${OUTPUT_BASE}/${DS_NAME}"
    mkdir -p "$OUTPUT_DIR"

    TOTAL_ITEMS=$((GLOBAL_END - GLOBAL_START))
    CHUNK_SIZE=$(( (TOTAL_ITEMS + NUM_WORKERS - 1) / NUM_WORKERS ))

    echo ""
    echo "========================================================"
    echo "📦 Dataset: $DATA_PATH  [$GLOBAL_START, $GLOBAL_END)  (n=$TOTAL_ITEMS)"
    echo "   Output:  $OUTPUT_DIR"
    echo "   Workers: $NUM_WORKERS  Chunk: $CHUNK_SIZE"
    echo "========================================================"

    PIDS=()

    for ((i=0; i<NUM_WORKERS; i++)); do
        SHARD_START=$((GLOBAL_START + i * CHUNK_SIZE))
        SHARD_END=$((SHARD_START + CHUNK_SIZE))

        if [ $SHARD_END -gt $GLOBAL_END ]; then
            SHARD_END=$GLOBAL_END
        fi

        if [ $SHARD_START -ge $GLOBAL_END ]; then
            break
        fi

        OUTPUT_FILE="${OUTPUT_DIR}/${GLOBAL_START}_${GLOBAL_END}_result_part_${i}.json"

        echo "  → Worker $i: indices [$SHARD_START, $SHARD_END) → $OUTPUT_FILE"

        python "${SCRIPT_DIR}/inference.py" \
            --model "$MODEL_NAME" \
            --data_path "$DATA_PATH" \
            --output_path "$OUTPUT_FILE" \
            --num_samples $NUM_SAMPLES_N \
            --start_idx $SHARD_START \
            --end_idx $SHARD_END \
            --max_tokens 30000 \
            --api_base "$API_BASE" \
            --api_key "$API_KEY" \
            --no-local &

        PIDS+=($!)
    done

    # Wait for all workers of the current dataset before moving to the next.
    echo "  ⏳ Waiting for all workers on ${DS_NAME}..."
    for pid in "${PIDS[@]}"; do
        wait "$pid"
    done

    echo "  ✅ Dataset ${DS_NAME} finished."
done

echo ""
echo "🎉 All datasets processed."