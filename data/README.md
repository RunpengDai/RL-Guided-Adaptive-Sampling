# Data Pipeline

This folder holds everything that **generates** the raw CoT samples and
**processes** them into the training pool consumed by the RL controller
(`train.py` in the repo root).

End-to-end flow:

```
inference.py            merge_results.py     detailed_refine.py      data_processing.py
(generate samples)  ->  (merge shards)   ->  (extract + tokenize) -> (rank-ID + labels)
        |                     |                      |                       |
raw_data/<model>/<ds>/   merged.json           processed.json        processed_cot_pool.pkl
  *_result_part_*.json
```

`run_pipeline.sh` orchestrates the merge -> refine -> process stages.

## Files

| File | Role |
|------|------|
| `inference.py` | Generate `N` (default 128) i.i.d. samples per question. Supports local vLLM (`generate_with_vllm`) and hosted APIs / OpenRouter (`generate_with_api`). |
| `run_inference.sh` | Driver for local **vLLM** generation across multiple GPUs (shards the question range per GPU). |
| `run_inference_api.sh` | Driver for **API** generation (OpenAI / OpenRouter), shards the range across worker processes. |
| `merge_results.py` | Merge the per-shard `*_result_part_*.json` files into a single JSON list. |
| `detailed_refine.py` | Extract the final answer from each response (content inside `\boxed{...}`) and compute per-response token lengths with a tokenizer; writes `processed.json`. |
| `data_processing.py` | Convert refined answers into the **global frequency-rank ID** format and compute oracle / real labels; writes the training pool `processed_cot_pool.pkl`. |
| `run_pipeline.sh` | Orchestrates merge -> refine -> process over all configured models/datasets. |
| `processed_cot_pool.pkl` | Final training pool consumed by `train.py`. |

## Stages

### 1. Generate samples — `inference.py`

For each question, draw `--num_samples` i.i.d. completions. Output is sharded
JSON under `raw_data/<model>/<dataset>/<start>_<end>_result_part_<i>.json`.

```bash
# Local GPUs (vLLM): edit MODEL_PATH / DATA_PATH / GPU_IDS at the top first.
bash data/run_inference.sh

# Hosted API (OpenAI / OpenRouter): set PROVIDER + keys, edit the DATASETS list.
PROVIDER=openai bash data/run_inference_api.sh
```

> Run these from the **repo root** — the `raw_data/...` output paths are
> relative to the current working directory.

### 2. Merge shards — `merge_results.py`

Combine the per-shard files written above into one list per (model, dataset).

```bash
python data/merge_results.py \
    --input_pattern "raw_data/<model>/<dataset>/*_result_part_*.json" \
    --output_file   "raw_data/<model>/<dataset>/merged.json"
```

### 3. Refine — `detailed_refine.py`

Parse the final answer out of each response (`\boxed{...}`, last-to-first so a
truncated trailing box doesn't shadow a valid earlier one) and attach token
lengths via `--tokenizer`. Produces `processed.json`.

```bash
python data/detailed_refine.py \
    --input_file  "raw_data/<model>/<dataset>/merged.json" \
    --output_file "raw_data/<model>/<dataset>/processed.json" \
    --tokenizer   Qwen/Qwen3-0.6B
```

### 4. Process into the training pool — `data_processing.py`

Map each question's answers to **frequency-rank IDs** (most frequent answer ->
ID 0 = the majority/oracle vote, next -> ID 1, ...), record the oracle label
and the real (gold) label ID, and pickle everything into the training pool.

```bash
python data/data_processing.py \
    --output data/processed_cot_pool.pkl \
    --extra_files "raw_data/<model>/<dataset>/processed.json:<dataset_tag>:<model_tag>"
```

## One-shot orchestration — `run_pipeline.sh`

`run_pipeline.sh` runs stages 2-4 over every model/dataset listed at the top of
the script, applying the `DATASET_RENAME` / `MODEL_RENAME` tag maps, and writes
`data/processed_cot_pool.pkl`. (Stage 1 / generation is launched separately via
the `run_inference*.sh` drivers; the merge + refine steps are present but
commented out by default — uncomment them to run the full chain.)

```bash
bash data/run_pipeline.sh
```

Path conventions inside the script:
- `RAW_DATA_DIR = <repo_root>/raw_data` — sample shards and refined JSON.
- output `processed_cot_pool.pkl` is written next to this README (in `data/`).
