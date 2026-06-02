# Small RL Controller, Large Language Model<br/><small>RL-Guided Adaptive Sampling for Test-Time Scaling</small>

This repository contains the code and resources for the paper "**Small RL
Controller, Large Language Model: RL-Guided Adaptive Sampling for Test-Time
Scaling**". 

> **TL;DR.** Test-time scaling (sampling many chains of thought and voting) is
> accurate but expensive. We cast *adaptive sampling* as a Markov decision
> process and train a tiny **4-layer MLP controller** with **PPO** to decide,
> each round, whether to **stop** or **draw a few more samples in parallel**.
> The controller sees only summary statistics of the answers seen so far (no
> question text, no model internals, no labels) — so it trains and runs on CPU,
> and drops into any sampling pipeline. It matches Self-Consistency accuracy
> while cutting **sampling rounds 3–4×** vs. ASC and **total samples ~30–33%**
> vs. ESC.

## Updates

* **2026-xx-xx**: Code released. *(Update with the real date / arXiv link.)*

## Installation

Training and evaluation are lightweight and run on **CPU** — the controller is a
tiny MLP and all experiments are offline over pre-generated sample pools. A GPU
(`vllm`) or an API key (`openai`) is only needed for the optional
data-generation step.

```bash
# Clone the repository
git clone https://github.com/RunpengDai/RL-Guided.git
cd RL-Guided

# Create a virtual environment (optional but recommended)
conda create -n rl-guided python==3.10
conda activate rl-guided

# Install dependencies
pip install -r requirements.txt
```

## Datasets

The experiments run on a pre-generated pool of 128 i.i.d. samples per question,
stored at `data/processed_cot_pool.pkl` (already included). The raw datasets and
the generation → merge → refine → process pipeline live in `data/`; see
[`data/README.md`](data/README.md) for detailed instructions.

* **Samplers**: Qwen3-`{0.6B, 1.7B, 4B-Instruct}` and GPT-4.1-nano.
* **Benchmarks**: AIME24, AIME25, HMMT25 (eval); a 200-question DAPO subset (train).

## Algorithm

We formulate adaptive sampling as a finite-horizon **MDP** over a growing pool of
answers for a query, and learn the controller policy with PPO. The state is the
sorted top-`K` (`K=5`) answer counts plus the answer-distribution entropy and the
sample-budget progress (a 7-dim, question-agnostic vector); the action is to
**stop** and return the current majority vote or to **draw `k ∈ {1,2,4}` more
samples in parallel**; the reward is a per-round latency/compute penalty plus a
terminal correctness reward. The two penalties (`--penalty_time`,
`--penalty_compute`) act as dual variables of a budget-constrained objective —
sweeping them traces the accuracy–cost frontier.

The core implementation can be found in:
*   **MDP environment (state / action / reward)**: `env.py` (`CoTEnv`)
*   **PPO controller training**: `train.py`
*   **SC / ASC / ESC baselines**: `algorithm.py`
*   **Evaluation (Acc, rounds, samples, tokens, sequential tokens)**: `evaluate_scaling.py`

## Reproducing the Main Results

The sample pool is pre-generated, so no regeneration is required.

**1. Train the controller (PPO).**

```bash
python train.py \
    --train_dataset dapo --eval_dataset aime24 aime25 \
    --train_model Qwen3-0.6B --eval_model Qwen3-0.6B \
    --penalty_time 0 --penalty_compute 0.0075 \
    --max_steps 32 --steps 1000000 --seed 0 --use_wandb
```

Sweep `--penalty_time` / `--penalty_compute` (and seeds) to populate the
frontier; `run.sh` runs the full sweep. Checkpoints land in
`models/{train_dataset}_{train_model}/pt{PT}_pc{PC}/seed{SEED}/{best,final}_model.zip`.

**2. Evaluate.**

```bash
bash run_eval.sh   # set the model / penalty grid at the top
```

`evaluate_scaling.py` scores every checkpoint and the SC/ASC/ESC baselines, then
writes `figures/{model}/scaling_results_final.csv` (accuracy + the five cost
metrics) plus per-checkpoint caches in `cache_scaling/`. No plotting happens here.

**3. Figures & tables.**

```bash
python plot/plot_scaling.py --eval_model qwen3-4b-instruct --eval_dataset aime24 aime25   # Figure 2
python plot/per_question_scatter.py --model qwen3-0.6b --dataset dapo                      # Figure 3
python make_main_table.py                                                                  # Table 1 (LaTeX)
```

Cross-model generalization figures are produced by `plot/plot_generalization.py`
(driven by `run_eval_generalization.sh`).

### Notes:
1. Set your **WandB API key** and **checkpoint/output directory** before running the training script.
2. Training and evaluation are CPU-only; pass `--num_workers` / `--checkpoint_parallel` to `evaluate_scaling.py` to control parallelism.

### Headline results

Qwen3-4B-Instruct, averaged over AIME24 / AIME25 / HMMT25 (Table 1). Higher
accuracy with **fewer** rounds and samples is better.

| Method | Accuracy ↑ | Rounds ↓ | Total Samples ↓ |
|--------|:---------:|:--------:|:---------------:|
| SC@32  | 54.8 | 1.0  | 32.0 |
| ASC    | 54.8 | 15.3 | 15.3 |
| ESC    | 54.4 | 4.1  | 20.3 |
| **RL-Guided** | **54.6** | **2.8** | **10.9** |

RL-Guided matches the baselines' accuracy while using the **fewest sampling
rounds and the fewest total samples**. The learned policy spends more compute on
high-entropy (genuinely uncertain) queries — see Figure 3.

## Citation

If you find this work useful, please cite our paper:

```bibtex

```
