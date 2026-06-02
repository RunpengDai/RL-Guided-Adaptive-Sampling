"""
Evaluate Scaling frontiers for CoTEnv models (evaluation only — no plotting).

For each dataset it evaluates the RL checkpoints and the Fixed-N / ASC / ESC
baselines, then writes per-(dataset, method, param) results to
`figures/{eval_model}[__from_{train_model}]/{output_prefix}_results_{ckpt}.csv`.

Figures are drawn separately by plot/plot_scaling.py, which reads that CSV.
"""
import argparse
import csv
import os
import glob
import pickle
import numpy as np
from stable_baselines3 import PPO
from concurrent.futures import ProcessPoolExecutor, as_completed
from algorithm import run_esc_algorithm, run_asc_algorithm
from utils import load_and_filter_data, _parse_penalties
from env import CoTEnv

LABEL_MODES = ["real"]
esc_window_sizes = [2, 3, 5, 7]
fixed_ns = [12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
asc_thresholds = [0.6, 0.65, 0.75, 0.8, 0.87, 0.92, 0.95, 0.98, 0.99]

# ============================================================
# Path helpers
# ============================================================

def _run_tag(model_path):
    """Extract the run tag (e.g. pt0.01_pc0) from a model path.
    Walks up skipping 'best' and 'seed*' segments. Supports layouts:
      .../tag/seed{S}/best/best_model.zip
      .../tag/seed{S}/final_model.zip
      .../tag/best/best_model.zip          (legacy)
      .../tag/final_model.zip              (legacy)
    """
    parts = os.path.normpath(model_path).split(os.sep)
    parts = parts[:-1]  # drop file
    while parts and (parts[-1] == 'best' or parts[-1].startswith('seed')):
        parts.pop()
    return parts[-1] if parts else ''


def _seed_tag(model_path):
    """Extract the seed tag (e.g. 'seed0') from a model path, or '' if absent."""
    parts = os.path.normpath(model_path).split(os.sep)
    for p in parts:
        if p.startswith('seed') and p[4:].isdigit():
            return p
    return ''


def _ckpt_type(model_path):
    """Infer 'best' or 'final' from checkpoint path."""
    if 'best_model' in os.path.basename(model_path) or '/best/' in model_path:
        return 'best'
    return 'final'


# ============================================================
# Baseline evaluation helpers (moved from evaluate_scaling.py)
# ============================================================

def run_fixed_n_majority(sample_ids, n=1):
    """Majority vote using the first n samples. Returns (steps_used, prediction)."""
    window = sample_ids[:n]
    counts = {}
    for sid in window:
        counts[sid] = counts.get(sid, 0) + 1
    pred = max(counts, key=counts.get)
    return n, pred


def get_correct_id(item, shuffled_ids, max_steps, label_mode):
    """
    Determine the ground truth label based on label_mode.

    Args:
        item: data item dict (must have 'sample_ids', 'real_label_id')
        shuffled_ids: the shuffled sample_ids array for this episode
        max_steps: max budget
        label_mode: one of "real", "full_maj", "window_maj"

    Returns:
        correct_id (int)
    """
    if label_mode == "real":
        return item.get('real_label_id')
    elif label_mode == "full_maj":
        all_ids = item['sample_ids']
        counts = {}
        for sid in all_ids:
            counts[sid] = counts.get(sid, 0) + 1
        return max(counts, key=counts.get)
    elif label_mode == "window_maj":
        window = shuffled_ids[:max_steps]
        counts = {}
        for sid in window:
            counts[sid] = counts.get(sid, 0) + 1
        return max(counts, key=counts.get)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")


def _get_lengths(item):
    """Return per-sample token lengths as float array, or None if missing."""
    lens = item.get('final_answers_len', None)
    if lens is None:
        return None
    return np.asarray(lens, dtype=float)


def _round_size_for(method_fn, param):
    """Number of samples drawn per parallel round for a baseline."""
    name = method_fn.__name__
    if name == 'run_fixed_n_majority':
        return int(param)            # all N in 1 round
    if name == 'run_esc_algorithm':
        return int(param)            # window_size per round
    # ASC: 1 sample per round
    return 1


def _baseline_worker_seed(seed, data, method_fn, param_name, param, max_steps, label_mode):
    """Worker: evaluate one seed across all data items for a single param."""
    rng = np.random.RandomState(seed)
    total_acc = 0.0
    total_steps = 0.0
    total_tokens = 0.0
    total_latency = 0.0
    count = 0
    round_size = _round_size_for(method_fn, param)
    for item in data:
        full_ids = np.array(item['sample_ids'], dtype=int)
        indices = np.arange(len(full_ids))
        rng.shuffle(indices)
        shuffled = full_ids[indices]
        sample_ids = shuffled[:max_steps]

        kwargs = {param_name: param}
        steps, pred = method_fn(sample_ids, **kwargs)
        correct_id = get_correct_id(item, shuffled.tolist(), max_steps, label_mode)

        total_acc += pred == correct_id
        total_steps += steps

        lens = _get_lengths(item)
        if lens is not None:
            shuffled_lens = lens[indices][:steps]
            total_tokens += float(shuffled_lens.sum())
            # Slice into rounds of `round_size`; latency = sum of per-round max
            for s in range(0, len(shuffled_lens), max(1, round_size)):
                chunk = shuffled_lens[s:s + max(1, round_size)]
                if len(chunk) > 0:
                    total_latency += float(chunk.max())
        count += 1
    return total_acc, total_steps, total_tokens, total_latency, count


def evaluate_baseline(data, method_fn, param_name, search_space, max_steps, num_seeds=100, label_mode="real", num_workers=1):
    results = []
    print(f"Evaluating {method_fn.__name__} (Seeds={num_seeds}, label_mode={label_mode}, workers={num_workers})...")

    for param in search_space:
        total_acc = 0.0
        total_steps = 0.0
        total_tokens = 0.0
        total_latency = 0.0
        total_samples = 0

        if num_workers <= 1:
            for seed in range(num_seeds):
                acc, steps, toks, lat, cnt = _baseline_worker_seed(seed, data, method_fn, param_name, param, max_steps, label_mode)
                total_acc += acc
                total_steps += steps
                total_tokens += toks
                total_latency += lat
                total_samples += cnt
        else:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(_baseline_worker_seed, seed, data, method_fn, param_name, param, max_steps, label_mode)
                    for seed in range(num_seeds)
                ]
                for f in as_completed(futures):
                    acc, steps, toks, lat, cnt = f.result()
                    total_acc += acc
                    total_steps += steps
                    total_tokens += toks
                    total_latency += lat
                    total_samples += cnt

        avg_acc = total_acc / total_samples
        avg_steps = total_steps / total_samples
        avg_tokens = total_tokens / total_samples
        avg_latency = total_latency / total_samples
        results.append((avg_steps, avg_acc, avg_tokens, avg_latency))
        print(f"  {param_name}={param}: Steps={avg_steps:.2f}, Acc={avg_acc:.4f}, "
              f"Tokens={avg_tokens:.1f}, Latency={avg_latency:.1f}")
    return results


# ============================================================
# RL evaluation for CoTEnv
# ============================================================

# -- Shared data for checkpoint-parallel workers (set before pool creation) --
_checkpoint_worker_data = None

def _checkpoint_worker_init(data):
    global _checkpoint_worker_data
    _checkpoint_worker_data = data

def _eval_checkpoint_worker(args_tuple):
    """Evaluate one RL checkpoint. Top-level for pickling.
    Caches the result tuple under cache_dir keyed by (dataset, eval model,
    train model, setting tag, seed tag, max_steps, num_seeds, label, deterministic).
    When the train model equals the eval model the legacy cache filename (no
    `_train` tag) is used so existing caches stay valid.
    """
    (model_path, env_kwargs, num_seeds, deterministic,
     label_mode, cache_dir, dataset_name, model_safe_name, max_steps,
     use_cache, train_model_safe) = args_tuple
    data = _checkpoint_worker_data

    setting_tag = _run_tag(model_path)
    seed_tag = _seed_tag(model_path) or 'seedX'
    ckpt_kind = _ckpt_type(model_path)
    det_tag = 'det' if deterministic else 'sto'
    # Backward-compatible cache name: omit train tag when train==eval model.
    if train_model_safe and train_model_safe != model_safe_name:
        train_seg = f"train{train_model_safe}_"
    else:
        train_seg = ""
    cache_name = (f"rl2_{dataset_name}_{model_safe_name}_{train_seg}steps{max_steps}_"
                  f"seeds{num_seeds}_label{label_mode}_{det_tag}_"
                  f"{ckpt_kind}_{setting_tag}_{seed_tag}.pkl")
    cache_path = os.path.join(cache_dir, cache_name)

    if use_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                res = pickle.load(f)
            # Require the latest 8-tuple format (includes per-item
            # correctness lists). Older caches are silently re-evaluated
            # rather than being returned as stale data.
            if not (isinstance(res, tuple) and len(res) >= 8):
                print(f"[cache stale] {cache_name} "
                      f"(len={len(res) if hasattr(res, '__len__') else '?'}, "
                      f"need >=8) -> re-evaluating")
            else:
                print(f"[cache hit] {cache_name}")
                return model_path, res
        except Exception as e:
            print(f"[cache load failed: {e}] re-evaluating {cache_name}")

    # num_workers=1 inside to avoid nested parallelism
    res = evaluate_rl_model(
        data, model_path, env_kwargs, num_seeds,
        deterministic, label_mode, num_workers=1)

    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(res, f)
    except Exception as e:
        print(f"[cache save failed: {e}] {cache_name}")

    return model_path, res


def _rl_worker_seed(seed, data, model_path, env_kwargs, max_steps, deterministic, label_mode):
    """Worker: evaluate RL CoTEnv model for one seed across all data items."""
    model = PPO.load(model_path, device='cpu')
    env = CoTEnv(data, **env_kwargs)

    rng = np.random.RandomState(seed)
    total_acc = 0.0
    total_time = 0.0
    total_compute = 0.0
    total_tokens = 0.0
    total_latency = 0.0
    count = 0
    per_item_time = []      # NEW: per-(seed, item) stop time (env.time_rounds)
    per_item_compute = []   # NEW: per-(seed, item) stop compute (env.total_samples)
    per_item_correct = []   # NEW: per-(seed, item) RL correctness 0/1

    for item in data:
        full_ids = np.array(item['sample_ids'], dtype=int)
        indices = np.arange(len(full_ids))
        rng.shuffle(indices)

        obs, _ = env.reset_with_data(item, indices)

        lens = _get_lengths(item)
        shuffled_lens = lens[indices] if lens is not None else None

        prev_step = env.step_idx
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            new_step = env.step_idx
            drawn = new_step - prev_step
            if drawn > 0 and shuffled_lens is not None:
                round_lens = shuffled_lens[prev_step:new_step]
                total_tokens += float(round_lens.sum())
                total_latency += float(round_lens.max())
            prev_step = new_step
            if terminated:
                break

        pred_id = max(env.counts, key=env.counts.get) if env.counts else None
        correct_id = get_correct_id(item, env.current_ids, max_steps, label_mode)

        is_correct = 1 if pred_id == correct_id else 0
        total_acc += is_correct
        total_time += env.time_rounds
        total_compute += env.total_samples
        per_item_time.append(float(env.time_rounds))
        per_item_compute.append(float(env.total_samples))
        per_item_correct.append(int(is_correct))
        count += 1

    return (total_acc, total_time, total_compute, total_tokens, total_latency,
            count, per_item_time, per_item_compute, per_item_correct)


def evaluate_rl_model(data, model_path, env_kwargs, num_seeds=500,
                            deterministic=False, label_mode="real", num_workers=1):
    """Returns an 8-tuple: (avg_time, avg_compute, avg_acc, avg_tokens,
    avg_latency, per_item_time_lists, per_item_compute_lists,
    per_item_correct_lists)."""
    print(f"Evaluating RL Model: {model_path} (Seeds={num_seeds}, label_mode={label_mode})...")
    max_steps = env_kwargs.get('max_steps', 32)

    total_acc = 0.0
    total_time = 0.0
    total_compute = 0.0
    total_tokens = 0.0
    total_latency = 0.0
    total_samples = 0
    n_items = len(data)
    # Per-item stop-step samples: list per item index, populated across seeds.
    per_item_time_lists = [[] for _ in range(n_items)]
    per_item_compute_lists = [[] for _ in range(n_items)]
    # Per-item correctness, populated across seeds.
    per_item_correct_lists = [[] for _ in range(n_items)]

    if num_workers <= 1:
        for seed in range(num_seeds):
            (acc, t, c, toks, lat, cnt,
             pi_time, pi_compute, pi_correct) = _rl_worker_seed(
                seed, data, model_path, env_kwargs, max_steps, deterministic, label_mode)
            total_acc += acc
            total_time += t
            total_compute += c
            total_tokens += toks
            total_latency += lat
            total_samples += cnt
            for i, (vt, vc, vk) in enumerate(
                    zip(pi_time, pi_compute, pi_correct)):
                per_item_time_lists[i].append(vt)
                per_item_compute_lists[i].append(vc)
                per_item_correct_lists[i].append(vk)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [
                executor.submit(
                    _rl_worker_seed,
                    seed, data, model_path, env_kwargs, max_steps, deterministic, label_mode)
                for seed in range(num_seeds)
            ]
            for f in as_completed(futures):
                (acc, t, c, toks, lat, cnt,
                 pi_time, pi_compute, pi_correct) = f.result()
                total_acc += acc
                total_time += t
                total_compute += c
                total_tokens += toks
                total_latency += lat
                total_samples += cnt
                for i, (vt, vc, vk) in enumerate(
                        zip(pi_time, pi_compute, pi_correct)):
                    per_item_time_lists[i].append(vt)
                    per_item_compute_lists[i].append(vc)
                    per_item_correct_lists[i].append(vk)

    avg_acc = total_acc / total_samples
    avg_time = total_time / total_samples
    avg_compute = total_compute / total_samples
    avg_tokens = total_tokens / total_samples
    avg_latency = total_latency / total_samples

    print(f"  Result: TimeCost={avg_time:.2f}, ComputeCost={avg_compute:.2f}, Acc={avg_acc:.4f}, "
          f"Tokens={avg_tokens:.1f}, Latency={avg_latency:.1f}")
    return (avg_time, avg_compute, avg_acc, avg_tokens, avg_latency,
            per_item_time_lists, per_item_compute_lists,
            per_item_correct_lists)


def _discover_rl_models(models_root, model_subfolder, ckpt_type="best"):
    """Discover RL checkpoints of the given type ('best' or 'final').
    Supports both seeded (.../tag/seed{S}/...) and legacy (.../tag/...) layouts.
    """
    base_dir = os.path.join(models_root, model_subfolder)
    if not os.path.isdir(base_dir):
        print(f"Model subfolder does not exist: {base_dir}")
        return []

    candidates = []
    if ckpt_type == "best":
        patterns = [
            os.path.join(base_dir, "*", "seed*", "best", "best_model.zip"),
            os.path.join(base_dir, "*", "seed*", "best", "best_model"),
            os.path.join(base_dir, "*", "best", "best_model.zip"),
            os.path.join(base_dir, "*", "best", "best_model"),
        ]
    else:
        patterns = [
            os.path.join(base_dir, "*", "seed*", "final_model.zip"),
            os.path.join(base_dir, "*", "seed*", "final_model"),
            os.path.join(base_dir, "*", "final_model.zip"),
            os.path.join(base_dir, "*", "final_model"),
        ]
    for pat in patterns:
        candidates.extend(glob.glob(pat))

    uniq = sorted(set(candidates))
    print(f"Discovered {len(uniq)} {ckpt_type} RL models under {base_dir}")
    for p in uniq:
        print(f"  - {p}")
    return uniq


def _group_models_by_setting(model_paths):
    """Group checkpoints by their (pt,pc) run_tag. Returns dict {tag: [paths]}."""
    groups = {}
    for p in model_paths:
        tag = _run_tag(p)
        groups.setdefault(tag, []).append(p)
    for tag in groups:
        groups[tag].sort()
    return groups


def process_dataset(dataset_name, args, label_mode):
    """Evaluate one dataset (RL checkpoints + Fixed-N / ASC / ESC baselines).

    Returns the per-method cost/accuracy metrics and CSV row tuples. No plotting.
    """
    print(f"\n========== {dataset_name}, label_mode: {label_mode} ==========")

    data = load_and_filter_data(args.data_path, [dataset_name], args.eval_model)
    print(f"Prepared {len(data)} samples for evaluation.")

    cache_dir = "cache_scaling"
    os.makedirs(cache_dir, exist_ok=True)
    model_safe_name = args.eval_model[0].replace('/', '_')

    # --- Fixed-N Majority Voting Baseline ---
    fixed_ns_local = [n for n in fixed_ns if n <= args.max_steps]
    fixn_results = []
    for n_val in fixed_ns_local:
        cache_name = f"fixn_{dataset_name}_{model_safe_name}_steps{args.max_steps}_seeds{args.num_seeds}_label{label_mode}_n{n_val}.pkl"
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                res = pickle.load(f)
        else:
            res_list = evaluate_baseline(data, run_fixed_n_majority, 'n', [n_val],
                                         args.max_steps, args.num_seeds, label_mode, args.num_workers)
            res = res_list[0]
            with open(cache_path, 'wb') as f:
                pickle.dump(res, f)
        fixn_results.append(res)

    # Fixed-N: all N samples drawn in one parallel round → time_cost = 1, compute_cost = N
    # res = (avg_steps, avg_acc, avg_tokens, avg_latency)  [legacy caches may be 5-tuple with trailing SEM]
    def _unpack(r):
        return (r[0], r[1], r[2], r[3])
    fixn_results = [_unpack(r) for r in fixn_results]
    fn_steps = [r[0] for r in fixn_results]
    fn_accs = [r[1] for r in fixn_results]
    fn_tokens = [r[2] for r in fixn_results]
    fn_latency = [r[3] for r in fixn_results]
    # Per-N info for CSV (time_cost = 1: all N samples drawn in one parallel round).
    fixn_csv = list(zip(fixed_ns_local, [1] * len(fixed_ns_local), fn_steps, fn_accs, fn_tokens, fn_latency))

    # --- ASC Baseline ---
    asc_results = []
    for thresh in asc_thresholds:
        cache_name = f"asc_v2_{dataset_name}_{model_safe_name}_steps{args.max_steps}_seeds{args.num_seeds}_label{label_mode}_t{thresh}.pkl"
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                res = pickle.load(f)
        else:
            res_list = evaluate_baseline(data, run_asc_algorithm, 'threshold', [thresh],
                                         args.max_steps, args.num_seeds, label_mode, args.num_workers)
            res = res_list[0]
            with open(cache_path, 'wb') as f:
                pickle.dump(res, f)
        asc_results.append(res)

    # res = (avg_steps, avg_acc, avg_tokens, avg_latency)
    asc_results = [_unpack(r) for r in asc_results]
    a_steps = [r[0] for r in asc_results]
    a_accs = [r[1] for r in asc_results]
    a_tokens = [r[2] for r in asc_results]
    a_latency = [r[3] for r in asc_results]
    # Per-threshold info for CSV (time_cost == compute_cost == steps for ASC).
    asc_csv = list(zip(asc_thresholds, a_steps, a_steps, a_accs, a_tokens, a_latency))

    # --- ESC Baseline ---
    esc_window_sizes_local = [w for w in esc_window_sizes if w <= args.max_steps]
    esc_results = []
    for ws in esc_window_sizes_local:
        cache_name = f"esc_v2_{dataset_name}_{model_safe_name}_steps{args.max_steps}_seeds{args.num_seeds}_label{label_mode}_w{ws}.pkl"
        cache_path = os.path.join(cache_dir, cache_name)
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                res = pickle.load(f)
        else:
            res_list = evaluate_baseline(data, run_esc_algorithm, 'window_size', [ws],
                                         args.max_steps, args.num_seeds, label_mode, args.num_workers)
            res = res_list[0]
            with open(cache_path, 'wb') as f:
                pickle.dump(res, f)
        esc_results.append(res)

    # ESC: compute_cost = total samples, time_cost = parallel rounds = samples / window_size
    esc_results = [_unpack(r) for r in esc_results]
    esc_compute = [res[0] for res in esc_results]
    esc_time = [res[0] / ws for res, ws in zip(esc_results, esc_window_sizes_local)]
    esc_accs = [res[1] for res in esc_results]
    esc_tokens = [res[2] for res in esc_results]
    esc_latency = [res[3] for res in esc_results]

    # ESC CSV: compute_cost = total samples, time_cost = rounds = samples / window.
    esc_csv = list(zip(esc_window_sizes_local, esc_time, esc_compute, esc_accs, esc_tokens, esc_latency))

    # --- RL Models ---
    # Build env_kwargs with zero penalties for evaluation (no penalty in eval metric)
    env_kwargs = {
        'max_steps': args.max_steps,
        'penalty_time': 0,
        'penalty_compute': 0,
    }

    # Group checkpoints by (pt,pc) setting; each group has one path per train seed.
    settings = _group_models_by_setting(args.rl_models)
    setting_tags = sorted(settings.keys())
    rep_paths = [settings[tag][0] for tag in setting_tags]  # representative for plotting/logs

    rl_time_costs = []
    rl_compute_costs = []
    rl_accs = []
    rl_acc_stds = []  # SEM across train seeds
    rl_tokens = []
    rl_latency = []
    rl_n_seeds = []

    # Evaluate every checkpoint (across all groups) in parallel
    all_paths = [p for tag in setting_tags for p in settings[tag]]
    checkpoint_parallel = getattr(args, 'checkpoint_parallel', 1)
    train_model_safe = getattr(args, '_train_model_safe', None) or model_safe_name
    worker_args = [
        (mp, env_kwargs, args.num_seeds, args.deterministic,
         label_mode, cache_dir, dataset_name, model_safe_name, args.max_steps,
         getattr(args, 'use_rl_cache', False), train_model_safe)
        for mp in all_paths
    ]

    global _checkpoint_worker_data
    _checkpoint_worker_data = data

    if checkpoint_parallel > 1 and len(all_paths) > 1:
        from multiprocessing import Pool
        n_workers = min(checkpoint_parallel, len(all_paths))
        print(f"Evaluating {len(all_paths)} checkpoints with {n_workers} parallel workers...")
        with Pool(n_workers, initializer=_checkpoint_worker_init, initargs=(data,)) as pool:
            results_list = pool.map(_eval_checkpoint_worker, worker_args)
        checkpoint_results = dict(results_list)
    else:
        checkpoint_results = {}
        for wa in worker_args:
            mp, res = _eval_checkpoint_worker(wa)
            checkpoint_results[mp] = res

    def _unpack_rl(res):
        # current: (time, compute, acc, tokens, latency,
        #           per_item_time_lists, per_item_compute_lists,
        #           per_item_correct_lists)
        if len(res) >= 5:
            return res[:5]
        if len(res) == 3:
            t, c, a = res
            return t, c, a, float('nan'), float('nan')
        t, c, a = res[:3]
        return t, c, a, float('nan'), float('nan')

    # Aggregate per setting across train seeds
    for tag in setting_tags:
        seed_paths = settings[tag]
        per_seed_metrics = [_unpack_rl(checkpoint_results[p]) for p in seed_paths]
        n = len(per_seed_metrics)
        times = [m[0] for m in per_seed_metrics]
        computes = [m[1] for m in per_seed_metrics]
        accs = [m[2] for m in per_seed_metrics]
        toks = [m[3] for m in per_seed_metrics]
        lats = [m[4] for m in per_seed_metrics]

        rl_time_costs.append(float(np.mean(times)))
        rl_compute_costs.append(float(np.mean(computes)))
        rl_accs.append(float(np.mean(accs)))
        # SEM across train seeds (the only remaining source of randomness)
        if n > 1:
            rl_acc_stds.append(float(np.std(accs, ddof=1) / np.sqrt(n)))
        else:
            rl_acc_stds.append(0.0)
        rl_tokens.append(float(np.mean(toks)))
        rl_latency.append(float(np.mean(lats)))
        rl_n_seeds.append(n)
        print(f"  [{tag}] aggregated over {n} train seed(s): "
              f"Acc={rl_accs[-1]:.4f}±{rl_acc_stds[-1]:.4f} (SEM)")

    # Use representative paths for downstream plotting/logging only.
    # Do NOT mutate args.rl_models — it is shared across datasets in main().
    rl_models_for_plot = rep_paths

    return (rl_time_costs, rl_compute_costs, rl_accs,
            rl_tokens, rl_latency, asc_csv, esc_csv, fixn_csv,
            rl_acc_stds, rl_n_seeds, rl_models_for_plot)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/processed_cot_pool.pkl")
    parser.add_argument("--eval_dataset", type=str, nargs='+', default=['aime25', 'aime24', 'hmmt25', 'dapo'])
    parser.add_argument("--eval_model", type=str, nargs='+', default=['qwen3-0.6b'])
    parser.add_argument("--train_model", type=str, default=None,
                        help="Model whose data the RL policy was TRAINED on. "
                             "If different from --eval_model this enables "
                             "cross-model generalization eval; the RL cache and "
                             "output figures are tagged accordingly. "
                             "Defaults to --eval_model[0] (in-distribution eval).")
    parser.add_argument("--max_steps", type=int, default=32)
    parser.add_argument("--rl_models", type=str, nargs='+', default=[], help="Paths to RL model checkpoints")
    parser.add_argument("--models_root", type=str, default="models", help="Root dir for saved models")
    parser.add_argument("--model_subfolder", type=str, default="dapo_qwen3-0.6b",
                        help="Model group folder name: {training_set}_{label}")
    parser.add_argument("--output_prefix", type=str, default="scaling")
    parser.add_argument("--num_seeds", type=int, default=500)
    parser.add_argument("--use_rl_cache", action="store_true", default=False,
                        help="Reuse cached RL checkpoint eval results from cache_scaling/ if present.")
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--checkpoint_parallel", type=int, default=32,
                        help="Number of RL checkpoints to evaluate in parallel. "
                             "0 = auto (num CPUs), 1 = sequential.")
    parser.add_argument("--hide_param_labels", action="store_true", default=False,
                        help="Hide small parameter labels (ASC t=..., ESC K=..., RL pt/pc).")
    args = parser.parse_args()
    args.show_param_labels = not args.hide_param_labels

    if args.checkpoint_parallel <= 0:
        args.checkpoint_parallel = min(os.cpu_count() or 4, 32)

    label_mode = "real"
    explicit_models = list(args.rl_models)  # save original before loop mutates it

    # Per-model figure directory (PNGs grouped by eval model for organization).
    eval_model_safe = args.eval_model[0].replace('/', '_')
    train_model_name = args.train_model or args.eval_model[0]
    train_model_safe = train_model_name.replace('/', '_')
    args._train_model_safe = train_model_safe  # threaded through to workers
    if train_model_safe != eval_model_safe:
        # Cross-model generalization run -> tag the figure dir so PNGs don't
        # clobber the in-distribution ones.
        fig_dir = os.path.join(
            "figures", f"{eval_model_safe}__from_{train_model_safe}")
        print(f"[generalization] train_model={train_model_name} "
              f"eval_model={args.eval_model[0]} -> {fig_dir}/")
    else:
        fig_dir = os.path.join("figures", eval_model_safe)
    os.makedirs(fig_dir, exist_ok=True)

    for ckpt_type in ["final"]:
        # --- Discover / filter models for this checkpoint type ---
        if explicit_models:
            rl_models = [m for m in explicit_models if _ckpt_type(m) == ckpt_type]
        else:
            rl_models = _discover_rl_models(args.models_root, args.model_subfolder, ckpt_type)

        if not rl_models:
            if explicit_models:
                print(f"\nNo {ckpt_type} models found, skipping.")
                continue
            print(f"\nNo {ckpt_type} models found; running baseline-only plot.")

        # Temporarily set for process_dataset (reads args.rl_models)
        args.rl_models = rl_models
        ckpt_title = ckpt_type.title()
        print(f"\n########## {ckpt_title} Models ({len(rl_models)} checkpoints) ##########")

        # Collect combined results CSV rows across datasets.
        results_rows = []

        for dataset_name in args.eval_dataset:
            (rl_time, rl_compute, rl_acc, rl_tok, rl_lat,
             asc_csv, esc_csv, fixn_csv,
             rl_acc_stds, rl_n_seeds, rep_models) = process_dataset(
                dataset_name, args, label_mode)

            for i, mp in enumerate(rep_models):
                pt, pc = _parse_penalties(mp)
                # Into combined results CSV
                results_rows.append({
                    'dataset': dataset_name,
                    'method': 'RL',
                    'param': f'pt{pt}_pc{pc}',
                    'n_train_seeds': rl_n_seeds[i],
                    'avg_time_cost': round(rl_time[i], 6),
                    'avg_compute_cost': round(rl_compute[i], 6),
                    'avg_tokens': int(round(rl_tok[i])),
                    'avg_latency': int(round(rl_lat[i])),
                    'accuracy': f'{rl_acc[i]:.4f}',
                    'accuracy_sem': f'{rl_acc_stds[i]:.4f}',
                })

            # Baseline rows in combined CSV (no train seeds)
            for n_val, t_cost, c_cost, acc, toks, lat in fixn_csv:
                results_rows.append({
                    'dataset': dataset_name,
                    'method': 'FixedN',
                    'param': f'n={n_val}',
                    'n_train_seeds': '',
                    'avg_time_cost': round(t_cost, 6),
                    'avg_compute_cost': round(c_cost, 6),
                    'avg_tokens': int(round(toks)),
                    'avg_latency': int(round(lat)),
                    'accuracy': f'{acc:.4f}',
                    'accuracy_sem': '',
                })
            for thresh, t_cost, c_cost, acc, toks, lat in asc_csv:
                results_rows.append({
                    'dataset': dataset_name,
                    'method': 'ASC',
                    'param': f'threshold={thresh}',
                    'n_train_seeds': '',
                    'avg_time_cost': round(t_cost, 6),
                    'avg_compute_cost': round(c_cost, 6),
                    'avg_tokens': int(round(toks)),
                    'avg_latency': int(round(lat)),
                    'accuracy': f'{acc:.4f}',
                    'accuracy_sem': '',
                })
            for ws, t_cost, c_cost, acc, toks, lat in esc_csv:
                results_rows.append({
                    'dataset': dataset_name,
                    'method': 'ESC',
                    'param': f'window_size={ws}',
                    'n_train_seeds': '',
                    'avg_time_cost': round(t_cost, 6),
                    'avg_compute_cost': round(c_cost, 6),
                    'avg_tokens': int(round(toks)),
                    'avg_latency': int(round(lat)),
                    'accuracy': f'{acc:.4f}',
                    'accuracy_sem': '',
                })

        # Save combined results CSV (RL + baselines, with tokens/latency)
        if results_rows:
            fieldnames = ['dataset', 'method', 'param', 'n_train_seeds',
                          'avg_time_cost', 'avg_compute_cost',
                          'avg_tokens', 'avg_latency',
                          'accuracy', 'accuracy_sem']
            results_csv_path = os.path.join(fig_dir, f"{args.output_prefix}_results_{ckpt_type}.csv")
            with open(results_csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(results_rows)
            print(f"Saved combined results CSV to {results_csv_path}")

    print("\nAll evaluation outputs saved.")


if __name__ == "__main__":
    main()
