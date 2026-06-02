"""
Per-question compute vs. pool-difficulty scatter.

For each (dataset, penalty setting, ckpt) this computes three per-question
quantities and plots compute against the two difficulty proxies:
    - pool_accuracy   fraction of the answer pool matching the gold label
    - pool_entropy    Shannon entropy (nats) of the pool answer distribution
    - avg_compute     env.total_samples averaged across train & eval seeds

One scatter figure per (ckpt, setting): rows = datasets, columns =
    col 0: avg_compute vs pool_entropy
    col 1: avg_compute vs pool_accuracy
each with a linear fit and r^2.

Reads the per-seed RL caches in cache_scaling/ written by evaluate_scaling.py
(the extended 8-tuple format, whose per-item compute lists we aggregate).

Example:
    python per_question_scatter.py \
        --cache_dir cache_scaling \
        --data_path data/processed_cot_pool.pkl \
        --dataset aime24 aime25 hmmt25 \
        --model qwen3-0.6b \
        --num_seeds 100 --max_steps 32 \
        --label real --ckpt best final --deterministic \
        --out_dir per_question_scatter
"""
import argparse
import glob
import os
import pickle
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# This script lives in plot/; add the repo root to the path so `utils` resolves
# when it is run directly (python plot/per_question_scatter.py).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import load_and_filter_data


_CACHE_RE = re.compile(
    r"^rl2_(?P<dataset>.+?)_(?P<model>.+?)_(?:train(?P<train>[^_]+)_)?"
    r"steps(?P<steps>\d+)_seeds(?P<seeds>\d+)"
    r"_label(?P<label>[^_]+)_(?P<det>det|sto)_(?P<ckpt>best|final)_"
    r"(?P<setting>.+?)_(?P<seed>seed\d+)\.pkl$"
)


# ============================================================
# Data aggregation
# ============================================================
def discover_cache(cache_dir, dataset, model_safe, num_seeds, max_steps,
                   label, det, ckpt, train_model_safe=None):
    """Return {setting_tag: {seed_tag: cache_tuple}} for the 8-tuple format.

    If `train_model_safe` is given and differs from `model_safe`, only caches
    tagged with that train model are returned (cross-model eval). Otherwise
    only in-distribution caches (no train tag) are returned.
    """
    out = defaultdict(dict)
    if not os.path.isdir(cache_dir):
        return out
    want_train = (train_model_safe if train_model_safe and train_model_safe != model_safe else None)
    for path in glob.glob(os.path.join(cache_dir, "rl2_*.pkl")):
        m = _CACHE_RE.match(os.path.basename(path))
        if not m:
            continue
        if (m.group('dataset') != dataset or m.group('model') != model_safe
                or int(m.group('steps')) != max_steps
                or int(m.group('seeds')) != num_seeds
                or m.group('label') != label
                or m.group('det') != det
                or m.group('ckpt') != ckpt):
            continue
        if (m.group('train') or None) != want_train:
            continue
        try:
            with open(path, 'rb') as f:
                res = pickle.load(f)
        except Exception as e:
            print(f"[skip] failed to load {path}: {e}")
            continue
        # Need the extended cache: res[6] holds the per-item compute lists.
        if not (isinstance(res, tuple) and len(res) >= 8):
            print(f"[skip-old-format] {os.path.basename(path)} (len={len(res) if hasattr(res, '__len__') else '?'})")
            continue
        out[m.group('setting')][m.group('seed')] = res
    return out


def _pool_stats(item):
    """Return (pool_accuracy, pool_entropy_nats) for one question's answer pool.

    real_label_id == -1 means the gold answer never appeared in the pool
    (see data/data_processing.py); that is a valid measurement with
    pool_accuracy = 0, not NaN.
    """
    sample_ids = np.asarray(item['sample_ids']).ravel()
    real_label_id = item.get('real_label_id', None)
    n = int(sample_ids.size)
    if n == 0:
        return float('nan'), float('nan')
    if real_label_id is None:
        pool_accuracy = float('nan')
    else:
        pool_accuracy = float(np.sum(sample_ids == real_label_id)) / n
    _, counts = np.unique(sample_ids, return_counts=True)
    probs = counts / counts.sum()
    pool_entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    return pool_accuracy, pool_entropy


def _aggregate_compute(seed_map, n_items):
    """Average env.total_samples per question across all (train, eval) seeds.

    Returns one avg_compute float per item (NaN if no episodes were recorded).
    """
    per_item_compute = [[] for _ in range(n_items)]
    for seed_tag, res in seed_map.items():
        # res[6] = per_item_compute_lists in the 8-tuple cache (see evaluate_scaling.py).
        pi_compute = res[6]
        if len(pi_compute) != n_items:
            print(f"  [warn] cache item-count mismatch for {seed_tag}: "
                  f"got {len(pi_compute)}, expected {n_items}; truncating to min")
        for i in range(min(len(pi_compute), n_items)):
            per_item_compute[i].extend(pi_compute[i])
    return np.array([float(np.mean(c)) if c else float('nan') for c in per_item_compute])


# ============================================================
# Plotting
# ============================================================
def _scatter_with_fit(ax, x, y, xlabel, ylabel, title, show_xlabel=True):
    """Scatter plot with a linear fit and r^2 annotation."""
    if x.size == 0 or y.size == 0:
        ax.text(0.5, 0.5, 'Missing data', ha='center', va='center',
                transform=ax.transAxes, fontsize=16)
        ax.set_title(title, fontsize=18)
        return

    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]
    if x.size == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=16)
        ax.set_title(title, fontsize=18)
        return

    ax.scatter(x, y, s=42, alpha=0.7, edgecolors='black',
               linewidths=0.5, color='steelblue')

    if x.size >= 2 and np.unique(x).size >= 2:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ys = slope * xs + intercept
        if x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
            r2 = r * r
        else:
            r2 = float('nan')
        ax.plot(xs, ys, color='red', lw=2.0, linestyle='--',
                label=f'fit: r²={r2:.3f}')
        ax.legend(fontsize=15, loc='best')

    if show_xlabel:
        ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.set_title(title, fontsize=18)
    ax.tick_params(labelsize=15)
    ax.grid(True, linestyle='--', alpha=0.4)


def plot_setting(datasets, ds_stats, out_path):
    """Render one scatter figure (rows = datasets, cols = entropy / accuracy).

    `ds_stats` maps dataset -> (accuracy, entropy, compute) arrays; datasets
    missing from it get a placeholder panel.
    """
    n_rows = len(datasets)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4.5 * n_rows), squeeze=False)

    for r, dataset in enumerate(datasets):
        ax_e, ax_a = axes[r, 0], axes[r, 1]
        is_last_row = (r == n_rows - 1)
        if dataset not in ds_stats:
            for ax in (ax_e, ax_a):
                ax.text(0.5, 0.5, f'No data for {dataset}', ha='center',
                        va='center', transform=ax.transAxes, fontsize=16)
                ax.set_title(dataset, fontsize=18)
            continue
        accuracy, entropy, compute = ds_stats[dataset]
        _scatter_with_fit(ax_e, entropy, compute,
                          xlabel='Answer Entropy', ylabel='avg_compute',
                          title='Total Samples vs Answer Entropy',
                          show_xlabel=is_last_row)
        _scatter_with_fit(ax_a, accuracy, compute,
                          xlabel='Answer Accuracy', ylabel='avg_compute',
                          title='Total Samples vs Answer Accuracy',
                          show_xlabel=is_last_row)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="cache_scaling")
    parser.add_argument("--data_path", type=str, default="data/processed_cot_pool.pkl")
    parser.add_argument("--dataset", type=str, nargs='+', required=True,
                        help="Datasets to include as figure rows, order preserved.")
    parser.add_argument("--model", type=str, default="qwen3-0.6b")
    parser.add_argument("--train_model", type=str, default=None,
                        help="If set and != --model, look for cross-model "
                             "generalization caches (RL trained on this model, "
                             "evaluated on --model's data).")
    parser.add_argument("--num_seeds", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=32)
    parser.add_argument("--label", type=str, default="real")
    parser.add_argument("--ckpt", type=str, nargs='+', choices=["best", "final"],
                        default=["best", "final"])
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--out_dir", type=str, default="per_question_scatter")
    args = parser.parse_args()

    det = 'det' if args.deterministic else 'sto'
    model_safe = args.model.replace('/', '_')
    train_model_safe = (args.train_model or args.model).replace('/', '_')
    is_cross = train_model_safe != model_safe
    train_seg = f"_train{train_model_safe}" if is_cross else ""
    os.makedirs(args.out_dir, exist_ok=True)

    # Pool-level (RL-independent) stats are the same for every ckpt/setting;
    # compute them once per dataset.
    pool_by_ds = {}
    for dataset in args.dataset:
        data = load_and_filter_data(args.data_path, [dataset], [args.model])
        if not data:
            print(f"  [skip] no data for {dataset}/{args.model}")
            continue
        pool = [_pool_stats(item) for item in data]
        pool_by_ds[dataset] = {
            'n_items': len(data),
            'accuracy': np.array([p[0] for p in pool]),
            'entropy': np.array([p[1] for p in pool]),
        }

    for ckpt in args.ckpt:
        # setting_tag -> {dataset: (accuracy, entropy, compute)}
        per_setting = defaultdict(dict)
        for dataset, pool in pool_by_ds.items():
            cache = discover_cache(args.cache_dir, dataset, model_safe,
                                   args.num_seeds, args.max_steps,
                                   args.label, det, ckpt,
                                   train_model_safe=train_model_safe)
            if not cache:
                print(f"  [skip] no new-format cache for {dataset} "
                      f"(model={args.model}, train_model={args.train_model or args.model}, "
                      f"seeds={args.num_seeds}, steps={args.max_steps}, "
                      f"label={args.label}, det={det}, ckpt={ckpt})")
                continue
            for setting_tag, seed_map in cache.items():
                compute = _aggregate_compute(seed_map, pool['n_items'])
                per_setting[setting_tag][dataset] = (
                    pool['accuracy'], pool['entropy'], compute)

        if not per_setting:
            continue

        for setting_tag in sorted(per_setting.keys()):
            out_name = (f"scatter_compute_vs_pool_{model_safe}{train_seg}_steps{args.max_steps}_"
                        f"seeds{args.num_seeds}_label{args.label}_{det}_{ckpt}_{setting_tag}.png")
            plot_setting(args.dataset, per_setting[setting_tag],
                         os.path.join(args.out_dir, out_name))


if __name__ == '__main__':
    main()
