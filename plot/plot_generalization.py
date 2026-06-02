"""Overlay RL scaling curves from multiple train models on one figure.

Reads `scaling_results_final.csv` from each train-model's figures dir:
  - figures/{eval}/                   (when train == eval, in-distribution)
  - figures/{eval}__from_{train}/     (cross-model generalization)

Plots, for every eval dataset, a single panel: accuracy vs. Total Samples
(the `compute` axis). Each RL curve is colored by *train* model. Baselines
are not drawn here.

Limits, axis labels, and visual style are imported from
`plot_scaling.py` so the overlay matches the per-model figures.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from plot_scaling import (
    DATASET_DISPLAY,
    LINE_KW,
    _apply_axis_limits,
    _plot_limits_for,
    _plot_with_clip,
)


# --- Color palette: one per train model. Extend if you need more. ---
TRAIN_COLORS = [
    '#E91E63',  # pink (matches RL color)
    '#FF9800',  # orange
    "#000000",  # black
    '#3F51B5',  # indigo
    '#009688',  # teal
    '#795548',  # brown
]
TRAIN_MARKERS = ['o', 's', 'D', '^', 'v', 'P']

# --- Human-readable display names for eval models (row titles). ---
EVAL_MODEL_DISPLAY = {
    'gpt-4.1-nano':      'GPT-4.1-nano',
    'qwen3-4b-instruct': 'Qwen3-4B-Instruct',
    'qwen3-0.6b':        'Qwen3-0.6B',
    'qwen3-1.7b':        'Qwen3-1.7B',
}

# --- Human-readable display names for train models in the legend. ---
# Edit as needed; any model not listed falls back to its raw name.
TRAIN_MODEL_DISPLAY = {
    'qwen3-0.6b':        'Qwen3-0.6B',
    'qwen3-1.7b':        'Qwen3-1.7B',
    'qwen3-4b-instruct': 'Qwen3-4B-Instruct',
    'gpt-4.1-nano':      'GPT-4.1-nano',
}


# --- Per-(dataset, eval_model) axis overrides for THIS plot only. ---
# Edit freely. Keys are (dataset, eval_model). Any of compute_xlim / ylim may
# be omitted; missing values fall back to PLOT_LIMITS in evaluate_scaling.py.
# Use None on either side of a tuple to leave that bound unchanged.
PLOT_OVERRIDES = {
    ('aime24', 'gpt-4.1-nano'):      {'compute_xlim': (10, 20), 'ylim': (0.362, 0.372)},
    ('aime25', 'gpt-4.1-nano'):      {'compute_xlim': (12, 20), 'ylim': (0.33, 0.3355)},
    ('aime24', 'qwen3-4b-instruct'): {'compute_xlim': (5, 15), 'ylim': (0.72, 0.735)},
    ('aime25', 'qwen3-4b-instruct'): {'compute_xlim': (6, 15), 'ylim': (0.56, 0.575)},
}


def _figures_subdir(figures_root, eval_model, train_model):
    """Match evaluate_scaling.py's figures-dir naming."""
    eval_safe = eval_model.replace('/', '_')
    train_safe = train_model.replace('/', '_')
    if eval_safe == train_safe:
        return os.path.join(figures_root, eval_safe)
    return os.path.join(figures_root, f"{eval_safe}__from_{train_safe}")


def _load_results_csv(path):
    """Return dict[dataset] = {'RL': [(param, t, c, tok, lat, acc, sem), ...],
                               'FixedN': [...], 'ASC': [...], 'ESC': [...]}."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            ds = r['dataset']
            method = r['method']
            param = r['param']
            t = float(r['avg_time_cost'])
            c = float(r['avg_compute_cost'])
            tok = float(r['avg_tokens'])
            lat = float(r['avg_latency'])
            acc = float(r['accuracy'])
            sem = float(r['accuracy_sem']) if r.get('accuracy_sem') else 0.0
            out.setdefault(ds, {}).setdefault(method, []).append(
                (param, t, c, tok, lat, acc, sem))
    return out


# ----------------------------------------------------------------
# Plotting helpers
# ----------------------------------------------------------------

def _plot_curve(ax, xs, ys, axis_kind, limits, color, marker, label, line_kw):
    """Sorted line+marker via _plot_with_clip for visual consistency."""
    if not xs:
        return
    sxy = sorted(zip(xs, ys))
    sx, sy = zip(*sxy)
    _plot_with_clip(ax, sx, sy, axis_kind=axis_kind, limits=limits,
                    marker=marker, color=color, label=label, **line_kw)


def _plot_rl_overlay(ax_c, rows_by_method, train_model, color, marker, limits):
    recs = rows_by_method.get('RL', [])
    if not recs:
        return
    cs   = [r[2] for r in recs]
    accs = [r[5] for r in recs]
    label = f'RL ({TRAIN_MODEL_DISPLAY.get(train_model, train_model)})'
    _plot_curve(ax_c, cs, accs, 'compute', limits, color, marker, label, LINE_KW)


def _style_axes(ax_c, dataset_name, eval_model, limits):
    dname = DATASET_DISPLAY.get(dataset_name, dataset_name)
    ename = EVAL_MODEL_DISPLAY.get(eval_model, eval_model)
    ax_c.set_xlabel('Average Total Samples', fontsize=18)
    ax_c.set_ylabel('Accuracy (%)', fontsize=18)
    ax_c.set_title(f'{dname} | {ename}', fontsize=20)
    _apply_axis_limits(ax_c, 'compute', limits)
    ax_c.grid(True, linestyle='--', alpha=0.7)
    ax_c.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_c.tick_params(labelsize=15)
    ax_c.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y * 100:.1f}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval_models', nargs='+', required=True,
                    help='One eval model per row in the figure.')
    ap.add_argument('--eval_dataset', nargs='+', required=True)
    ap.add_argument('--train_models', nargs='+', required=True,
                    help='List of train models to overlay (one RL curve each).')
    ap.add_argument('--figures_root', default='figures')
    ap.add_argument('--results_csv', default='scaling_results_final.csv')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--out_prefix', default='generalization')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load per-eval-model, per-train-model results
    all_data = {}  # eval_model -> train_model -> {dataset: {method: rows}}
    for em in args.eval_models:
        all_data[em] = {}
        for tm in args.train_models:
            csv_path = os.path.join(
                _figures_subdir(args.figures_root, em, tm), args.results_csv)
            data = _load_results_csv(csv_path)
            if not data:
                print(f'[warn] missing or empty: {csv_path}')
            else:
                print(f'[ok]   eval={em} train={tm}: {csv_path}')
            all_data[em][tm] = data

    num_rows = len(args.eval_models)
    num_cols = len(args.eval_dataset)
    fig, axes = plt.subplots(num_rows, num_cols,
                             figsize=(7 * num_cols, 6 * num_rows),
                             squeeze=False)

    for r_idx, em in enumerate(args.eval_models):
        for d_idx, ds in enumerate(args.eval_dataset):
            ax_c = axes[r_idx, d_idx]
            limits = dict(_plot_limits_for(ds, em))
            limits.update(PLOT_OVERRIDES.get((ds, em), {}))

            for i, tm in enumerate(args.train_models):
                color = TRAIN_COLORS[i % len(TRAIN_COLORS)]
                marker = TRAIN_MARKERS[i % len(TRAIN_MARKERS)]
                _plot_rl_overlay(ax_c, all_data[em].get(tm, {}).get(ds, {}),
                                 tm, color, marker, limits)

            _style_axes(ax_c, ds, em, limits)
            if d_idx != 0:
                ax_c.set_ylabel('')

    # Dedup figure-level legend at top
    seen = {}
    for ax in axes.ravel():
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl and lbl not in seen:
                seen[lbl] = h
    if seen:
        fig.legend(seen.values(), seen.keys(),
                   loc='upper center', ncol=min(len(seen), 6),
                   bbox_to_anchor=(0.5, 1.0), frameon=True, fontsize=20,
                   markerscale=2.0)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    out_path = os.path.join(args.out_dir, f'{args.out_prefix}.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved generalization overlay to {out_path}')


if __name__ == '__main__':
    main()
