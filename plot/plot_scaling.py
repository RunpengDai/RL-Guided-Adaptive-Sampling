"""
Scaling-frontier figures, drawn from evaluate_scaling.py's results CSV.

Reads `figures/{eval_model}[__from_{train_model}]/{output_prefix}_results_{ckpt}.csv`
(written by evaluate_scaling.py) and renders two 2D figures per run, one row
per dataset:
    - count: Accuracy vs Rounds (time) | Accuracy vs Total Samples (compute)
    - seq:   Accuracy vs Sequential Tokens (latency) | Accuracy vs Total Tokens

Each method (RL / SC / ASC / ESC) is a curve of accuracy vs the relevant cost;
RL additionally shows a 95%-SEM band / error bars.

This module also holds the shared plotting primitives (axis limits, styles,
segment-clipped line drawing) reused by plot_generalization.py.

Example:
    python plot/plot_scaling.py \
        --eval_dataset aime24 aime25 hmmt25 \
        --eval_model qwen3-0.6b \
        --output_prefix scaling --ckpt final
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


# ============================================================
# Scaling plot axis limits (USER-EDITABLE)
# ------------------------------------------------------------
# Per-(dataset, model) x/y axis limits for the Scaling plots.
# Lookup key is (dataset_name, model_name). 'default' is used as
# fallback for any (dataset, model) not listed below.
# Each entry overrides only the keys it sets; missing keys fall
# back to the 'default' entry.
#
# Limits also control the dashed-out-of-range rendering: any
# line segment whose endpoints fall outside the (xlim, ylim)
# box is drawn with a dashed linestyle instead of solid.
#
# Set a value to None to disable that bound (e.g. ylim=(0.0, None)
# leaves the upper y bound unconstrained).
# ============================================================
PLOT_LIMITS = {
    'default': {
        'time_xlim':    (2, 32),
        'compute_xlim': (1, 32),
        'ylim':         (None, None),
    },
    ('aime24', 'qwen3-0.6b'): {'ylim': (0.216, 0.227), 'time_xlim': (2, 30), 'compute_xlim': (12, 32), 'token_xlim': (2.3e5, 5e5), 'latency_xlim': (9e4, 5e5)},
    ('aime25', 'qwen3-0.6b'): {'ylim': (0.29, 0.301), 'time_xlim': (2, 28), 'compute_xlim': (12, 32), 'token_xlim': (2e5, 4.5e5), 'latency_xlim': (8e4, 5e5)},
    ('aime24', 'qwen3-4b-instruct'): {'ylim': (0.71, 0.735), 'time_xlim': (2, 18), 'compute_xlim': (4, 32), 'latency_xlim': (2.5e4, 2e5), 'token_xlim': (4e4, 2.5e5)},
    ('aime25', 'qwen3-4b-instruct'): {'ylim': (0.55, 0.576), 'time_xlim': (2, 20), 'compute_xlim': (5, 32), 'latency_xlim': (3e4, 2e5), 'token_xlim': (5.5e4, 2.5e5)},
    ('hmmt25', 'qwen3-4b-instruct'): {'ylim': (0.33, 0.338), 'time_xlim': (2, 22), 'compute_xlim': (6, 32)},
    ('aime24', 'gpt-4.1-nano'): {'ylim': (0.36, 0.372), 'compute_xlim': (10, 32), 'latency_xlim': (2.5e4, 2.5e5), 'token_xlim': (4e4, 2.5e5)},
    ('aime25', 'gpt-4.1-nano'): {'ylim': (0.33, 0.336), 'compute_xlim': (12, 32), 'latency_xlim': (3e4, 2.5e5), 'token_xlim': (5.5e4, 2.5e5)},
}


def _plot_limits_for(dataset_name, model_name):
    """Return merged plot limits for (dataset, model), with 'default' fallback."""
    base = dict(PLOT_LIMITS.get('default', {}))
    base.update(PLOT_LIMITS.get((dataset_name, model_name), {}))
    return base


def _xlim_key_for(axis_kind):
    return {'time': 'time_xlim', 'compute': 'compute_xlim',
            'token': 'token_xlim', 'latency': 'latency_xlim'}[axis_kind]


def _apply_axis_limits(ax, axis_kind, limits):
    """Apply x/y limits to an axes. axis_kind ∈ {'time', 'compute', 'token', 'latency'}."""
    xlim = limits.get(_xlim_key_for(axis_kind))
    ylim = limits.get('ylim')
    if xlim is not None:
        lo, hi = xlim
        if lo is not None or hi is not None:
            ax.set_xlim(left=lo, right=hi)
    if ylim is not None:
        lo, hi = ylim
        if lo is not None or hi is not None:
            ax.set_ylim(bottom=lo, top=hi)


# ── Pretty display names for datasets ──
DATASET_DISPLAY = {
    'aime24': 'AIME24',
    'aime25': 'AIME25',
    'hmmt25': 'HMMT25',
}

# ── Shared plot style ──
STYLE = {
    'rl':    dict(color='#E91E63', marker='o', label='RL-Guided'),
    'fixn':  dict(color='#1F4E79', marker='^', label='SC'),
    'asc':   dict(color='#2E86C1', marker='D', label='ASC'),
    'esc':   dict(color='#16A085', marker='s', label='ESC'),
}
LINE_KW = dict(linewidth=4, markersize=14, markeredgecolor='none', markeredgewidth=0)

# Map CSV method name -> STYLE key.
_METHOD_STYLE = {'RL': 'rl', 'FixedN': 'fixn', 'ASC': 'asc', 'ESC': 'esc'}
# Map an axis_kind to the per-point cost field read from the CSV.
_AXIS_FIELD = {'time': 'time', 'compute': 'compute', 'token': 'tokens', 'latency': 'latency'}


def _plot_with_clip(ax, x, y, axis_kind, limits, marker=None, color=None,
                    label=None, **kwargs):
    """Plot x/y so that each segment between consecutive points is:
      - solid  if BOTH endpoints lie inside the (xlim, ylim) box,
      - dashed otherwise (i.e. at least one endpoint is out of range).

    Markers (if any) are drawn at every data point regardless of range.
    The legend label is attached to a single proxy line (solid).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return

    xlim = limits.get(_xlim_key_for(axis_kind)) or (None, None)
    ylim = limits.get('ylim') or (None, None)
    xlo = -math.inf if xlim[0] is None else xlim[0]
    xhi =  math.inf if xlim[1] is None else xlim[1]
    ylo = -math.inf if ylim[0] is None else ylim[0]
    yhi =  math.inf if ylim[1] is None else ylim[1]
    inside = (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)

    line_kwargs = dict(kwargs)
    line_kwargs.pop('linestyle', None)
    line_kwargs.pop('ls', None)
    if color is not None:
        line_kwargs['color'] = color

    # Build solid / dashed paths segment-by-segment, separating disjoint runs
    # with NaNs so matplotlib lifts the pen between them.
    solid_x, solid_y = [], []
    dashed_x, dashed_y = [], []
    for i in range(len(x) - 1):
        seg_x = [x[i], x[i + 1]]
        seg_y = [y[i], y[i + 1]]
        if inside[i] and inside[i + 1]:
            solid_x.extend(seg_x + [np.nan])
            solid_y.extend(seg_y + [np.nan])
        else:
            dashed_x.extend(seg_x + [np.nan])
            dashed_y.extend(seg_y + [np.nan])

    label_attached = False
    # Proxy handle: invisible zero-length plot that shows line + marker in legend.
    if label is not None:
        ax.plot([], [], linestyle='-',
                marker=marker if marker is not None else 'None',
                label=label, **line_kwargs)
        label_attached = True
    if solid_x:
        ax.plot(solid_x, solid_y, linestyle='-', marker=None,
                **line_kwargs)
    if dashed_x:
        ax.plot(dashed_x, dashed_y, linestyle='--', marker=None,
                label=None if label_attached else label, **line_kwargs)
    # Markers at every data point.
    if marker is not None:
        ax.plot(x, y, linestyle='None', marker=marker, **line_kwargs)


def _annotate_repel(ax, xs, ys, labels, fontsize=6, color='darkred'):
    """Annotate scatter points with automatic label repulsion.

    Uses adjustText if installed; silently skips repulsion otherwise.
    """
    texts = []
    for x, y, lbl in zip(xs, ys, labels):
        t = ax.text(x, y, lbl, fontsize=fontsize, color=color,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.6, lw=0))
        texts.append(t)
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax,
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.5),
                    expand=(1.2, 1.4), force_text=(0.5, 0.8))
    except ImportError:
        pass


# ============================================================
# CSV -> per-(dataset, method) points
# ============================================================
def _figures_dir(figures_root, eval_model, train_model):
    """Match evaluate_scaling.py's figures-dir naming."""
    eval_safe = eval_model.replace('/', '_')
    train_safe = (train_model or eval_model).replace('/', '_')
    if train_safe != eval_safe:
        return os.path.join(figures_root, f"{eval_safe}__from_{train_safe}")
    return os.path.join(figures_root, eval_safe)


def _read_results_csv(path):
    """Return {dataset: {method: [point_dict, ...]}} from the results CSV."""
    out = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r['dataset']][r['method']].append({
                'param':   r['param'],
                'time':    float(r['avg_time_cost']),
                'compute': float(r['avg_compute_cost']),
                'tokens':  float(r['avg_tokens']),
                'latency': float(r['avg_latency']),
                'acc':     float(r['accuracy']),
                'sem':     float(r['accuracy_sem']) if r.get('accuracy_sem') else 0.0,
            })
    return out


def _rl_label(param):
    """'pt0.0_pc0.0075' -> 'pt0pc0.0075' for compact point annotations."""
    pt = pc = None
    for part in param.split('_'):
        if part.startswith('pt'):
            try:
                pt = float(part[2:])
            except ValueError:
                pass
        elif part.startswith('pc'):
            try:
                pc = float(part[2:])
            except ValueError:
                pass
    if pt is not None and pc is not None:
        return f'pt{pt:g}pc{pc:g}'
    return param


# ============================================================
# Drawing
# ============================================================
def _plot_baseline(ax, points, axis_kind, limits, style_key, annotate=None):
    """Draw one baseline method's accuracy-vs-cost curve, sorted by cost."""
    if not points:
        return
    field = _AXIS_FIELD[axis_kind]
    pts = sorted(points, key=lambda p: p[field])
    xs = [p[field] for p in pts]
    ys = [p['acc'] for p in pts]
    st = STYLE[style_key]
    _plot_with_clip(ax, xs, ys, axis_kind=axis_kind, limits=limits,
                    marker=st['marker'], color=st['color'], label=st['label'], **LINE_KW)
    if annotate is not None:
        for p in pts:
            ax.annotate(annotate(p['param']), (p[field], p['acc']),
                        textcoords='offset points', xytext=(3, 2),
                        fontsize=6, color=st['color'])


def _plot_rl(ax, points, axis_kind, limits, scatter_with_ci, show_param_labels):
    """Draw the RL curve with a 95%-SEM band (or error bars on the time axis)."""
    if not points:
        return
    field = _AXIS_FIELD[axis_kind]
    xs = np.asarray([p[field] for p in points], dtype=float)
    ys = np.asarray([p['acc'] for p in points], dtype=float)
    ci = np.asarray([p['sem'] for p in points], dtype=float)
    order = np.argsort(xs)
    xs, ys, ci = xs[order], ys[order], ci[order]
    labels = [_rl_label(points[i]['param']) for i in order]
    st = STYLE['rl']

    if scatter_with_ci:
        ax.errorbar(xs, ys, yerr=ci, fmt=st['marker'], linestyle='-',
                    color=st['color'], markersize=LINE_KW['markersize'],
                    markeredgecolor='white', markeredgewidth=LINE_KW['markeredgewidth'],
                    linewidth=LINE_KW['linewidth'], elinewidth=1.5, capsize=3,
                    label=st['label'])
    else:
        ax.plot(xs, ys, color=st['color'], marker=st['marker'],
                linewidth=LINE_KW['linewidth'], markersize=LINE_KW['markersize'],
                markeredgecolor='white', markeredgewidth=LINE_KW['markeredgewidth'],
                label=st['label'])
        if len(xs) >= 2:
            ax.fill_between(xs, ys - ci, ys + ci, color=st['color'],
                            alpha=0.15, linewidth=0)

    if show_param_labels:
        _annotate_repel(ax, xs, ys, labels)


# Per-axis styling: (xlabel, title suffix, integer x-ticks, log x-scale).
_AXIS_CFG = {
    'time':    ('Average Rounds', 'Accuracy vs Rounds', True, False),
    'compute': ('Average Total Samples', 'Accuracy vs Total Samples', True, False),
    'latency': ('Average Sequential Tokens (log scale)', 'Accuracy vs Sequential Tokens', False, True),
    'token':   ('Average Total Tokens (log scale)', 'Accuracy vs Total Tokens', False, True),
}


def _draw_axis(ax, methods, axis_kind, limits, dataset_name, show_param_labels):
    """Draw all methods for one (dataset, axis_kind) panel and style the axes."""
    # Baselines first, RL on top.
    _plot_baseline(ax, methods.get('FixedN', []), axis_kind, limits, 'fixn')
    asc_ann = (lambda p: f"t={float(p.split('=')[-1]):g}") if show_param_labels else None
    esc_ann = (lambda p: f"K={int(float(p.split('=')[-1]))}") if show_param_labels else None
    _plot_baseline(ax, methods.get('ASC', []), axis_kind, limits, 'asc', annotate=asc_ann)
    _plot_baseline(ax, methods.get('ESC', []), axis_kind, limits, 'esc', annotate=esc_ann)
    _plot_rl(ax, methods.get('RL', []), axis_kind, limits,
             scatter_with_ci=(axis_kind == 'time'), show_param_labels=show_param_labels)

    dname = DATASET_DISPLAY.get(dataset_name, dataset_name)
    xlabel, title_suffix, integer_ticks, log_scale = _AXIS_CFG[axis_kind]
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel('Accuracy (%)', fontsize=18)
    ax.set_title(f'{dname} – {title_suffix}', fontsize=20)
    if log_scale:
        ax.set_xscale('log')
    _apply_axis_limits(ax, axis_kind, limits)
    if integer_ticks:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.tick_params(labelsize=15)
    else:
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
        ax.tick_params(which='both', labelsize=18)


def _polish_axes(axes):
    """Right column hides ylabel; non-bottom rows hide xlabel; y-ticks as xx.x%."""
    pct_fmt = FuncFormatter(lambda y, _: f'{y * 100:.1f}')
    nrows, ncols = axes.shape
    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r, c]
            ax.yaxis.set_major_formatter(pct_fmt)
            if c != 0:
                ax.set_ylabel('')
            if r != nrows - 1:
                ax.set_xlabel('')


def _save_2d(fig, axes, out_path):
    """Add a deduped figure-level legend at the top and save."""
    seen_labels = {}
    for ax_row in axes:
        for ax in ax_row:
            for h, lbl in zip(*ax.get_legend_handles_labels()):
                if lbl and lbl not in seen_labels:
                    seen_labels[lbl] = h
    if seen_labels:
        fig.legend(seen_labels.values(), seen_labels.keys(),
                   loc='upper center', ncol=len(seen_labels),
                   bbox_to_anchor=(0.5, 1.02), frameon=True, fontsize=26,
                   markerscale=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 2D plot to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures_dir", type=str, default="figures",
                        help="Root figures dir; the eval-model subfolder is derived.")
    parser.add_argument("--eval_dataset", type=str, nargs='+',
                        default=['aime24', 'aime25', 'hmmt25'],
                        help="Datasets as figure rows, order preserved.")
    parser.add_argument("--eval_model", type=str, default='qwen3-0.6b')
    parser.add_argument("--train_model", type=str, default=None,
                        help="If set and != --eval_model, read the cross-model "
                             "generalization figures dir.")
    parser.add_argument("--output_prefix", type=str, default="scaling")
    parser.add_argument("--ckpt", type=str, choices=["best", "final"], default="final")
    parser.add_argument("--hide_param_labels", action="store_true", default=False,
                        help="Hide small parameter labels (ASC t=..., ESC K=..., RL pt/pc).")
    args = parser.parse_args()
    show_param_labels = not args.hide_param_labels

    fig_dir = _figures_dir(args.figures_dir, args.eval_model, args.train_model)
    csv_path = os.path.join(fig_dir, f"{args.output_prefix}_results_{args.ckpt}.csv")
    if not os.path.exists(csv_path):
        print(f"[error] results CSV not found: {csv_path}\n"
              f"        Run evaluate_scaling.py first.")
        return

    rows_by_ds = _read_results_csv(csv_path)
    datasets = args.eval_dataset
    n = len(datasets)

    fig_count, axes_count = plt.subplots(n, 2, figsize=(16, 6 * n))
    fig_seq, axes_seq = plt.subplots(n, 2, figsize=(16, 6 * n))
    if n == 1:
        axes_count = axes_count.reshape(1, 2)
        axes_seq = axes_seq.reshape(1, 2)

    for idx, dataset_name in enumerate(datasets):
        limits = _plot_limits_for(dataset_name, args.eval_model)
        methods = rows_by_ds.get(dataset_name, {})
        if not methods:
            print(f"  [warn] no rows for {dataset_name} in {csv_path}")
        # count figure: time | compute ; seq figure: latency | tokens
        _draw_axis(axes_count[idx, 0], methods, 'time', limits, dataset_name, show_param_labels)
        _draw_axis(axes_count[idx, 1], methods, 'compute', limits, dataset_name, show_param_labels)
        _draw_axis(axes_seq[idx, 0], methods, 'latency', limits, dataset_name, show_param_labels)
        _draw_axis(axes_seq[idx, 1], methods, 'token', limits, dataset_name, show_param_labels)

    _polish_axes(axes_count)
    _polish_axes(axes_seq)
    _save_2d(fig_count, axes_count,
             os.path.join(fig_dir, f"{args.output_prefix}_{args.ckpt}_count.png"))
    _save_2d(fig_seq, axes_seq,
             os.path.join(fig_dir, f"{args.output_prefix}_{args.ckpt}_seq.png"))
    print("\nAll plots saved.")


if __name__ == "__main__":
    main()
