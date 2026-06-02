"""Auto-fill the main LaTeX table from per-model `scaling_results_final.csv`.

Reads:  figures/{model_dir}/scaling_results_final.csv
Picks:  SC@32 = FixedN n=32, ASC = threshold=0.95, ESC = window_size=5,
        RL-guided = pt0.0_pc0.0075
For each model, emits the 4 LaTeX body rows (SC@32, ASC, ESC, RL-guided) plus
the Avg. column with percent change vs SC@32.

Usage:
    python make_main_table.py                       # all default models
    python make_main_table.py --models qwen3-0.6b   # subset
"""

import argparse
import csv
import os

# (csv folder name, pretty name shown in \textit{Model: ...})
DEFAULT_MODELS = [
    ('qwen3-0.6b',         'Qwen3-0.6B-Thinking'),
    ('qwen3-1.7b',         'Qwen3-1.7B-Thinking'),
    ('qwen3-4b-instruct',  'Qwen3-4B-Instruct-Thinking'),
    ('gpt-4.1-nano',       'GPT-4.1-nano'),
]

DEFAULT_DATASETS = ['aime24', 'aime25', 'hmmt25']

# Method label -> (csv method column, csv param column value)
METHODS = [
    ('SC@32',     ('FixedN', 'n=32')),
    ('ASC',       ('ASC',    'threshold=0.95')),
    ('ESC',       ('ESC',    'window_size=5')),
    ('RL-guided', ('RL',     'pt0.0_pc0.0075')),
]

METRIC_VIEWS = {
    'time_compute': {
        'title': '% ===== Main table body: time + compute =====',
        'metric_keys': ('rounds', 'samples'),
    },
    'token_latency': {
        'title': '% ===== Main table body: tokens + latency =====',
        'metric_keys': ('latency', 'tokens'),
    },
}


def fmt_num(x):
    if x is None:
        return '--'
    if x >= 1000:
        return f'{x / 1000:.1f}k'
    return f'{x:.1f}'


def fmt_acc(acc, sem=None):
    s = f'{acc * 100:.1f}'
    if sem is not None and sem > 0:
        s += f'$_{{\\pm{sem * 100:.2f}}}$'
    return s


def fmt_pct(p):
    color = 'red' if p < 0 else 'green!80!black'
    sign = '+' if p > 0 else ''
    return (f' \\textsuperscript{{\\scriptsize'
            f'(\\textcolor{{{color}}}{{{sign}{p:.1f}\\%}})}}')


def load_csv(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[(r['dataset'], r['method'], r['param'])] = r
    return out


def get_metric(rows, dataset, method_tag):
    method, param = method_tag
    r = rows.get((dataset, method, param))
    if r is None:
        return None
    return {
        'acc':     float(r['accuracy']),
        'sem':     float(r['accuracy_sem']) if r.get('accuracy_sem') else 0.0,
        'rounds':  float(r['avg_time_cost']),
        'samples': float(r['avg_compute_cost']),
        'tokens':  float(r['avg_tokens']),
        'latency': float(r['avg_latency']),
    }


def emit_model_block(model_dir, model_pretty, csv_dir, csv_name, datasets,
                    cost_key, aux_key):
    path = os.path.join(csv_dir, model_dir, csv_name)
    if not os.path.exists(path):
        print(f'% MISSING: {path}')
        return
    rows = load_csv(path)
    print(f'\\multicolumn{{13}}{{l}}{{\\textit{{Model: {model_pretty}}}}} \\\\')
    print('\\midrule')

    baselines = {ds: get_metric(rows, ds, METHODS[0][1]) for ds in datasets}

    for name, tag in METHODS:
        cells = [name]
        sum_acc = sum_cost = sum_aux = 0.0
        sum_base_cost = sum_base_aux = 0.0
        n_ok = 0
        for ds in datasets:
            m = get_metric(rows, ds, tag)
            if m is None:
                cells += ['--', '--', '--']
                continue
            acc_str = fmt_acc(m['acc'], m['sem'] if name == 'RL-guided' else None)
            cells += [acc_str, fmt_num(m[cost_key]), fmt_num(m[aux_key])]
            sum_acc += m['acc']
            sum_cost += m[cost_key]
            sum_aux += m[aux_key]
            b = baselines.get(ds)
            if b is not None:
                sum_base_cost += b[cost_key]
                sum_base_aux += b[aux_key]
            n_ok += 1

        if n_ok > 0:
            avg_acc = sum_acc / n_ok
            avg_cost = sum_cost / n_ok
            avg_aux = sum_aux / n_ok
            cost_str = fmt_num(avg_cost)
            aux_str = fmt_num(avg_aux)
            if name != 'SC@32' and sum_base_cost > 0 and sum_base_aux > 0:
                pct_cost = (sum_cost - sum_base_cost) / sum_base_cost * 100
                pct_aux = (sum_aux - sum_base_aux) / sum_base_aux * 100
                cost_str += fmt_pct(pct_cost)
                aux_str += fmt_pct(pct_aux)
            cells += [fmt_acc(avg_acc), cost_str, aux_str]
        else:
            cells += ['--', '--', '--']

        print(' & '.join(cells) + r' \\')
    print('\\midrule')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--figures_dir', default='figures')
    parser.add_argument('--csv_name', default='scaling_results_final.csv')
    parser.add_argument('--datasets', nargs='+', default=DEFAULT_DATASETS)
    parser.add_argument('--models', nargs='+', default=None,
                        help='Subset of model dir names to emit (default: all).')
    parser.add_argument('--views', nargs='+',
                        choices=sorted(METRIC_VIEWS.keys()),
                        default=['time_compute', 'token_latency'],
                        help='Which metric table variants to emit.')
    args = parser.parse_args()

    models = DEFAULT_MODELS
    if args.models:
        wanted = set(args.models)
        models = [m for m in DEFAULT_MODELS if m[0] in wanted]

    for i, view_name in enumerate(args.views):
        view = METRIC_VIEWS[view_name]
        cost_key, aux_key = view['metric_keys']
        print(view['title'])
        for model_dir, model_pretty in models:
            emit_model_block(model_dir, model_pretty,
                             args.figures_dir, args.csv_name, args.datasets,
                             cost_key, aux_key)
        if i != len(args.views) - 1:
            print('')


if __name__ == '__main__':
    main()
