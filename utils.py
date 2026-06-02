"""Shared utilities for the RL-guided CoT project."""
import os
import pickle
import numpy as np
from stable_baselines3.common.callbacks import EvalCallback


def _safe_tag(values):
    """Build a filesystem-safe tag from a string/list."""
    if isinstance(values, (list, tuple)):
        raw = "_".join(str(v) for v in values)
    else:
        raw = str(values)
    return raw.replace('/', '_').replace(' ', '_').lower()


def _run_dir_name(model_path):
    """Extract the run directory name (e.g. pt0.01_pc0) from a model path.
    Walks up the path skipping 'best' and 'seed*' segments.
    Handles layouts like:
      .../pt..pc/seed0/best/best_model.zip
      .../pt..pc/seed0/final_model.zip
      .../pt..pc/best/best_model.zip   (legacy, no seed)
      .../pt..pc/final_model.zip       (legacy, no seed)
    """
    parts = os.path.normpath(model_path).split(os.sep)
    # drop the file basename
    parts = parts[:-1]
    # walk back skipping 'best' and 'seed*'
    while parts and (parts[-1] == 'best' or parts[-1].startswith('seed')):
        parts.pop()
    return parts[-1] if parts else ''


def _parse_penalties(model_path):
    """Extract penalty_time (pt) and penalty_compute (pc) from a model path."""
    name = _run_dir_name(model_path)
    pt, pc = None, None
    for part in name.split('_'):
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
    return pt, pc



def load_and_filter_data(data_path, target_datasets=None, target_models=None):
    print(f"Loading data from {data_path}...")
    with open(data_path, 'rb') as f:
        all_data = pickle.load(f)

    filtered_data = all_data

    # Filter by Dataset
    if target_datasets is not None:
        filtered_data = [d for d in filtered_data if d['dataset_source'] in target_datasets]

    # Filter by Model
    if target_models is not None:
        filtered_data = [d for d in filtered_data if d['model_source'] in target_models]

    print(f"Filtered {len(filtered_data)} samples. Datasets: {target_datasets}, Models: {target_models}")
    return filtered_data


class PrefixedEvalCallback(EvalCallback):
    """
    EvalCallback with a TensorBoard/WandB recording prefix.
    Separates metrics from different datasets, e.g. eval_aime24/mean_reward.

    Parameters
    ----------
    save_best_on_tie : bool
        If True, also save the model when reward equals (not just exceeds)
        the current best, so the *last* occurrence of the best score is kept.
    """
    def __init__(self, eval_env, prefix="eval", save_best_on_tie=True, **kwargs):
        super().__init__(eval_env, **kwargs)
        self.prefix = prefix
        self.save_best_on_tie = save_best_on_tie

    def _on_step(self) -> bool:
        continue_training = super()._on_step()

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.last_mean_reward is not None:
                self.logger.record(f"{self.prefix}/mean_reward", float(self.last_mean_reward))
                if hasattr(self, 'last_mean_ep_length') and self.last_mean_ep_length is not None:
                    self.logger.record(f"{self.prefix}/mean_ep_length", float(self.last_mean_ep_length))
                if hasattr(self, '_is_success_buffer') and len(self._is_success_buffer) > 0:
                    self.logger.record(f"{self.prefix}/success_rate", np.mean(self._is_success_buffer))

                # EvalCallback uses strict >, so ties are not saved.
                # Re-save on tie so the *last* occurrence of best score is kept.
                if (self.save_best_on_tie
                        and self.best_model_save_path is not None
                        and float(self.last_mean_reward) == self.best_mean_reward):
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))

        return continue_training
