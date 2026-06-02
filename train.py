"""
Training script for CoTEnv (multi-sample action space).

Action space: {0: stop, 1: K=1, 2: K=2, 3: K=4}
Two penalty terms: penalty_time (per round) and penalty_compute (per sample).
"""
import argparse
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor
from env import CoTEnv
from utils import load_and_filter_data, PrefixedEvalCallback, _safe_tag


class StatsCallback(BaseCallback):
    """
    Accumulates per-episode stats from the info dict produced by CoTEnv._terminate()
    and logs them to wandb every `log_freq` *completed episodes* (not steps).
    This avoids sawtooth patterns caused by PPO rollout size / log_freq misalignment.
    """
    def __init__(self, log_freq=200, use_wandb=True, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.use_wandb = use_wandb
        self.episode_count = 0
        self._reset_buffers()

    def _reset_buffers(self):
        self.buf_samples = []
        self.buf_rounds  = []
        self.buf_correct = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode_total_samples" not in info:
                continue
            self.buf_samples.append(info["episode_total_samples"])
            self.buf_rounds.append(info["episode_time_rounds"])
            self.buf_correct.append(info["episode_correct"])
            self.episode_count += 1

        if self.episode_count >= self.log_freq:
            log_dict = {
                "avg_compute_per_traj": np.mean(self.buf_samples),
                "avg_time_rounds_per_traj": np.mean(self.buf_rounds),
                "avg_correct": np.mean(self.buf_correct),
            }
            if self.use_wandb:
                import wandb
                wandb.log(log_dict, step=self.num_timesteps)
            self.episode_count = 0
            self._reset_buffers()
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/processed_cot_pool.pkl")

    # Dataset Selection
    parser.add_argument("--train_dataset", type=str, nargs='+', default=['dapo'])
    parser.add_argument("--eval_dataset", type=str, nargs='+', default=["aime24"])

    # Model Selection
    parser.add_argument("--train_model", type=str, nargs='+', default=["Qwen3-0.6B"])
    parser.add_argument("--eval_model", type=str, nargs='+', default=["Qwen3-0.6B"])

    # RL Params – two penalties
    parser.add_argument("--penalty_time", type=float, default=0, help="Penalty per time round")
    parser.add_argument("--penalty_compute", type=float, default=0, help="Penalty per sample drawn")
    parser.add_argument("--use_real_label", action="store_true", default=False, help="Use gold answer as label instead of majority vote (for TRAIN env reward)")
    parser.add_argument("--label_window", type=int, default=0,
                        help="Number of samples used to compute the majority-vote training "
                             "label. 0 (default) = same as --max_steps. Set e.g. 128 to vote "
                             "over the full CoT pool while still capping the agent budget at "
                             "--max_steps. Ignored when --use_real_label is set.")
    parser.add_argument("--output_suffix", type=str, default="",
                        help="Suffix appended to the model_group output dir, e.g. "
                             "'v2'. Lets multiple runs of the same "
                             "(train_dataset, train_model) live in separate directories.")
    parser.add_argument("--eval_use_real_label", action="store_true", default=True,
                        help="Use gold answer as label for the EVAL env (best-checkpoint criterion). ")
    parser.add_argument("--n_eval_episodes", type=int, default=5000,
                        help="Number of random eval episodes when --eval_full_dataset is False.")
    parser.add_argument("--steps", type=int, default=1000000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_steps", type=int, default=32, help="Max sample budget per episode")

    # Eval & WandB
    parser.add_argument("--wandb_project", type=str, default="cot-stopping")
    parser.add_argument("--use_wandb", action="store_true", default=False,
                        help="Enable wandb logging (off by default for large sweeps)")
    parser.add_argument("--run_prefix", type=str, default="", help="Prefix for wandb run name, e.g. 'large_net'")
    parser.add_argument("--eval_freq", type=int, default=50000)
    parser.add_argument("--no_eval", action="store_true", default=False,
                        help="Disable PrefixedEvalCallback (skips per-dataset eval and best-model saving).")
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0, help="Training seed")
    parser.add_argument("--train_subset_size", type=int, default=0,
                        help="If >0, use the first N items of the training set "
                             "(for training-set scaling experiments). 0 = use all.")

    args = parser.parse_args()

    training_set_tag = _safe_tag(args.train_dataset)
    label_tag = _safe_tag(args.train_model)
    model_group = f"{training_set_tag}_{label_tag}"
    if args.output_suffix:
        model_group = f"{model_group}_{args.output_suffix}"
    run_tag = f"pt{args.penalty_time:g}_pc{args.penalty_compute:g}"
    seed_tag = f"seed{args.seed}"
    run_name = f"{args.run_prefix + '_' if args.run_prefix else ''}{model_group}_{run_tag}_{seed_tag}"

    if args.use_wandb:
        import wandb
        from wandb.integration.sb3 import WandbCallback
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=vars(args),
            sync_tensorboard=True,
        )
        tb_log_dir = f"runs/{wandb.run.id}"
    else:
        wandb = None
        WandbCallback = None
        tb_log_dir = None

    # Setup Train Env
    train_data = load_and_filter_data(args.data_path, args.train_dataset, args.train_model)
    if args.train_subset_size and args.train_subset_size > 0:
        if args.train_subset_size >= len(train_data):
            print(f"[train] --train_subset_size={args.train_subset_size} >= dataset size "
                  f"({len(train_data)}); using full set.")
        else:
            train_data = train_data[:args.train_subset_size]
            print(f"[train] Using first {len(train_data)} items of training set.")
    env_kwargs = {
        'max_steps': args.max_steps,
        'penalty_time': args.penalty_time,
        'penalty_compute': args.penalty_compute,
        'use_real_label': args.use_real_label,
        'label_window': args.label_window,
    }
    env = CoTEnv(train_data, **env_kwargs)

    base_save_path = os.path.join("models", model_group, run_tag, seed_tag)
    os.makedirs(base_save_path, exist_ok=True)

    # Callbacks
    callback_list_items = []
    if args.use_wandb:
        callback_list_items.append(WandbCallback(verbose=2))
    callback_list_items.append(StatsCallback(log_freq=1000, use_wandb=args.use_wandb))

    if not args.no_eval:
        eval_env_kwargs = dict(env_kwargs)
        eval_env_kwargs['use_real_label'] = args.eval_use_real_label
        for i, ds_name in enumerate(args.eval_dataset):
            ds_eval_data = load_and_filter_data(args.data_path, [ds_name], args.eval_model)
            ds_eval_env = Monitor(CoTEnv(ds_eval_data, **eval_env_kwargs))

            best_model_path = f"{base_save_path}/best" if i == 0 else None

            n_ep = args.n_eval_episodes

            eval_cb = PrefixedEvalCallback(
                eval_env=ds_eval_env,
                prefix=f"eval_{ds_name}",
                best_model_save_path=best_model_path,
                log_path=f"{base_save_path}/logs_{ds_name}",
                eval_freq=args.eval_freq,
                deterministic=args.deterministic,
                render=False,
                n_eval_episodes=n_ep,
            )
            callback_list_items.append(eval_cb)
            print(f"[train] eval[{ds_name}] use_real_label="
                  f"{eval_env_kwargs['use_real_label']}, n_eval_episodes={n_ep}")
    else:
        print("[train] Eval callback disabled (--no_eval). No best/ checkpoint will be saved.")

    callbacks = CallbackList(callback_list_items)

    # PPO with slightly larger network for the 4-action space
    policy_kwargs = dict(net_arch=[32, 64, 64, 32])

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=args.lr,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tb_log_dir,
        gamma=1,
        device="cpu",
        ent_coef=0,
        seed=args.seed,
    )

    print(f"Starting training for {args.steps} steps...")
    model.learn(total_timesteps=args.steps, callback=callbacks)

    save_path = f"{base_save_path}/final_model"
    model.save(save_path)
    print(f"Model saved to {save_path}")
    if args.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
