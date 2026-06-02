from gymnasium import spaces
import gymnasium as gym
import numpy as np

# ============================================================
# New multi-sample environment
# ============================================================
#
# Action space: Discrete(4)
#   0 -> stop
#   1 -> sample K=1 in parallel
#   2 -> sample K=2
#   3 -> sample K=4
#
# Two cost dimensions per step:
#   time_cost:    +1 per round (parallel execution, regardless of K)
#   compute_cost: +K per round  (total samples drawn)
#
# Reward = correctness (+1/-1) - penalty_time * time_rounds - penalty_compute * total_samples
# ============================================================

# Map action index -> number of new samples to draw
ACTION_TO_K = {0: 0, 1: 1, 2: 2, 3: 4}
NUM_ACTIONS = len(ACTION_TO_K)  # 4


class CoTEnv(gym.Env):
    """
    Multi-objective CoT sampling environment.

    At each round the agent picks how many samples to draw in parallel
    (K ∈ {1, 2, 4}) or decides to stop (action 0).
    Reset yields an empty state (zero samples drawn); the agent decides
    everything from the first step.

    Observation: top-`num_tops` raw answer counts + normalized entropy
        + sample progress (`total_samples / max_steps`), so the agent knows
        how much budget has been used.
    """

    def __init__(
        self,
        dataset,
        max_steps=128,
        penalty_time=0.01,
        penalty_compute=0.001,
        num_tops=5,
        use_real_label=False,
        label_window=0,
    ):
        super().__init__()
        self.dataset = dataset
        self.max_steps = max_steps       # total sample budget
        self.penalty_time = penalty_time
        self.penalty_compute = penalty_compute
        self.use_real_label = use_real_label  # use gold answer instead of majority vote
        # Window (number of samples) used to compute the majority-vote label.
        # <=0 means "same as max_steps" (legacy behavior). Pass e.g. 128 to vote
        # over the full CoT pool while still capping the agent's budget at
        # max_steps.
        self.label_window = int(label_window) if label_window else 0

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.num_tops = num_tops
        obs_dim = num_tops + 2  # counts + time_rounds + total_samples
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Reset helpers (compatible interface for the evaluation code)
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = np.random.randint(len(self.dataset))
        data = self.dataset[idx]
        self.current_data_item = data

        indices = list(range(len(data['sample_ids'])))
        np.random.shuffle(indices)
        return self._reset_with_indices(data, indices)

    def reset_with_data(self, data, shuffled_indices):
        self.current_data_item = data
        return self._reset_with_indices(data, shuffled_indices)

    def _reset_with_indices(self, data, indices):
        self.current_ids = [data['sample_ids'][i] for i in indices]

        # Start with zero samples; agent decides everything
        self.step_idx = 0            # number of samples consumed so far
        self.time_rounds = 0         # number of parallel rounds executed
        self.total_samples = 0       # cumulative samples drawn
        self.counts = {}             # answer_id -> count
        return self._get_obs(), {}

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _get_obs(self):
        eps = 1e-8

        # Sort answers by count.
        sorted_items = sorted(self.counts.items(), key=lambda x: x[1], reverse=True)

        total = self.total_samples

        # Top-`num_tops` raw answer counts (sorted descending).
        obs_freqs = np.zeros(self.num_tops, dtype=np.float32)

        fill = min(self.num_tops, len(sorted_items))
        for i in range(fill):
            obs_freqs[i] = float(sorted_items[i][1])


        # Normalized entropy over all observed answer classes.
        if len(sorted_items) > 1:
            probs = np.array(
                [float(cnt) / total for _, cnt in sorted_items],
                dtype=np.float32,
            )
            entropy = -float(np.sum(probs * np.log(probs + eps)))
            norm_entropy = entropy / float(np.log(len(probs) + eps))
        else:
            norm_entropy = 0.0

        # Compute progress.
        sample_progress = float(self.total_samples) / self.max_steps

        extra = np.array(
            [
                norm_entropy,
                sample_progress,
            ],
            dtype=np.float32,
        )

        return np.concatenate([obs_freqs, extra]).astype(np.float32)
    
    # def _get_obs(self): Alternative setting, also works well
    #     sorted_items = sorted(self.counts.items(), key=lambda x: x[1], reverse=True)
    #     k = self.observation_space.shape[0] - 2  # num_tops

    #     obs_counts = np.zeros(k, dtype=np.float32)
    #     fill = min(k, len(sorted_items))
    #     for i in range(fill):
    #         obs_counts[i] = sorted_items[i][1]

    #     progress = np.array([self.time_rounds, self.total_samples], dtype=np.float32)

    #     return np.concatenate([obs_counts, progress])

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        action = int(action)
        k = ACTION_TO_K[action]

        # Stop action or budget exhausted
        if k == 0 or self.step_idx >= self.max_steps:
            return self._terminate()

        # Clamp K so we don't exceed max_steps
        remaining = self.max_steps - self.step_idx
        k = min(k, remaining)

        # Draw k samples in parallel (1 time round)
        for j in range(k):
            new_id = self.current_ids[self.step_idx]
            self.counts[new_id] = self.counts.get(new_id, 0) + 1
            self.step_idx += 1

        self.time_rounds += 1
        self.total_samples += k

        # Per-step penalty: combines both time and compute costs
        step_penalty = -(self.penalty_time + self.penalty_compute * k)

        return self._get_obs(), step_penalty, False, False, {}

    def _terminate(self):
        # If agent stopped with zero samples, no prediction possible → wrong
        if not self.counts:
            pred_id = None
        else:
            pred_id = max(self.counts, key=self.counts.get)

        if self.use_real_label:
            # Use ground-truth gold answer as label
            true_label_id = self.current_data_item["real_label_id"]
        else:
            # Use majority vote over a configurable window of samples.
            window = self.label_window if self.label_window > 0 else self.max_steps
            available_samples = self.current_ids[:window]
            all_counts = {}
            for sid in available_samples:
                all_counts[sid] = all_counts.get(sid, 0) + 1
            true_label_id = max(all_counts, key=all_counts.get)

        correct = pred_id == true_label_id
        reward = 1.0 if correct else -1.0

        # Build per-episode info for the callback/Monitor
        info = {
            "episode_total_samples": self.total_samples,
            "episode_time_rounds": self.time_rounds,
            "episode_correct": int(correct),
            "pred_id": pred_id,
            "correct_id": true_label_id,
        }

        return self._get_obs(), reward, True, False, info
