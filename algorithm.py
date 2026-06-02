from collections import Counter
from scipy.stats import beta

def run_esc_algorithm(sample_ids, window_size=5):
    """
    Early-Stopping Self-Consistency (ESC) implementation.
    Logic: split the sequence into windows; if all answers within a window
    agree (entropy is 0), stop.
    """
    total_len = len(sample_ids)

    # Following the ESC paper, check in sequential windows (block by block),
    # e.g. window=5: check [0:5], then [5:10], ...
    # Note: for a fair comparison, the sequence ESC sees should be shuffled
    # (or fixed) the same way as RL. Here we assume the incoming sample_ids
    # are already a sequence determined in some consistent way.

    current_steps = 0
    final_prediction = None

    # If the total length is smaller than one window, just run all of it.
    if total_len < window_size:
        counts = Counter(sample_ids)
        return total_len, counts.most_common(1)[0][0]

    for i in range(0, total_len, window_size):
        # Get the current window.
        window = sample_ids[i : i + window_size]
        current_steps += len(window)

        # Core ESC criterion: only one distinct answer in the window (entropy = 0).
        if len(set(window)) == 1:
            final_prediction = window[0] # the consistent answer is the prediction
            return current_steps, final_prediction

        # If this is the last window without stopping, or the budget is used up.
        if current_steps >= total_len:
            break

    # If no early stop was triggered, fall back to SC (majority voting).
    counts = Counter(sample_ids)
    final_prediction = counts.most_common(1)[0][0]
    return total_len, final_prediction

def run_asc_algorithm(sample_ids, threshold=0.95):
    """
    Adaptive-Consistency (ASC) implementation.
    Logic: sample one at a time, compute a Beta-distribution-based confidence,
    and stop once it exceeds the threshold.
    """
    all_candidates = []
    total_len = len(sample_ids)

    for i, ans in enumerate(sample_ids):
        all_candidates.append(ans)

        # At least two samples are needed to measure the distribution gap.
        if len(all_candidates) < 2:
            continue

        counts = Counter(all_candidates)
        sorted_counts = counts.most_common(2)
        v1 = sorted_counts[0][1]
        v2 = sorted_counts[1][1] if len(sorted_counts) > 1 else 0

        # Confidence: P(p1 > p2) approximated by 1 - beta.cdf(0.5, v1+1, v2+1)
        confidence = 1 - beta.cdf(0.5, v1 + 1, v2 + 1)

        if confidence > threshold:
            return i + 1, sorted_counts[0][0] # steps, prediction

    # Reached the end without meeting the confidence threshold.
    counts = Counter(all_candidates)
    final_prediction = counts.most_common(1)[0][0]
    return total_len, final_prediction
