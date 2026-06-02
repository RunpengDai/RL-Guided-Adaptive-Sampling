import json
import pickle
import numpy as np
import argparse
from collections import Counter
from pathlib import Path
import os

class CoTDataProcessor:
    def __init__(self):
        self.processed_data = []
        self.total_samples = 0
        self.skipped_samples = 0

    def _text_to_rank_ids(self, raw_samples):
        """
        Core logic: Global Frequency Rank.
        Convert a list of texts into a list of IDs.
        Rule: the most frequent text -> ID 0 (Oracle), second most -> ID 1, ...
        """
        # 1. Count frequencies.
        # Counter({'Answer A': 80, 'Answer B': 48})
        counts = Counter(raw_samples)

        # 2. Sort by frequency descending, breaking ties by string order (deterministic).
        # sorted_items = [('Answer A', 80), ('Answer B', 48)]
        sorted_items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))

        # 3. Build the mapping: String -> Rank ID.
        # The most frequent one always maps to 0.
        str_to_id = {item[0]: idx for idx, item in enumerate(sorted_items)}

        # 4. Convert the raw samples.
        sample_ids = [str_to_id[s] for s in raw_samples]

        # 5. Return the numpy array plus auxiliary info.
        maj_str = sorted_items[0][0]
        return np.array(sample_ids, dtype=np.int32), str_to_id, maj_str

    def ingest_file(self, file_path, dataset_name, model_name, samples_key="final_answers_trace"):
        """
        Read and process a single JSON file.
        :param file_path: path to the JSON file
        :param dataset_name: dataset tag (e.g., 'gsm8k'), used for filtering during training
        :param model_name: model tag (e.g., 'llama2'), used for filtering during training
        :param samples_key: the key holding the sample list inside the JSON
        """
        path = Path(file_path)
        print(f"Processing: {file_path} | Dataset: {dataset_name} | Model: {model_name}")
        
        with open(path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        count = 0
        for item in raw_data:
            # Get the sample list.
            raw_samples = item.get(samples_key, [])
            raw_samples = [str(s) for s in raw_samples]
            gold_answer = item.get("gold_answer")
            length = item.get("final_answers_len", None)
            each_branch = item.get("each_branch", None)
            if length is None and each_branch is None:
                raise ValueError("Both 'final_answers_len' and 'each_branch' are missing. Cannot determine sample length.")
            if length is None:
                length = [ans[1] for ans in each_branch]

            # Convert to IDs.
            sample_ids, str_to_id, maj_str = self._text_to_rank_ids(raw_samples)

            if sample_ids is None:
                self.skipped_samples += 1
                continue

            # Compute the ID of the real label.
            # If gold_answer exists among the generated samples, take its ID, else -1.
            real_label_id = str_to_id.get(str(gold_answer), -1)

            # Build the data object required for training.
            processed_item = {
                "dataset_source": dataset_name,  # key: used for training filtering
                "model_source": model_name,      # key: used for training filtering
                "sample_ids": sample_ids,        # core data
                "oracle_label": 0,               # always 0 (Majority Voting)
                "real_label_id": real_label_id,  # real label ID (if present)
                "samples_str": raw_samples,      # keep the raw answer strings
                "gold_label_str": gold_answer,   # keep the gold label string
                "maj_label_str": maj_str,        # keep the Majority Voting string
                "final_answers_len": length # for debugging
            }
            
            self.processed_data.append(processed_item)
            count += 1

        self.total_samples += count
        print(f"  -> Added {count} items.")

    def save(self, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        print(f"\nSaving {len(self.processed_data)} items to {output_path}...")
        with open(output_path, 'wb') as f:
            pickle.dump(self.processed_data, f)
        print("Done!")

    def print_stats(self):
        print("-" * 30)
        print(f"Total Processed: {self.total_samples}")
        print(f"Skipped (Empty/Error): {self.skipped_samples}")
        print("-" * 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process refined JSON files into training PKL.")
    parser.add_argument("--output", type=str, default="data/processed_cot_pool.pkl", help="Output PKL path")
    parser.add_argument("--models", nargs="+", default=[])
    parser.add_argument("--datasets", nargs="+", default=[])
    parser.add_argument("--eval_dir", type=str, default="",
                        help="Base dir for {model}-{br}/{dataset}.json inputs; "
                             "only used when --models/--datasets are given.")
    parser.add_argument("--br", type=int, default=128, help="Branch count (used in folder name)")
    parser.add_argument("--extra_files", nargs="*", default=["raw_data/gpt-4.1-nano/APO_AIME24/processed.json:aime24:gpt-4.1-nano"], help="Extra files in format path:dataset:model")
    args = parser.parse_args()

    processor = CoTDataProcessor()

    files_to_process = []
    for model in args.models:
        for dataset in args.datasets:
            file_path = os.path.join(args.eval_dir, f"{model}-{args.br}", f"{dataset}.json")
            files_to_process.append((file_path, dataset, model))

    # Parse extra files (e.g., --extra_files "path.json:dapo:Qwen3-0.6B")
    for extra in args.extra_files:
        parts = extra.split(":")
        if len(parts) == 3:
            files_to_process.append((parts[0], parts[1], parts[2]))
        else:
            print(f"Warning: invalid extra file format '{extra}', expected path:dataset:model")

    for f_path, d_name, m_name in files_to_process:
        if os.path.exists(f_path):
            processor.ingest_file(f_path, d_name, m_name)
        else:
            print(f"Warning: {f_path} not found, skipping.")

    processor.print_stats()
    processor.save(args.output)