import argparse
import json
import glob
import os

def main():
    parser = argparse.ArgumentParser(description="Merge multiple JSON result files into one.")
    parser.add_argument("--input_pattern", type=str,    default="raw_data/DeepSeek-R1-Distill-Qwen-1.5B/hmmt_feb_2025/*result_part_*.json", help="Glob pattern for input files (e.g., '*results_part_*.json')")
    parser.add_argument("--output_file", type=str, default="raw_data/DeepSeek-R1-Distill-Qwen-1.5B/hmmt_feb_2025/merged_results.json",    help="Path to the merged output file")
    
    args = parser.parse_args()

    input_files = sorted(glob.glob(args.input_pattern))
    print(f"Found {len(input_files)} files matching pattern: {args.input_pattern}")

    merged_data = []
    
    for file_path in input_files:
        print(f"Reading {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    merged_data.extend(data)
                else:
                    print(f"Warning: {file_path} does not contain a list. Skipping.")
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    print(f"Total items merged: {len(merged_data)}")

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved merged results to {args.output_file}")

if __name__ == "__main__":
    main()
