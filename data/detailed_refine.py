import json
import os
import re
import signal
import argparse
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoTokenizer
from tqdm import tqdm

class TimeoutException(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutException("Processing timed out")

signal.signal(signal.SIGALRM, timeout_handler)


def _extract_answer(text):
    """Extract the final answer from a response string (e.g., content inside \\boxed{}).

    Tries matches from last to first so that a truncated/unclosed final \\boxed{}
    does not shadow earlier valid ones.
    """
    matches = list(re.finditer(r'\\boxed\{', text))
    if not matches:
        return "ERR"
    # Iterate from last match backwards; return first properly closed one.
    for m in reversed(matches):
        start = m.end()
        balance = 1
        idx = start
        while idx < len(text) and balance > 0:
            if text[idx] == '{':
                balance += 1
            elif text[idx] == '}':
                balance -= 1
            idx += 1
        if balance == 0:
            return text[start:idx - 1]
    # All \\boxed{} are unclosed (truncated response).
    return "ERR"


def _extract_answer_gpqa(text):
    """Extract a multiple-choice letter (A/B/C/D) from a GPQA-style response.

    Looks for the prompted format 'ANSWER: LETTER' first, then falls back to:
      - last 'answer is X' / 'answer: X'
      - last \\boxed{X}
      - first standalone A/B/C/D in the final ~200 chars
    Returns the uppercase letter, or the stripped text if nothing matched.
    """
    if not isinstance(text, str):
        return text

    # 1. Prompted format: 'ANSWER: X' (allow surrounding punctuation/markdown)
    m = list(re.finditer(r'ANSWER\s*[:\-]\s*\*{0,2}\(?\s*([ABCD])\s*\)?',
                         text, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).upper()

    # 2. 'the answer is X' / 'final answer: X'
    m = list(re.finditer(r'(?:final\s+)?answer\s*(?:is|:|=)\s*\*{0,2}\(?\s*([ABCD])\s*\)?',
                         text, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).upper()

    # 3. \boxed{X}
    boxed = _extract_answer(text).strip()
    bm = re.fullmatch(r'\(?\s*([ABCD])\s*\)?\.?', boxed, flags=re.IGNORECASE)
    if bm:
        return bm.group(1).upper()

    # 4. Last standalone letter in the tail of the response
    tail = text[-200:]
    m = list(re.finditer(r'\b([ABCD])\b', tail))
    if m:
        return m[-1].group(1).upper()

    return text.strip()


def strip_latex_command(text, commands=['\\text', '\\box', '\\boxed', '\\textbf']):
    """
    Remove specified LaTeX command wrappers, keeping the content inside braces.
    Supports nested brackets, e.g., \text{A {B} C} -> A {B} C
    """
    if not isinstance(text, str):
        return text

    while True:
        found_something = False
        malformed = False
        for cmd in commands:
            prefix = cmd + "{"
            start_idx = text.find(prefix)

            if start_idx != -1:
                balance = 1
                content_start = start_idx + len(prefix)
                current_idx = content_start
                content_end = -1

                while current_idx < len(text):
                    char = text[current_idx]
                    if char == '{':
                        balance += 1
                    elif char == '}':
                        balance -= 1

                    if balance == 0:
                        content_end = current_idx
                        break
                    current_idx += 1

                if content_end != -1:
                    found_something = True
                    inner_content = text[content_start:content_end]
                    text = text[:start_idx] + inner_content + text[content_end+1:]
                else:
                    # Unmatched brace — malformed LaTeX, cannot make progress
                    malformed = True
                    break

        if not found_something or malformed:
            break
    if 'no' in text.lower():
        return "No"
    if "=" in text:
        return text.split('=')[-1].strip()
    if "is" in text:
        return text.split('is')[-1].strip()
    return text.replace('dfrac', 'frac')


def clean_data_list(input_list):
    last_valid_index = -1
    for i in range(len(input_list) - 1, -1, -1):
        if input_list[i] is not None:
            last_valid_index = i
            break
    
    cleaned_list = input_list[:last_valid_index + 1]

    result = []
    for item in cleaned_list:
        if item is None:
            result.append(None)
        else:
            result.append(strip_latex_command(item))
            
    return result


# ---------------------------------------------------------------------------
# Worker helpers for parallel processing
# ---------------------------------------------------------------------------

_WORKER_TOKENIZER = None
_WORKER_TASK = None


def _worker_init(tokenizer_name, task):
    """Called once per worker process: register signal handler and load tokenizer."""
    global _WORKER_TOKENIZER, _WORKER_TASK
    signal.signal(signal.SIGALRM, timeout_handler)
    _WORKER_TASK = task
    _WORKER_TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_name) if tokenizer_name else None


def _process_item_worker(data):
    """Process a single item in a worker process.
    Returns (processed_data, no_recs) on success, None on timeout/error.
    """
    task = _WORKER_TASK
    tokenizer = _WORKER_TOKENIZER
    extract_fn = _extract_answer_gpqa if task == 'gpqa' else _extract_answer
    no_recs = []
    try:
        signal.alarm(120)

        if 'responses' in data:
            new_each_branch = []
            len_each_branch = []
            for branch in data['responses']:
                ans = extract_fn(branch)
                if task != 'gpqa':
                    ans = strip_latex_command(ans)
                if ans == "No":
                    no_recs.append({"branch": branch, "ans": ans})
                new_each_branch.append(ans)
                if tokenizer is not None:
                    len_each_branch.append(len(tokenizer.encode(branch)))
            data['final_answers_trace'] = new_each_branch
            if len_each_branch:
                data['final_answers_len'] = len_each_branch
            if 'label' in data:
                data['gold_answer'] = data.pop('label')
            data.pop('responses')

        if 'each_branch' in data:
            new_each_branch = []
            for branch in data['each_branch']:
                probe_matrix_mxn, branch_tokens, final_answer = branch
                if task == 'gpqa':
                    cleaned = final_answer
                else:
                    cleaned = strip_latex_command(final_answer)
                new_each_branch.append(
                    (clean_data_list(probe_matrix_mxn), branch_tokens, cleaned)
                )
            data['each_branch'] = new_each_branch

        if 'final_answers_trace' in data and task != 'gpqa':
            data['final_answers_trace'] = [strip_latex_command(ans) for ans in data['final_answers_trace']]

        if 'gold_answer' in data and task != 'gpqa':
            data['gold_answer'] = strip_latex_command(data['gold_answer'])

        signal.alarm(0)
        return (data, no_recs)

    except TimeoutException:
        signal.alarm(0)
        return None
    except Exception:
        signal.alarm(0)
        return None


def process_file(input_path, output_path, tokenizer_name=None, task='auto', no_output_path=None, num_workers=8):
    """Process a single JSON file: clean LaTeX and save.

    task: 'auto' (detect 'gpqa' in input path), 'gpqa', or 'math'.
    no_output_path: if set, branches whose extracted answer is 'No' are saved here as JSON.
    num_workers: number of parallel worker processes.
    """
    if task == 'auto':
        task = 'gpqa' if 'gpqa' in input_path.lower() else 'math'
    print(f"Refining: {input_path} -> {output_path}  [task={task}, workers={num_workers}]")
    with open(input_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # Streaming parse: tolerates truncated/corrupted records and any whitespace layout.
    # Works for JSON arrays, JSONL, and concatenated pretty-printed objects.
    raw = raw.strip()
    # Strip outer array brackets so we always parse individual objects.
    if raw.startswith('['):
        raw = raw[1:]
        if raw.endswith(']'):
            raw = raw[:-1]

    datas = []
    bad = 0
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(raw):
        # skip whitespace and comma separators between records
        while idx < len(raw) and raw[idx] in ' \t\r\n,':
            idx += 1
        if idx >= len(raw):
            break
        try:
            obj, end = decoder.raw_decode(raw, idx)
            datas.append(obj)
            idx = end
        except json.JSONDecodeError:
            # Skip to the next record boundary (next top-level '{' or '[')
            next_obj = raw.find('{', idx + 1)
            if next_obj == -1:
                break
            idx = next_obj
            bad += 1
    print(f"  Parsed {len(datas)} records ({bad} corrupted/skipped).")

    valid_datas = []
    skipped_count = 0
    no_records = []  # collect (branch, ans) pairs where ans == "No"

    with ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_worker_init,
        initargs=(tokenizer_name, task),
    ) as executor:
        for result in tqdm(
            executor.map(_process_item_worker, datas, chunksize=1),
            total=len(datas),
            desc="Processing items",
        ):
            if result is None:
                skipped_count += 1
            else:
                processed_data, no_recs = result
                valid_datas.append(processed_data)
                no_records.extend(no_recs)

    print(f"  -> Valid: {len(valid_datas)}, Skipped (timeout/error): {skipped_count}")
    if no_records:
        print(f"  -> 'No' answers: {len(no_records)} branches")
        if no_output_path:
            os.makedirs(os.path.dirname(no_output_path) if os.path.dirname(no_output_path) else '.', exist_ok=True)
            with open(no_output_path, 'w', encoding='utf-8') as f:
                json.dump(no_records, f, ensure_ascii=False, indent=2)
            print(f"  -> Saved 'No' branches to {no_output_path}")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(valid_datas, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refine raw JSON data by cleaning LaTeX commands.")
    parser.add_argument("--input_file", type=str, default="raw_data/DeepSeek-R1-Distill-Qwen-1.5B/hmmt_feb_2025/merged_results.json", help="Path to input JSON file")
    parser.add_argument("--output_file", type=str, default="raw_data/DeepSeek-R1-Distill-Qwen-1.5B/hmmt_feb_2025/processed.json", help="Path to output JSON file")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3-1.7B", help="HuggingFace tokenizer name/path for computing token lengths")
    parser.add_argument("--task", type=str, default="auto", choices=["auto", "math", "gpqa"],
                        help="Answer extraction mode. 'auto' detects 'gpqa' in input path.")
    parser.add_argument("--no_output_file", type=str, default="raw_data/DeepSeek-R1-Distill-Qwen-1.5B/hmmt_feb_2025/no_answers.json",
                        help="If set, branches whose answer is 'No' are saved here as a JSON array of {branch, ans}.")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel worker processes for item processing.")
    args = parser.parse_args()

    if os.path.exists(args.input_file):
        process_file(args.input_file, args.output_file, tokenizer_name=args.tokenizer,
                     task=args.task, no_output_path=args.no_output_file,
                     num_workers=args.num_workers)
    else:
        print(f"Warning: {args.input_file} not found, skipping.")