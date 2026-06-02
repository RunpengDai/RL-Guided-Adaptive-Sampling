import argparse
import json
import os
from datasets import load_dataset
from tqdm import tqdm

def generate_with_vllm(prompts, args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size, max_num_seqs=512, max_num_batched_tokens=50000)
    sampling_params = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        presence_penalty=1.5,
    )
    print(f"Generating with vLLM: model={args.model}, num_samples={args.num_samples}, "
          f"temperature={args.temperature}, max_tokens={args.max_tokens}, "
          f"presence_penalty={sampling_params.presence_penalty}, repetition_penalty={sampling_params.repetition_penalty}")
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    return [[o.text for o in output.outputs] for output in outputs]


def generate_with_api(messages_list, args):
    from openai import OpenAI

    api_key = (
        args.api_key
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    base_url = args.api_base or os.environ.get("OPENAI_BASE_URL") or None

    # OpenRouter recommends attaching these two headers (optional).
    default_headers = None
    if base_url and "openrouter.ai" in base_url:
        default_headers = {
            "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://localhost"),
            "X-Title": os.environ.get("OPENROUTER_TITLE", "RL_guided"),
        }

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers,
    )

    is_openrouter = bool(base_url and "openrouter.ai" in base_url)
    batch_size = args.api_batch_size if args.api_batch_size else args.num_samples

    all_responses = []
    for messages in tqdm(messages_list, desc="API calls"):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]

        samples = []
        remaining = args.num_samples
        while remaining > 0:
            cur_n = min(batch_size, remaining)
            kwargs = dict(
                model=args.model,
                messages=messages,
                max_completion_tokens=args.max_tokens,
                n=cur_n,
            )
            if not args.model.startswith(("o1", "o3")):
                kwargs["temperature"] = args.temperature

            resp = client.chat.completions.create(**kwargs)
            got = [c.message.content for c in resp.choices]
            samples.extend(got)

            # OpenRouter / some upstreams ignore n and return only 1 -> advance by the actual count.
            if is_openrouter and len(got) < cur_n:
                remaining -= len(got) if got else cur_n
            else:
                remaining -= cur_n

        all_responses.append(samples[:args.num_samples])

    return all_responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=10000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--local", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--api_base", type=str, default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--api_batch_size", type=int, default=16,
                        help="Max samples per single API call; loops until num_samples reached. Defaults to num_samples.")

    args = parser.parse_args()

    if "GPQA" in args.data_path:
        system_prompt = """Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}"""
    else:
        system_prompt = "You are a helpful math assistant. Please reason step by step, and put your final answer within \boxed{}."
        # system_prompt = "You are a helpful math assistant. Please use <think>...</think> for reasoning. Put the final answer in \\box{}."

    def _format_user_message(item):
        """Inject the question (and choices for GPQA) into the system_prompt template.
        For non-GPQA datasets, returns the raw question unchanged."""
        if "GPQA" in args.data_path:
            return system_prompt.format(
                Question=item["question"],
                A=item.get("A", ""),
                B=item.get("B", ""),
                C=item.get("C", ""),
                D=item.get("D", ""),
            )
        return item["question"]
    if "DAPO" in args.data_path:
        ds = load_dataset(args.data_path, "en", split="train")
        data = [{"question": item["prompt"], "label": item["solution"]} for item in ds]
    elif "GPQA" in args.data_path:
        ds = load_dataset(args.data_path, "default", split="test")
        data = [{"question": item["question"], "label": item["answer"]} for item in ds]
    elif "hmmt" in args.data_path:
        ds = load_dataset(args.data_path, split="train")
        data = [{"question": item["problem"], "label": item["answer"]} for item in ds]
    elif "math-ai/aime25" in args.data_path:
        ds = load_dataset(args.data_path, split="test")
        data = [{"question": item["problem"], "label": item["answer"]} for item in ds]
    else:
        ds = load_dataset(args.data_path, split="test")
        data = [{"question": item["problem"], "label": item["solution"]} for item in ds]
    # hmmt use "problem" and "answer" instead of "question" and "solution"
    working_data = data[args.start_idx:args.end_idx]
    print(f"Processing {len(working_data)} items from index {args.start_idx} to {args.end_idx}...")

    if args.local:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        prompts = []
        for item in working_data:
            user_msg = _format_user_message(item)
            if "GPQA" in args.data_path:
                # Whole template (system + question) goes in the user turn; system stays empty.
                conversation = [{"role": "user", "content": user_msg}]
            else:
                conversation = [{"role": "user", "content": user_msg + "\n\n" + "Please reason step by step, and put your final answer within \boxed{}. <think>\n"}]
            prompts.append(tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True, enable_thinking=True))
        all_generated = generate_with_vllm(prompts, args)
    else:
        messages_list = []
        for item in working_data:
            user_msg = _format_user_message(item)
            if "GPQA" in args.data_path:
                messages_list.append([{"role": "user", "content": user_msg}])
            else:
                messages_list.append([{"role": "user", "content": system_prompt + "\n\n" + user_msg}])
        all_generated = generate_with_api(messages_list, args)

    # Process results
    results = []
    for i, generated_responses in enumerate(all_generated):
        results.append({
            "question": working_data[i].get('question', ''),
            "label": working_data[i].get('label', ''),
            "responses": generated_responses
        })

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved results to {args.output_path}")

if __name__ == "__main__":
    main()
