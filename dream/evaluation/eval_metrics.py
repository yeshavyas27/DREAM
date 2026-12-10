"""Measure DREAM speculative decoding against plain autoregressive decoding.

Each prompt is generated twice with the same base model: one token at a time
(AR) and with the DREAM drafter (SD). Results go to <out-dir>/summary.json and
<out-dir>/samples.jsonl.

    python -m dream.evaluation.eval_metrics \
        --base-model-path /path/to/llava-v1.6-vicuna-7b-hf \
        --ea-model-path /path/to/DREAM-llava-v1.6-vicuna-7b

--data-file accepts:
  * .parquet with `question` and `image` columns (ScienceQA, ChartQA, OCRBench)
  * .jsonl with `conversation` and base64 `image` (MMT-Bench / SEED splits made
    by dream/ge_data/train_test_split)
"""
import argparse
import base64
import io
import json
import os
import time

import torch
from datasets import load_dataset
from PIL import Image

from dream.model.ea_model import EaModel

SCIENCEQA_TEST = (
    "hf://datasets/derek-thomas/ScienceQA/data/"
    "test-00000-of-00001-f0e719df791966ff.parquet"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", required=True, help="Local folder, not a Hugging Face ID")
    p.add_argument("--ea-model-path", required=True, help="Folder with the DREAM drafter weights")
    p.add_argument("--data-file", default=SCIENCEQA_TEST)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--warmup", type=int, default=3, help="Extra samples run first and not counted")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--total-token", type=int, default=60, help="Draft tree size")
    p.add_argument("--depth", type=int, default=8, help="Draft tree depth")
    p.add_argument("--topk", type=int, default=4, help="Branches per draft node")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default="results/dream_eval")
    return p.parse_args()


def to_image(value):
    """Accept a PIL image, a {'bytes': ...} record or a base64 string."""
    if isinstance(value, dict):
        value = Image.open(io.BytesIO(value["bytes"]))
    elif isinstance(value, str):
        value = Image.open(io.BytesIO(base64.b64decode(value.replace("\n", "") + "===")))
    return value.convert("RGB")


def load_samples(path, count):
    kind = "parquet" if path.endswith(".parquet") else "json"
    ds = load_dataset(kind, data_files=path, split="train")
    ds = ds.filter(lambda image: image is not None, input_columns="image")
    ds = ds.shuffle(seed=42)
    return ds.select(range(min(count, len(ds))))


def to_messages(row):
    if "conversation" in row:
        return [row["conversation"][0]]
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": row["question"]},
    ]}]


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def run(generate, inputs, args, eos_id):
    """Time one generation, waiting for the GPU before reading the clock."""
    prompt_len = inputs.input_ids.shape[1]
    steps, first_time, first_len = 0, 0.0, 0
    sync(args.device)
    start = time.perf_counter()
    for output in generate(inputs, temperature=args.temperature, top_p=0.6,
                           max_new_tokens=args.max_new_tokens):
        steps += 1
        if steps == 1:
            sync(args.device)
            first_time = time.perf_counter() - start
            first_len = output.shape[1] - prompt_len
    sync(args.device)
    total_time = time.perf_counter() - start

    raw = output[0, prompt_len:].tolist()
    # SD can overshoot EOS or the length limit. Those tokens are not useful output.
    tokens = raw[:args.max_new_tokens]
    if eos_id in tokens:
        tokens = tokens[:tokens.index(eos_id) + 1]
    return {
        "tokens": tokens,
        "raw_count": len(raw),
        "steps": steps,
        "time": total_time,
        "decode_tokens": max(len(tokens) - first_len, 0),
        "decode_time": total_time - first_time,
    }


def summarize(records):
    def total(mode, key):
        return sum(r[mode][key] for r in records)

    def rate(mode, tokens, seconds):
        return total(mode, tokens) / total(mode, seconds) if total(mode, seconds) else 0.0

    ar, sd = rate("ar", "count", "time"), rate("sd", "count", "time")
    ar_dec = rate("ar", "decode_tokens", "decode_time")
    sd_dec = rate("sd", "decode_tokens", "decode_time")
    return {
        "samples": len(records),
        "ar_tokens_per_sec": ar,
        "sd_tokens_per_sec": sd,
        "speedup_end_to_end": sd / ar,
        "speedup_decode_only": sd_dec / ar_dec if ar_dec else None,
        "tokens_per_step": total("sd", "raw_count") / total("sd", "steps"),
        "exact_match_rate": sum(r["match"] for r in records) / len(records),
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = EaModel.from_pretrained(
        base_model_path=args.base_model_path,
        ea_model_path=args.ea_model_path,
        total_token=args.total_token,
        depth=args.depth,
        top_k=args.topk,
        threshold=args.threshold,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=args.device,
    )
    model.eval()
    eos_id = model.tokenizer.eos_token_id

    samples = load_samples(args.data_file, args.num_samples + args.warmup)
    if len(samples) <= args.warmup:
        raise SystemExit(f"Only {len(samples)} usable samples in {args.data_file}")

    records = []
    with open(os.path.join(args.out_dir, "samples.jsonl"), "w") as f:
        for i, row in enumerate(samples):
            prompt = model.processor.apply_chat_template(to_messages(row), add_generation_prompt=True)
            inputs = model.processor(
                images=to_image(row["image"]), text=prompt, return_tensors="pt"
            ).to(args.device)

            ar = run(model.naive_generate, inputs, args, eos_id)
            sd = run(model.ea_generate, inputs, args, eos_id)
            if i < args.warmup:
                continue

            record = {"id": i - args.warmup, "match": ar["tokens"] == sd["tokens"]}
            for name, result in (("ar", ar), ("sd", sd)):
                tokens = result.pop("tokens")
                record[name] = {
                    **result,
                    "count": len(tokens),
                    "text": model.tokenizer.decode(tokens, skip_special_tokens=True),
                }
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{len(records)}/{len(samples) - args.warmup}] "
                  f"AR {ar['time']:.2f}s  SD {sd['time']:.2f}s  "
                  f"tokens/step {sd['raw_count'] / sd['steps']:.2f}", flush=True)

    summary = {**summarize(records), "config": vars(args)}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
