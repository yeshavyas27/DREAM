"""Measure DREAM speculative decoding against plain autoregressive decoding.

Each prompt is generated with the same base model one token at a time (AR),
then with the DREAM drafter (SD) in several settings:
  * release     DREAM exactly as released (no compression, first token fed to
                the drafter twice)
  * keep_<r>    DREAM with that bug fixed, giving the drafter a fraction r of the
                image tokens (visual token compression, paper Sec. 3.3);
                keep_1.0 is no compression
Each data file gets <out-dir>/<file name>/summary.json and samples.jsonl;
<out-dir>/summary.json holds all of them and the average over files, as in the
paper's Table 1.

    python -m dream.evaluation.eval_metrics \
        --base-model-path /path/to/llava-v1.6-vicuna-7b-hf \
        --ea-model-path /path/to/DREAM-llava-v1.6-vicuna-7b \
        --data-file bench/scienceqa.parquet bench/mmt.parquet

--datasets-dir instead finds the six benchmarks in a folder laid out like the
authors' (see BENCHMARK_FILES) and samples them as dream/evaluation/eval_llava.py
did.

--data-file accepts:
  * .parquet with `question` and `image` columns, and optionally `text_first`
    (files written by dream/evaluation/prepare_benchmarks.py)
  * .jsonl with `conversation` and base64 `image` (MMT-Bench / SEED splits made
    by dream/ge_data/train_test_split)
"""
import argparse
import base64
import glob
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

# Where each benchmark's test data sits under --datasets-dir. The first pattern
# matches the paths in eval_llava.py; the others are looser fallbacks.
BENCHMARK_FILES = {
    "scienceqa": ["ScienceQA/data/test-*.parquet", "ScienceQA/**/test*.parquet"],
    "chartqa": ["ChartQA/data/test-*.parquet", "ChartQA/**/test*.parquet"],
    "mathvista": ["MathVista/data/test-00001-of-00002*.parquet", "MathVista/**/test-*.parquet"],
    "ocrbench": ["OCRBench-v2/data/test-00000-of-00011*.parquet", "OCRBench*/**/test-*.parquet"],
    # mmt.parquet / seed.parquet are written by prepare_benchmarks.py.
    "mmt": ["processed_data/test.jsonl", "**/processed_data/*test*.jsonl", "mmt.parquet"],
    "seed": ["processed_seed_data/test.jsonl", "processed_seed_data/seed_test.jsonl",
             "**/processed_seed_data/*test*.jsonl", "seed.parquet"],
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")


def find_benchmarks(roots, names):
    """Return {name: (files, benchmark folder)} for the benchmarks found under the
    roots; earlier roots and earlier patterns win."""
    found = {}
    for name in names:
        for root, pattern in ((r, p) for r in roots for p in BENCHMARK_FILES[name]):
            files = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
            if files:
                # The folder above data/ holds relative image paths (MathVista).
                folder = os.path.dirname(os.path.dirname(files[0]))
                found[name] = (files, folder)
                break
        print(f"{name:<10} " + (", ".join(found[name][0]) if name in found else "NOT FOUND"), flush=True)
    return found


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", required=True, help="Local folder, not a Hugging Face ID")
    p.add_argument("--ea-model-path", required=True, help="Folder with the DREAM drafter weights")
    p.add_argument("--data-file", nargs="+", default=[SCIENCEQA_TEST])
    p.add_argument("--datasets-dir", nargs="+",
                   help="Folders with the benchmarks, searched in order; overrides --data-file")
    p.add_argument("--benchmarks", nargs="+", default=list(BENCHMARK_FILES),
                   choices=list(BENCHMARK_FILES), help="Which to run with --datasets-dir")
    p.add_argument("--num-samples", type=int, default=100, help="Per data file")
    p.add_argument("--warmup", type=int, default=3,
                   help="Extra samples from the first data file, run first and not counted")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--total-token", type=int, default=60, help="Draft tree size")
    p.add_argument("--depth", type=int, default=8, help="Draft tree depth")
    p.add_argument("--topk", type=int, default=4, help="Branches per draft node")
    p.add_argument("--threshold", type=float, default=1.0)
    p.add_argument("--keep-ratios", type=float, nargs="+", default=[1.0, 0.75, 0.5, 0.25],
                   help="Fractions of image tokens given to the drafter; one SD run each")
    p.add_argument("--no-release-baseline", action="store_true",
                   help="Skip the run with the released code's behaviour")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", default="results/dream_eval")
    return p.parse_args()


def to_image(value):
    """Accept a PIL image, encoded bytes, a {'bytes': ...} record or a base64 string."""
    if isinstance(value, dict):
        value = value["bytes"]
    if isinstance(value, bytes):
        value = Image.open(io.BytesIO(value))
    elif isinstance(value, str):
        value = Image.open(io.BytesIO(base64.b64decode(value.replace("\n", "") + "===")))
    return value.convert("RGB")


def load_samples(files, count):
    kind = "parquet" if files[0].endswith(".parquet") else "json"
    ds = load_dataset(kind, data_files=files, split="train")
    ds = ds.filter(lambda image: image is not None, input_columns="image")
    ds = ds.shuffle(seed=42)
    return ds.select(range(min(count, len(ds))))


def row_image(row, folder):
    """The row's image; MathVista stores a decoded copy or a path under its folder."""
    value = row.get("decoded_image") or row["image"]
    if isinstance(value, str) and value.lower().endswith(IMAGE_EXTS):
        value = Image.open(os.path.join(folder, value))
    return to_image(value)


def to_messages(row):
    if "conversation" in row:
        return [row["conversation"][0]]
    question = row["question"] if row.get("question") is not None else row["query"]
    content = [{"type": "image"}, {"type": "text", "text": question}]
    if row.get("text_first"):
        content.reverse()
    return [{"role": "user", "content": content}]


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


def summarize(records, labels):
    def total(get, key):
        return sum(get(r)[key] for r in records)

    def rate(get, tokens, seconds):
        return total(get, tokens) / total(get, seconds) if total(get, seconds) else 0.0

    ar = lambda r: r["ar"]
    ar_rate, ar_dec = rate(ar, "count", "time"), rate(ar, "decode_tokens", "decode_time")
    summary = {"samples": len(records), "ar_tokens_per_sec": ar_rate, "sd": {}}
    for label in labels:
        sd = lambda r: r["sd"][label]
        sd_rate, sd_dec = rate(sd, "count", "time"), rate(sd, "decode_tokens", "decode_time")
        summary["sd"][label] = {
            "sd_tokens_per_sec": sd_rate,
            "speedup_end_to_end": sd_rate / ar_rate,
            "speedup_decode_only": sd_dec / ar_dec if ar_dec else None,
            # Average accepted length per round, the paper's tau.
            "tokens_per_step": total(sd, "raw_count") / total(sd, "steps"),
            "exact_match_rate": sum(sd(r)["match"] for r in records) / len(records),
            "draft_prompt_fraction": total(sd, "draft_prompt_len") / total(sd, "prompt_len"),
        }
    return summary


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.datasets_dir:
        benchmarks = find_benchmarks(args.datasets_dir, args.benchmarks)
        if not benchmarks:
            raise SystemExit(f"No benchmark files found under {args.datasets_dir}")
    else:
        benchmarks = {os.path.splitext(os.path.basename(f))[0]: ([f], os.path.dirname(f))
                      for f in args.data_file}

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

    # (label, keep ratio, released behaviour)
    settings = [] if args.no_release_baseline else [("release", 1.0, True)]
    settings += [(f"keep_{r}", r, False) for r in args.keep_ratios]

    results = {}
    for n, (name, (files, folder)) in enumerate(benchmarks.items()):
        print(f"=== {name}", flush=True)
        results[name] = evaluate(model, files, folder, settings, args, args.warmup if n == 0 else 0,
                                 os.path.join(args.out_dir, name))
        print(table(results[name]), flush=True)

    labels = [s[0] for s in settings]
    average = {label: {key: sum(r["sd"][label][key] for r in results.values()) / len(results)
                       for key in ("speedup_end_to_end", "tokens_per_step")}
               for label in labels}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"benchmarks": results, "average": average, "config": vars(args)}, f, indent=2)
    print(overview(results, average, labels))


def evaluate(model, files, folder, settings, args, warmup, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    eos_id = model.tokenizer.eos_token_id
    samples = load_samples(files, args.num_samples + warmup)
    if len(samples) <= warmup:
        raise SystemExit(f"Only {len(samples)} usable samples in {files}")

    records = []
    with open(os.path.join(out_dir, "samples.jsonl"), "w") as f:
        for i, row in enumerate(samples):
            prompt = model.processor.apply_chat_template(to_messages(row), add_generation_prompt=True)
            inputs = model.processor(
                images=row_image(row, folder), text=prompt, return_tensors="pt"
            ).to(args.device)

            ar = run(model.naive_generate, inputs, args, eos_id)
            sds = {}
            for label, ratio, release in settings:
                model.vtc_keep_ratio, model.release_draft_ids = ratio, release
                sds[label] = run(model.ea_generate, inputs, args, eos_id)
                sds[label]["draft_prompt_len"] = model.draft_prompt_len
                sds[label]["prompt_len"] = inputs.input_ids.shape[1]
            if i < warmup:
                continue

            def describe(result):
                tokens = result.pop("tokens")
                return {**result, "count": len(tokens),
                        "text": model.tokenizer.decode(tokens, skip_special_tokens=True)}

            record = {"id": i - warmup, "sd": {}}
            for key, sd in sds.items():
                match = sd["tokens"] == ar["tokens"]
                record["sd"][key] = {**describe(sd), "match": match}
            record["ar"] = describe(ar)
            records.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            line = "  ".join(f"{k}: {v['time']:.2f}s tau {v['raw_count'] / v['steps']:.2f}"
                             for k, v in record["sd"].items())
            print(f"[{len(records)}/{len(samples) - warmup}] AR {ar['time']:.2f}s  {line}",
                  flush=True)

    summary = summarize(records, [s[0] for s in settings])
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({**summary, "data_files": files}, f, indent=2)
    return summary


def overview(results, average, labels):
    """Speedup and tau per benchmark and setting, laid out like the paper's Table 1."""
    names = list(results)
    head = f"{'setting':<12}" + "".join(f"{n[:11]:>14}" for n in names) + f"{'average':>14}"
    rows = ["Speedup / tau", head]
    for label in labels:
        cells = [results[n]["sd"][label] for n in names] + [average[label]]
        rows.append(f"{label:<12}" + "".join(
            f"{c['speedup_end_to_end']:>8.2f}x{c['tokens_per_step']:>5.2f}" for c in cells))
    return "\n".join(rows)


def table(summary):
    rows = [f"AR: {summary['ar_tokens_per_sec']:.1f} tokens/s over {summary['samples']} samples",
            f"{'setting':<12}{'speedup':>9}{'tau':>7}{'tok/s':>8}{'match':>7}{'draft prompt':>14}"]
    for label, m in summary["sd"].items():
        rows.append(f"{label:<12}{m['speedup_end_to_end']:>8.2f}x{m['tokens_per_step']:>7.2f}"
                    f"{m['sd_tokens_per_sec']:>8.1f}{m['exact_match_rate']:>7.0%}"
                    f"{m['draft_prompt_fraction']:>14.0%}")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
