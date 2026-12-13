"""Build small held-out evaluation sets for the six benchmarks in the DREAM paper.

Writes <out-dir>/<name>.parquet with columns question, image (encoded bytes),
text_first (whether the question goes before the image in the prompt, as in
the training data) and source_index. eval_metrics.py reads these files.

Rows are taken only from the part of each benchmark that DREAM did not train on:
  scienceqa, chartqa   official test split (training used the train split)
  mmt, mathvista,      the test side of train_test_split(train_size=1000,
  ocrbench             test_size=3000, random_state=42), as in
                       dream/ge_data/train_test_split/mmt_ge.py
  seed                 cc3m single-image questions after the first 1,000, as in
                       dream/ge_data/train_test_split/seed_ge.py

Needs internet unless --local-dir already holds the raw files, at the paths
the repo's split scripts use (test/mmt/MMT-Bench_ALL_MI.tsv,
test/seed2/SEED-Bench_v2_level1_2_3.json and test/seed2/cc3m-image/ or
cc3m-image.zip). Run it on a CPU node before the GPU job:
    python -m dream.evaluation.prepare_benchmarks --out-dir /scratch/$USER/bench --num-samples 60
"""
import argparse
import ast
import base64
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

PARQUET_REVISION = "refs/convert/parquet"
BENCHMARKS = ["scienceqa", "chartqa", "mathvista", "ocrbench", "mmt", "seed"]
SEED_TRAIN_ROWS = 1000
# seed_ge.py drops questions whose generation failed, so the real train/test
# boundary may sit a little past 1,000. Skip a margin to stay clear of it.
SEED_MARGIN = 100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num-samples", type=int, default=60, help="Rows per benchmark")
    p.add_argument("--benchmarks", nargs="+", default=BENCHMARKS, choices=BENCHMARKS)
    p.add_argument("--local-dir", help="Folder with raw MMT-Bench / SEED-Bench-2 files to use before downloading")
    return p.parse_args()


def dream_split(n, train=1000, test=3000):
    """Indices from sklearn's train_test_split(arange(n), train_size, test_size,
    random_state=42), without needing sklearn. Returns (train, test)."""
    train = min(train, n - 100)
    test = min(test, n - train)
    perm = np.random.RandomState(42).permutation(n)
    return perm[test:test + train], perm[:test]


LOCAL_DIR = None
# Where the repo's split scripts keep the raw files, relative to the datasets folder.
LOCAL_PATHS = {
    "MMT-Bench_ALL_MI.tsv": "test/mmt/MMT-Bench_ALL_MI.tsv",
    "SEED-Bench_v2_level1_2_3.json": "test/seed2/SEED-Bench_v2_level1_2_3.json",
    "cc3m-image.zip": "test/seed2/cc3m-image.zip",
}


def local_file(filename):
    if LOCAL_DIR and filename in LOCAL_PATHS:
        path = os.path.join(LOCAL_DIR, LOCAL_PATHS[filename])
        if os.path.exists(path):
            return path
    return None


def download(repo, filename, revision=None):
    path = local_file(filename)
    if path:
        print(f"using local {path}", flush=True)
        return path
    print(f"downloading {repo}/{filename}", flush=True)
    return hf_hub_download(repo, filename, repo_type="dataset", revision=revision)


def cc3m_images():
    """Map an image name, with or without extension, to a function returning its bytes."""
    folder = os.path.join(LOCAL_DIR, "test/seed2/cc3m-image") if LOCAL_DIR else None
    if folder and os.path.isdir(folder):
        print(f"using local {folder}", flush=True)
        entries = {f: os.path.join(folder, f) for f in os.listdir(folder)}
        read = lambda path: open(path, "rb").read()
    else:
        archive = zipfile.ZipFile(download("AILab-CVC/SEED-Bench-2", "cc3m-image.zip"))
        entries = {os.path.basename(n): n for n in archive.namelist() if not n.endswith("/")}
        read = archive.read
    names = {}
    for base, where in entries.items():
        names[base] = names[os.path.splitext(base)[0]] = (lambda w=where: read(w))
    return names


def parquet_split(repo, split, shards):
    return [download(repo, f"default/{split}/{i:04d}.parquet", PARQUET_REVISION) for i in range(shards)]


def read_rows(files, columns):
    return pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in files], ignore_index=True)


def image_bytes(value):
    """Return encoded image bytes, or None if the value is not one usable image."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("bytes")
    elif isinstance(value, str):
        if value.lstrip().startswith("["):  # several images; not used here
            return None
        value = base64.b64decode(value.replace("\n", "") + "===")
    try:
        Image.open(io.BytesIO(value)).verify()
    except Exception:
        return None
    return value


def take(rows, order, n, question_col, image_col, text_first):
    """Walk `order` and keep the first n rows with a usable image."""
    out = []
    for idx in order:
        img = image_bytes(rows.at[idx, image_col])
        if img is None:
            continue
        out.append({"question": rows.at[idx, question_col], "image": img,
                    "text_first": text_first, "source_index": int(idx)})
        if len(out) == n:
            break
    return out


def scienceqa(n):
    rows = read_rows(parquet_split("derek-thomas/ScienceQA", "test", 1), ["question", "image"])
    rows = rows[rows["image"].notna()].reset_index(drop=True)
    return take(rows, np.random.RandomState(42).permutation(len(rows)), n, "question", "image", False)


def chartqa(n):
    rows = read_rows(parquet_split("ahmed-masry/ChartQA", "test", 1), ["query", "image"])
    return take(rows, np.random.RandomState(42).permutation(len(rows)), n, "query", "image", False)


def mathvista(n):
    rows = read_rows(parquet_split("AI4Math/MathVista", "test", 2), ["question", "decoded_image"])
    return take(rows, dream_split(len(rows))[1], n, "question", "decoded_image", False)


def ocrbench(n):
    rows = read_rows(parquet_split("lmms-lab/OCRBench-v2", "test", 4), ["question", "image"])
    return take(rows, dream_split(len(rows))[1], n, "question", "image", False)


def mmt(n):
    # 7 GB of base64 images: count rows first, then keep only the ones needed.
    path = download("OpenGVLab/MMT-Bench", "MMT-Bench_ALL_MI.tsv")
    read = lambda **kw: pd.read_csv(path, sep="\t", chunksize=2000, **kw)
    total = sum(len(c) for c in read(usecols=["index"]))
    order = dream_split(total)[1]
    # A few extra in case some are multi-image rows.
    wanted = set(order[: n * 4].tolist())
    kept = []
    start = 0
    for chunk in read(usecols=["question", "image"]):
        hit = [i for i in range(start, start + len(chunk)) if i in wanted]
        kept.append(chunk.iloc[[i - start for i in hit]].set_axis(hit))
        start += len(chunk)
    rows = pd.concat(kept)
    return take(rows, [i for i in order if i in rows.index], n, "question", "image", True)


def seed(n):
    questions = json.load(open(download("AILab-CVC/SEED-Bench-2", "SEED-Bench_v2_level1_2_3.json")))["questions"]
    names = cc3m_images()
    # seed_ge.py walks the questions in order and keeps those whose image
    # cc3m-image/<data_id> opens; its first 1,000 are training data.
    usable = [q for q in questions if isinstance(q["data_id"], str) and q["data_id"] in names]
    held_out = usable[SEED_TRAIN_ROWS + SEED_MARGIN:SEED_TRAIN_ROWS + 3000]
    out = []
    for i in np.random.RandomState(42).permutation(len(held_out)):
        q = held_out[i]
        img = image_bytes(names[q["data_id"]]())
        if img is None:
            continue
        out.append({"question": q["question"], "image": img, "text_first": True,
                    "source_index": questions.index(q)})
        if len(out) == n:
            break
    return out


def main():
    global LOCAL_DIR
    args = parse_args()
    LOCAL_DIR = args.local_dir
    os.makedirs(args.out_dir, exist_ok=True)
    for name in args.benchmarks:
        rows = globals()[name](args.num_samples)
        path = os.path.join(args.out_dir, f"{name}.parquet")
        pd.DataFrame(rows).to_parquet(path)
        print(f"{name}: {len(rows)} rows -> {path}", flush=True)


if __name__ == "__main__":
    main()
