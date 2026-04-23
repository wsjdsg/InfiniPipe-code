#!/usr/bin/env python3
import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def _aligned_length(token_count: int, max_length: int, align_size: int) -> int:
    token_count = min(token_count, max_length)
    if token_count <= 0:
        return align_size
    return min(max_length, int(math.ceil(token_count / align_size) * align_size))


def _build_sample(token_ids, pad_token_id: int, max_length: int, align_size: int):
    token_ids = token_ids[:max_length]
    real_len = len(token_ids)
    seqlen = _aligned_length(real_len, max_length, align_size)

    input_ids = np.full((seqlen,), pad_token_id, dtype=np.int64)
    labels = np.full((seqlen,), pad_token_id, dtype=np.int64)

    if real_len > 0:
        input_ids[:real_len] = token_ids
        if real_len > 1:
            labels[: real_len - 1] = token_ids[1:]
        labels[real_len - 1] = token_ids[real_len - 1]

    return {
        "seqlen": int(seqlen),
        "effective_token_count": int(max(real_len - 1, 0)),
        "input_ids": input_ids,
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-parquet",
        default="/workspace/datasets/github-code/above-2-stars/train_000.parquet",
    )
    parser.add_argument(
        "--tokenizer-path",
        default="/workspace/models/Qwen3-4B-2507",
    )
    parser.add_argument(
        "--output-path",
        default="/tmp/github_train000_qwen3-4b_n200000_max2048.pkl",
    )
    parser.add_argument("--num-samples", type=int, default=200000)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--align-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise RuntimeError("Tokenizer must define pad_token_id.")

    parquet_file = pq.ParquetFile(args.input_parquet)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = []
    for batch in parquet_file.iter_batches(columns=["content"], batch_size=args.batch_size):
        texts = batch.column(0).to_pylist()
        enc = tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=args.max_length,
        )
        for token_ids in enc["input_ids"]:
            samples.append(_build_sample(token_ids, pad_token_id, args.max_length, args.align_size))
            if len(samples) >= args.num_samples:
                break
            if len(samples) % 10000 == 0:
                print(f"prepared {len(samples)} / {args.num_samples} samples", flush=True)
        if len(samples) >= args.num_samples:
            break

    if len(samples) < args.num_samples:
        raise RuntimeError(
            f"Only collected {len(samples)} samples from {args.input_parquet}, expected {args.num_samples}."
        )

    with output_path.open("wb") as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)

    seq = np.array([sample["seqlen"] for sample in samples], dtype=np.int32)
    eff = np.array([sample["effective_token_count"] for sample in samples], dtype=np.int32)
    print(f"wrote {len(samples)} samples to {output_path}")
    print(
        "seqlen stats:",
        {
            "min": int(seq.min()),
            "max": int(seq.max()),
            "mean": float(seq.mean()),
        },
    )
    print(
        "effective_token_count stats:",
        {
            "min": int(eff.min()),
            "max": int(eff.max()),
            "mean": float(eff.mean()),
        },
    )


if __name__ == "__main__":
    main()
