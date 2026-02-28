#!/usr/bin/env python3
"""
Download/read a small subset of a Hugging Face dataset (streaming) and save one or more
normalized text files per row.

Updates:
- optionally split each row into chunks with a maximum character length
- if a row becomes multiple chunks, each chunk starts on a word boundary
- normalize internal/outer newlines so output has clean text and exactly one trailing newline
- name output files as *.target.txt

Examples:
  python hf_stream_rows_to_txt_ascii.py --dataset Open-Orca/OpenOrca --split train --out_dir ./openorca_sample --max_rows 100
  python hf_stream_rows_to_txt_ascii.py --dataset Open-Orca/OpenOrca --split train --out_dir ./openorca_sample --max_rows 100 --fields question response
  python hf_stream_rows_to_txt_ascii.py --dataset Open-Orca/OpenOrca --split train --out_dir ./openorca_sample --max_rows 100 --max_chars_per_chunk 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset


def strip_non_english_characters(text: str) -> str:
    """
    Keep only standard ASCII/English characters and whitespace controls we normalize later.
    This removes accented letters, non-Latin scripts, emojis, and other non-ASCII symbols.
    """
    # Keep printable ASCII plus newline/tab; drop everything else.
    return "".join(ch for ch in text if ch == "\n" or ch == "\t" or 32 <= ord(ch) <= 126)


def clean_filename(name: str, max_len: int = 80) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._-")
    if not name:
        name = "sample"
    return name[:max_len].rstrip("._-")


def choose_text_columns(example: dict, user_fields: Optional[List[str]] = None) -> List[str]:
    if user_fields:
        missing = [f for f in user_fields if f not in example]
        if missing:
            raise ValueError(f"Requested --fields not found: {missing}. Available keys: {list(example.keys())}")
        return user_fields

    # Prefer a single text-like field first
    for k in ["text", "content", "document", "body"]:
        if k in example and isinstance(example[k], str):
            return [k]

    # For chat/instruction datasets (like OpenOrca), prefer these if present
    preferred = [k for k in ["system_prompt", "question", "response", "instruction", "output"] if k in example]
    if preferred:
        return preferred

    # Fallback: all string fields
    str_fields = [k for k, v in example.items() if isinstance(v, str)]
    if str_fields:
        return str_fields

    raise ValueError(f"No string fields found. Keys: {list(example.keys())}")


def normalize_text(text: str) -> str:
    """
    Normalize to ASCII/English text with clean whitespace and exactly one trailing newline.
    - convert CRLF/CR to LF
    - remove non-ASCII / non-English characters
    - strip surrounding whitespace/newlines
    - collapse runs of blank lines to a single LF
    - strip extra spaces/tabs around line breaks
    - collapse repeated spaces/tabs inside lines
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = strip_non_english_characters(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r"\n+", "\n", text)
    text = text.strip()
    return text + "\n" if text else ""


def format_record(example: dict, fields: List[str]) -> str:
    # If single field, just return raw text
    if len(fields) == 1:
        v = example.get(fields[0], "")
        raw = v if isinstance(v, str) else str(v)
        return normalize_text(raw)

    # Multi-field (nice for prompt/response style datasets)
    parts = []
    for f in fields:
        v = example.get(f, "")
        if v is None:
            v = ""
        if not isinstance(v, str):
            v = str(v)
        v = normalize_text(v).rstrip("\n")
        parts.append(f"### {f}\n{v}")
    return normalize_text("\n".join(parts))


def split_text_at_word_boundaries(text: str, max_chars: Optional[int]) -> List[str]:
    """
    Split text into chunks of at most max_chars.
    If multiple chunks are produced, each chunk begins at a word boundary.
    Output chunks are normalized and each ends with exactly one trailing newline.

    If the final chunk is less than 75% of max_chars, discard it.
    """
    text = normalize_text(text)
    if not text:
        return []

    if max_chars is None or max_chars <= 0 or len(text) <= max_chars:
        return [text]

    # Work on content without the final newline; add it back per chunk.
    content = text[:-1]
    chunks: List[str] = []
    start = 0
    n = len(content)

    while start < n:
        remaining = n - start
        if remaining <= max_chars:
            chunk = content[start:]
            chunk = normalize_text(chunk)
            if chunk:
                chunks.append(chunk)
            break

        end = start + max_chars

        # Prefer the last whitespace/newline within the allowed window.
        split_at = -1
        for i in range(end, start, -1):
            if content[i - 1].isspace():
                split_at = i
                break

        # If no whitespace exists in the window, hard split.
        if split_at == -1 or split_at <= start:
            split_at = end

        chunk = content[start:split_at]
        chunk = normalize_text(chunk)
        if chunk:
            chunks.append(chunk)

        start = split_at
        # Ensure next chunk starts at a word boundary by skipping leading whitespace.
        while start < n and content[start].isspace():
            start += 1

    if len(chunks) > 1:
        min_final_len = int(max_chars * 0.75)
        final_len = len(chunks[-1].rstrip("\n"))
        if final_len < min_final_len:
            chunks = chunks[:-1]

    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="HF dataset id, e.g., Open-Orca/OpenOrca")
    ap.add_argument("--config", default=None, help="Optional dataset config")
    ap.add_argument("--split", default="train", help="Split, e.g., train or train[:100]")
    ap.add_argument("--out_dir", required=True, help="Output folder")
    ap.add_argument("--max_rows", type=int, default=100, help="How many rows to save")
    ap.add_argument("--start", type=int, default=0, help="Skip this many rows first")
    ap.add_argument("--fields", nargs="+", default=None,
                    help="Fields to save (e.g., --fields question response). If omitted, auto-detect.")
    ap.add_argument("--max_chars_per_chunk", type=int, default=0,
                    help="Maximum characters per output chunk/file. 0 means no chunking.")
    ap.add_argument("--save_manifest", action="store_true", help="Save manifest.csv and manifest.jsonl")
    ap.add_argument("--offline", action="store_true",
                    help="Use local cache only (sets HF_DATASETS_OFFLINE=1 behavior via local_files_only)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset in streaming mode: {args.dataset} config={args.config} split={args.split}")

    # streaming=True avoids loading the full dataset into memory
    load_kwargs = {
        "split": args.split,
        "streaming": True,
    }
    if args.offline:
        load_kwargs["local_files_only"] = True

    if args.config:
        ds = load_dataset(args.dataset, args.config, **load_kwargs)
    else:
        ds = load_dataset(args.dataset, **load_kwargs)

    # Peek first example to detect fields
    it = iter(ds)
    first_example = next(it)
    fields = choose_text_columns(first_example, args.fields)
    print(f"Using fields: {fields}")
    print(f"Available keys (first example): {list(first_example.keys())}")

    manifest_csv = out_dir / "manifest.csv"
    manifest_jsonl = out_dir / "manifest.jsonl"
    csv_f = jsonl_f = None
    csv_writer = None

    if args.save_manifest:
        csv_f = manifest_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow(["stream_index", "chunk_index", "filename", "num_chars", "fields"])
        jsonl_f = manifest_jsonl.open("w", encoding="utf-8")

    # Continue with first_example + remaining iterator
    stream_index = 0
    saved_files = 0
    processed_rows = 0

    def process_example(idx: int, ex: dict):
        nonlocal saved_files, processed_rows
        text = format_record(ex, fields)
        if not text.strip():
            return

        chunks = split_text_at_word_boundaries(text, args.max_chars_per_chunk)
        if not chunks:
            return

        preview = chunks[0].strip().splitlines()[0][:40] if chunks[0].strip() else "sample"
        stem = f"{idx:08d}_{clean_filename(preview)}"

        for chunk_idx, chunk in enumerate(chunks):
            if len(chunks) == 1:
                fname = f"{stem}.target.txt"
            else:
                fname = f"{stem}.part{chunk_idx:04d}.target.txt"

            path = out_dir / fname
            path.write_text(chunk, encoding="utf-8")

            if csv_writer:
                csv_writer.writerow([idx, chunk_idx, fname, len(chunk), ",".join(fields)])
                jsonl_f.write(json.dumps({
                    "stream_index": idx,
                    "chunk_index": chunk_idx,
                    "filename": fname,
                    "num_chars": len(chunk),
                    "fields": fields,
                }, ensure_ascii=False) + "\n")

            saved_files += 1
            if saved_files % 20 == 0:
                print(f"Saved {saved_files} files...")

        processed_rows += 1

    try:
        # first example
        if stream_index >= args.start and processed_rows < args.max_rows:
            process_example(stream_index, first_example)
        stream_index += 1

        # rest
        for ex in it:
            if processed_rows >= args.max_rows:
                break
            if stream_index < args.start:
                stream_index += 1
                continue

            process_example(stream_index, ex)
            stream_index += 1

    finally:
        if csv_f:
            csv_f.close()
        if jsonl_f:
            jsonl_f.close()

    print("\nDone.")
    print(f"Processed rows: {processed_rows}")
    print(f"Saved: {saved_files} text files")
    print(f"Output folder: {out_dir.resolve()}")
    if args.save_manifest:
        print(f"Manifest CSV: {manifest_csv.resolve()}")
        print(f"Manifest JSONL: {manifest_jsonl.resolve()}")


if __name__ == "__main__":
    main()
