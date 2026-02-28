#!/usr/bin/env python3
"""
Run hf_stream_rows_to_txt_ascii.py across a set of predefined Hugging Face datasets.

This is a convenience wrapper around the extractor script. It keeps dataset-specific
presets (dataset id, optional config, split, and fields) in one place, while still
allowing command-line overrides.

Examples:
  python extract_hf_presets.py --out_root ./data --max_rows 100 --max_chars_per_chunk 500
  python extract_hf_presets.py --datasets openorca tinystories --out_root ./data --max_rows 1000
  python extract_hf_presets.py --datasets wiki_lingua --config english --fields article summary
  python extract_hf_presets.py --list
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_EXTRACTOR = SCRIPT_DIR / "hf_stream_rows_to_txt_ascii.py"


DATASET_PRESETS: Dict[str, Dict[str, object]] = {
    "wikidata_desc_small": {
        "dataset": "derenrich/wikidata-en-descriptions-small",
        "config": None,
        "split": "train",
        "fields": None,
        "folder": "wikidata_en_descriptions_small",
        "notes": "Auto-detect string fields.",
    },
    "dialogsum": {
        "dataset": "knkarthick/dialogsum",
        "config": None,
        "split": "train",
        "fields": ["dialogue", "summary"],
        "folder": "dialogsum",
        "notes": "DialogSum exposes dialogue/summary/topic; this preset uses dialogue+summary.",
    },
    "billsum": {
        "dataset": "FiscalNote/billsum",
        "config": None,
        "split": "train",
        "fields": ["title", "text", "summary"],
        "folder": "billsum",
        "notes": "BillSum fields documented as title/text/summary.",
    },    
    "news_qa_sum": {
        "dataset": "glnmario/news-qa-summarization",
        "config": None,
        "split": "train",
        "fields": None,
        "folder": "news_qa_summarization",
        "notes": "Auto-detect string fields because cards can vary by revision.",
    },
    "pubmed_sum": {
        "dataset": "ccdv/pubmed-summarization",
        "config": None,
        "split": "train",
        "fields": ["article", "abstract"],
        "folder": "pubmed_summarization",
        "notes": "PubMed summarization fields documented as article/abstract.",
    },
    "openorca": {
        "dataset": "Open-Orca/OpenOrca",
        "config": None,
        "split": "train",
        "fields": ["system_prompt", "question", "response"],
        "folder": "openorca",
        "notes": "OpenOrca commonly exposes system_prompt/question/response.",
    },
    "wikitext": {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "fields": ["text"],
        "folder": "wikitext_103_raw_v1",
        "notes": "Uses the wikitext-103-raw-v1 config by default.",
    },
    "tinystories": {
        "dataset": "roneneldan/TinyStories",
        "config": None,
        "split": "train",
        "fields": ["text"],
        "folder": "tinystories",
        "notes": "TinyStories commonly exposes a text field.",
    },
}

DEFAULT_DATASET_ORDER: List[str] = [
    "wikidata_desc_small",
    "dialogsum",
    "billsum",    
    "news_qa_sum",
    "pubmed_sum",
    "openorca",
    "wikitext",
    "tinystories",
]


def build_command(
    extractor: Path,
    preset: Dict[str, object],
    out_dir: Path,
    *,
    max_rows: int,
    start: int,
    max_chars_per_chunk: int,
    save_manifest: bool,
    offline: bool,
    split_override: Optional[str],
    config_override: Optional[str],
    fields_override: Optional[List[str]],
) -> List[str]:
    cmd = [
        sys.executable,
        str(extractor),
        "--dataset",
        str(preset["dataset"]),
        "--split",
        split_override if split_override is not None else str(preset["split"]),
        "--out_dir",
        str(out_dir),
        "--max_rows",
        str(max_rows),
        "--start",
        str(start),
    ]

    config_value = config_override if config_override is not None else preset.get("config")
    if config_value:
        cmd.extend(["--config", str(config_value)])

    if max_chars_per_chunk > 0:
        cmd.extend(["--max_chars_per_chunk", str(max_chars_per_chunk)])

    fields_value = fields_override if fields_override is not None else preset.get("fields")
    if fields_value:
        cmd.append("--fields")
        cmd.extend(str(x) for x in fields_value)

    if save_manifest:
        cmd.append("--save_manifest")
    if offline:
        cmd.append("--offline")

    return cmd



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASET_ORDER,
        help="Preset names to run. Use --list to see all names.",
    )
    ap.add_argument("--out_root", required=False, default="./hf_outputs", help="Root output folder")
    ap.add_argument("--extractor", default=str(DEFAULT_EXTRACTOR), help="Path to hf_stream_rows_to_txt_ascii.py")
    ap.add_argument("--max_rows", type=int, default=100, help="Rows to save per dataset")
    ap.add_argument("--start", type=int, default=0, help="Row offset per dataset")
    ap.add_argument("--max_chars_per_chunk", type=int, default=0, help="Pass through to extractor")
    ap.add_argument("--split", default=None, help="Override split for all selected datasets")
    ap.add_argument("--config", default=None, help="Override config for all selected datasets")
    ap.add_argument("--fields", nargs="+", default=None, help="Override fields for all selected datasets")
    ap.add_argument("--save_manifest", action="store_true", help="Save manifest.csv/jsonl for each dataset")
    ap.add_argument("--offline", action="store_true", help="Use only locally cached dataset files")
    ap.add_argument("--dry_run", action="store_true", help="Print commands only")
    ap.add_argument("--continue_on_error", action="store_true", help="Keep running even if one dataset fails")
    ap.add_argument("--list", action="store_true", help="List dataset presets and exit")
    args = ap.parse_args()

    if args.list:
        print("Available dataset presets:\n")
        for name in DEFAULT_DATASET_ORDER:
            p = DATASET_PRESETS[name]
            print(f"- {name}")
            print(f"    dataset: {p['dataset']}")
            print(f"    config:  {p['config']}")
            print(f"    split:   {p['split']}")
            print(f"    fields:  {p['fields']}")
            print(f"    folder:  {p['folder']}")
            print(f"    notes:   {p['notes']}\n")
        return

    extractor = Path(args.extractor).resolve()
    if not extractor.exists():
        raise FileNotFoundError(f"Extractor script not found: {extractor}")

    selected = []
    for name in args.datasets:
        if name not in DATASET_PRESETS:
            raise KeyError(f"Unknown preset '{name}'. Use --list to see valid names.")
        selected.append(name)

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    failures = []

    for name in selected:
        preset = DATASET_PRESETS[name]
        out_dir = out_root / str(preset["folder"])
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = build_command(
            extractor,
            preset,
            out_dir,
            max_rows=args.max_rows,
            start=args.start,
            max_chars_per_chunk=args.max_chars_per_chunk,
            save_manifest=args.save_manifest,
            offline=args.offline,
            split_override=args.split,
            config_override=args.config,
            fields_override=args.fields,
        )

        print(f"\n=== Running preset: {name} ===")
        print("Command:")
        print("  " + shlex.join(cmd))

        if args.dry_run:
            continue

        result = subprocess.run(cmd)
        if result.returncode != 0:
            failures.append(name)
            print(f"[ERROR] Preset failed: {name} (exit code {result.returncode})")
            if not args.continue_on_error:
                raise SystemExit(result.returncode)

    print("\nFinished.")
    print(f"Output root: {out_root}")
    if failures:
        print("Failed presets:", ", ".join(failures))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
