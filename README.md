# Hugging Face Text Extraction Repo

This repo extracts text rows from Hugging Face datasets in **streaming mode** and saves them as normalized `.target.txt` files.

It includes:

- `hf_stream_rows_to_txt_ascii.py` — the main extractor
- `extract_hf_presets.py` — a wrapper that runs the extractor on a list of dataset presets

The extractor is designed for text-only pipelines where you want:

- ASCII / English-only output
- one file per row, or multiple files per row when chunking is enabled
- clean newlines and spacing
- consistent `.target.txt` filenames
- optional per-dataset manifests

---

## What the main extractor does

`hf_stream_rows_to_txt_ascii.py`:

- loads a dataset with `streaming=True`
- reads examples one by one instead of loading the whole dataset into memory
- picks one or more string fields from each example
- combines them into a normalized text record
- removes non-ASCII characters
- normalizes whitespace and newlines
- optionally splits long records into chunks with a maximum character count
- ensures each new chunk starts at a word boundary
- discards the **final** chunk if it is smaller than **75%** of `--max_chars_per_chunk`
- writes output as `*.target.txt`

### Output naming

If a row becomes a single file:

- `00000042_some_preview.target.txt`

If a row becomes multiple chunks:

- `00000042_some_preview.part0000.target.txt`
- `00000042_some_preview.part0001.target.txt`
- ...

---

## Requirements

Install Python packages:

```bash
pip install datasets
```

If you want better Hugging Face authentication/cache behavior, you may also want:

```bash
pip install huggingface_hub
```

Python 3.9+ is recommended.

---

## Files

### 1) `hf_stream_rows_to_txt_ascii.py`

Main row-by-row extractor.

### 2) `extract_hf_presets.py`

Convenience runner for these dataset presets:

- `wikidata_desc_small` → `derenrich/wikidata-en-descriptions-small`
- `dialogsum` → `knkarthick/dialogsum`
- `billsum` → `FiscalNote/billsum`
- `wiki_lingua` → `esdurmus/wiki_lingua`
- `news_qa_sum` → `glnmario/news-qa-summarization`
- `pubmed_sum` → `ccdv/pubmed-summarization`
- `openorca` → `Open-Orca/OpenOrca`
- `wikitext` → `Salesforce/wikitext`
- `tinystories` → `roneneldan/TinyStories`

---

## How text cleaning works

For each saved record:

1. CRLF / CR is converted to LF
2. non-ASCII characters are removed
3. repeated spaces/tabs are collapsed
4. spaces around line breaks are removed
5. repeated blank lines are collapsed
6. leading/trailing whitespace is trimmed
7. exactly **one final newline** is added

That means each saved file ends with exactly one `\n`.

---

## How chunking works

Use:

```bash
--max_chars_per_chunk N
```

When enabled:

- the script splits text into chunks of at most `N` characters
- it prefers splitting at whitespace
- the next chunk begins after whitespace, so it starts at a word boundary
- if the **last** chunk is less than `0.75 * N`, it is discarded

### Example

If:

```bash
--max_chars_per_chunk 500
```

Then:

- chunks are at most 500 characters long
- the final chunk must be at least 375 characters
- otherwise that final chunk is dropped

---

## Main extractor usage

Basic example:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./openorca_sample \
  --max_rows 100
```

With explicit fields:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./openorca_sample \
  --max_rows 100 \
  --fields system_prompt question response
```

With chunking:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./openorca_sample \
  --max_rows 100 \
  --max_chars_per_chunk 500
```

With manifests:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./openorca_sample \
  --max_rows 100 \
  --max_chars_per_chunk 500 \
  --save_manifest
```

Offline / cached-only mode:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./openorca_sample \
  --max_rows 100 \
  --offline
```

### Main extractor arguments

- `--dataset` — Hugging Face dataset id
- `--config` — optional dataset config name
- `--split` — dataset split, default `train`
- `--out_dir` — output directory
- `--max_rows` — how many rows to save
- `--start` — number of rows to skip first
- `--fields` — explicit fields to extract
- `--max_chars_per_chunk` — max characters per output chunk; `0` means disabled
- `--save_manifest` — write `manifest.csv` and `manifest.jsonl`
- `--offline` — use local cache only

---

## Wrapper script usage

The wrapper runs multiple datasets using built-in presets.

### List preset names

```bash
python extract_hf_presets.py --list
```

### Run all presets

```bash
python extract_hf_presets.py \
  --out_root ./hf_outputs \
  --max_rows 100 \
  --max_chars_per_chunk 500 \
  --save_manifest
```

### Run only selected datasets

```bash
python extract_hf_presets.py \
  --datasets openorca tinystories wikitext \
  --out_root ./hf_outputs \
  --max_rows 1000 \
  --max_chars_per_chunk 500
```

### Dry run

This prints the commands without executing them:

```bash
python extract_hf_presets.py \
  --datasets openorca pubmed_sum \
  --out_root ./hf_outputs \
  --max_rows 100 \
  --dry_run
```

### Continue if one dataset fails

```bash
python extract_hf_presets.py \
  --out_root ./hf_outputs \
  --max_rows 100 \
  --continue_on_error
```

### Override config/split/fields for all selected datasets

```bash
python extract_hf_presets.py \
  --datasets wiki_lingua \
  --out_root ./hf_outputs \
  --max_rows 100 \
  --config english \
  --split train \
  --fields article summary
```

### Wrapper arguments

- `--datasets` — preset names to run
- `--out_root` — root output directory
- `--extractor` — path to the main extractor script
- `--max_rows` — rows per dataset
- `--start` — row offset per dataset
- `--max_chars_per_chunk` — pass through to extractor
- `--split` — override split for all selected presets
- `--config` — override config for all selected presets
- `--fields` — override fields for all selected presets
- `--save_manifest` — save manifests in each dataset folder
- `--offline` — cached-only mode
- `--dry_run` — print commands only
- `--continue_on_error` — keep running after a failed preset
- `--list` — list available presets

---

## Included dataset presets

These presets are configured from Hugging Face dataset cards and common field layouts:

- `wikidata_desc_small`
  - dataset: `derenrich/wikidata-en-descriptions-small`
  - split: `train`
  - fields: auto-detect

- `dialogsum`
  - dataset: `knkarthick/dialogsum`
  - split: `train`
  - fields: `dialogue summary`

- `billsum`
  - dataset: `FiscalNote/billsum`
  - split: `train`
  - fields: `title text summary`

- `wiki_lingua`
  - dataset: `esdurmus/wiki_lingua`
  - config: `english`
  - split: `train`
  - fields: `article summary`

- `news_qa_sum`
  - dataset: `glnmario/news-qa-summarization`
  - split: `train`
  - fields: auto-detect

- `pubmed_sum`
  - dataset: `ccdv/pubmed-summarization`
  - split: `train`
  - fields: `article abstract`

- `openorca`
  - dataset: `Open-Orca/OpenOrca`
  - split: `train`
  - fields: `system_prompt question response`

- `wikitext`
  - dataset: `Salesforce/wikitext`
  - config: `wikitext-103-raw-v1`
  - split: `train`
  - fields: `text`

- `tinystories`
  - dataset: `roneneldan/TinyStories`
  - split: `train`
  - fields: `text`

If a preset fails because the dataset schema changed, use the main extractor with `--fields`, or run the wrapper with overrides.

---

## Example repo layout

After running:

```bash
python extract_hf_presets.py \
  --out_root ./hf_outputs \
  --max_rows 10 \
  --max_chars_per_chunk 500 \
  --save_manifest
```

You may get:

```text
hf_outputs/
├── billsum/
│   ├── 00000000_An_Act_to_Amend....target.txt
│   ├── manifest.csv
│   └── manifest.jsonl
├── dialogsum/
├── openorca/
├── pubmed_summarization/
├── tinystories/
├── wiki_lingua_english/
├── wikidata_en_descriptions_small/
└── wikitext_103_raw_v1/
```

---

## Notes and caveats

### 1) Streaming mode

The main extractor uses Hugging Face streaming mode, which is useful for large datasets because it avoids downloading/loading the entire dataset into RAM at once.

### 2) `max_rows` counts input rows, not output chunks

If one row splits into 4 chunk files, that still counts as **1 processed row**.

### 3) Some datasets need configs

Examples:

- `Salesforce/wikitext` commonly uses configs like `wikitext-103-raw-v1`
- `esdurmus/wiki_lingua` may need a language config such as `english`

### 4) Auto-detect mode

If you do not provide `--fields`, the extractor tries to:

1. prefer common text fields like `text`, `content`, `document`, `body`
2. then prefer instruction/chat fields like `system_prompt`, `question`, `response`
3. finally fall back to all string fields

### 5) Non-ASCII filtering

This repo removes non-ASCII characters. That is intentional for ASCII-only downstream pipelines, but it may delete useful punctuation or non-English content.

---

## Quick start

If you just want to run everything:

```bash
python extract_hf_presets.py \
  --out_root ./hf_outputs \
  --max_rows 100 \
  --max_chars_per_chunk 500 \
  --save_manifest
```

If you only want OpenOrca:

```bash
python hf_stream_rows_to_txt_ascii.py \
  --dataset Open-Orca/OpenOrca \
  --split train \
  --out_dir ./hf_outputs/openorca \
  --max_rows 100 \
  --max_chars_per_chunk 500 \
  --fields system_prompt question response \
  --save_manifest
```

---

## References

The preset defaults are based on Hugging Face dataset pages and dataset cards for:

- `knkarthick/dialogsum` (dialogue, summary, topic) citeturn118496search1
- `FiscalNote/billsum` (title, text, summary) citeturn118496search2turn118496search18
- `ccdv/pubmed-summarization` (article, abstract) citeturn192329search1
- `Open-Orca/OpenOrca` (OpenOrca dataset summary) citeturn192329search2turn192329search17
- `Salesforce/wikitext` (dataset and config family) citeturn192329search3turn192329search13turn192329search18
- `glnmario/news-qa-summarization` (news QA + summarization dataset) citeturn192329search0turn192329search5
- `roneneldan/TinyStories` (TinyStories dataset) citeturn192329search4turn192329search9
- `derenrich/wikidata-en-descriptions-small` (dataset listing) citeturn118496search0turn118496search16
