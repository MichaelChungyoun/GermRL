# Perplexity Scoring

Score protein sequences by perplexity using a progen2-oas or GermRL fine-tuned model.

## Overview

`score_perplexity.py` is a single standalone script. It computes per-sequence perplexity — a measure of how "natural" the model considers a sequence (lower = more natural). No additional files or dependencies beyond the GermRL conda environment are needed.

## Usage

```bash
python score/score_perplexity.py \
    --model_weights <model> \
    --input_csv <input.csv> \
    --output_csv <output.csv> \
    [--sequence_cols col1 col2 ...] \
    [--strip_start_stop] \
    [--device cuda|cpu]
```

## Arguments

| Argument | Required | Description |
|---|---|---|
| `--model_weights` | Yes | HuggingFace model ID or local path to checkpoint (e.g. `hugohrban/progen2-oas`, `lludwig2/GermRL-LD5`, or a local `policy_weights/` directory) |
| `--input_csv` | Yes | Path to input CSV containing protein sequences |
| `--output_csv` | Yes | Path to write the output CSV with appended perplexity columns |
| `--sequence_cols` | No | Column names to score. Defaults to all columns |
| `--strip_start_stop` | No | Strip leading `1` (start) and trailing `2` (stop) tokens before scoring. Use this for GermRL-generated CSVs |
| `--device` | No | `cuda` (default) or `cpu` |

## Examples

### Score with a GermRL fine-tuned model

```bash
python score/score_perplexity.py \
    --model_weights lludwig2/GermRL-LD5 \
    --input_csv outputs/seq.csv \
    --output_csv outputs/seq_scored.csv \
    --strip_start_stop
```

### Score with the base progen2-oas model

```bash
python score/score_perplexity.py \
    --model_weights hugohrban/progen2-oas \
    --input_csv data/sequences.csv \
    --output_csv data/sequences_scored.csv \
    --sequence_cols HeavySequence
```

### Score with a local checkpoint

```bash
python score/score_perplexity.py \
    --model_weights outputs/training_run/policy_weights \
    --input_csv data/sequences.csv \
    --output_csv data/sequences_scored.csv \
    --sequence_cols HeavySequence LightSequence
```

## Input format

The input CSV can be in either format:

**Standard format** — columns contain raw amino acid sequences:
```
HeavySequence,LightSequence
GGSLRLSCAASGFTFS...,DIQMTQSPSSLSA...
```

**GermRL-generated format** — columns are temperatures, sequences include start/stop tokens (use `--strip_start_stop`):
```
temp_1.0,temp_0.8
1GGSLRLSCAASGFTFS...2,1DIQMTQSPSSLSA...2
```

## Output format

The output CSV contains all original columns plus a `_perplexity` column for each scored column:

```
HeavySequence,HeavySequence_perplexity
GGSLRLSCAASGFTFS...,3.42
```
