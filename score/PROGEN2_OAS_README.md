# ProGen2-OAS Perplexity Scoring

Score protein sequences by perplexity using the base [ProGen2-OAS](https://huggingface.co/hugohrban/progen2-oas) model (764M parameters, trained on the Observed Antibody Space).

## Model Weights

**No manual download required.** The weights are hosted on HuggingFace at [`hugohrban/progen2-oas`](https://huggingface.co/hugohrban/progen2-oas) and are automatically downloaded on first run (~1.5 GB). They are cached locally by HuggingFace at `~/.cache/huggingface/hub/` so subsequent runs are instant.

The original ProGen2 models are from [Salesforce Research](https://github.com/salesforce/progen). The HuggingFace upload is a community conversion of the OAS (Observed Antibody Space) variant.

## Dependencies

Uses the GermRL conda environment (`environment.yaml`). The only packages needed are `torch`, `transformers`, `pandas`, and `numpy` — all already included.

## Usage

```bash
python score/score_progen2_oas.py \
    --input_csv <input.csv> \
    --output_csv <output.csv> \
    [--sequence_cols col1 col2 ...] \
    [--device cuda|cpu]
```

## Arguments

| Argument | Required | Description |
|---|---|---|
| `--input_csv` | Yes | Path to input CSV containing protein sequences |
| `--output_csv` | Yes | Path to write the output CSV with perplexity scores appended |
| `--sequence_cols` | No | Column names to score. Defaults to all columns |
| `--device` | No | `cuda` (default) or `cpu` |

## Examples

### Score specific columns

```bash
python score/score_progen2_oas.py \
    --input_csv data/sequences.csv \
    --output_csv data/sequences_scored.csv \
    --sequence_cols HeavySequence LightSequence
```

### Score all columns in a CSV

```bash
python score/score_progen2_oas.py \
    --input_csv data/sequences.csv \
    --output_csv data/sequences_scored.csv
```

### Run on CPU (no GPU required, just slower)

```bash
python score/score_progen2_oas.py \
    --input_csv data/sequences.csv \
    --output_csv data/sequences_scored.csv \
    --sequence_cols HeavySequence \
    --device cpu
```

## Input Format

CSV with columns containing raw amino acid sequences:

```
HeavySequence,LightSequence
GGSLRLSCAASGFTFSSYGMHWVRQAPGK...,DIQMTQSPSSLSASVGDR...
```

## Output Format

The original CSV with a `_progen2_oas_perplexity` column appended for each scored column:

```
HeavySequence,HeavySequence_progen2_oas_perplexity
GGSLRLSCAASGFTFSSYGMHWVRQAPGK...,3.42
```

Lower perplexity = the model considers the sequence more natural/plausible.

## How It Works

Perplexity is computed identically to the progen2-oas benchmark scorer:

1. Tokenize the amino acid sequence
2. Forward pass through the model to get next-token logits
3. Causal LM shift (logits at position *i* predict token *i+1*)
4. Restrict logits to the 25 amino acid tokens (vocabulary positions 5–29)
5. Compute mean cross-entropy loss across all positions
6. Perplexity = exp(loss)
