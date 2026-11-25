import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


PROGEN2_OAS_HF_ID = "hugohrban/progen2-oas"

# Amino acid token range in the progen2 vocabulary
AA_FIRST_TOKEN = 5
AA_LAST_TOKEN = 29


# -------------------------
# Utilities
# -------------------------

def set_env():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# -------------------------
# Model loading
# -------------------------

def load_model(device):
    """Load the base progen2-oas model and tokenizer from HuggingFace."""
    tokenizer = AutoTokenizer.from_pretrained(
        PROGEN2_OAS_HF_ID, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        PROGEN2_OAS_HF_ID, trust_remote_code=True
    )
    if device == "cuda" and torch.cuda.is_available():
        model = model.half()
    model.to(device)
    model.eval()
    return model, tokenizer


# -------------------------
# Perplexity scoring
# -------------------------

def compute_perplexity(sequence, model, tokenizer, device):
    """
    Compute perplexity for a single protein sequence.

    Methodology (identical to the progen2-oas benchmark scorer):
      1. Tokenize the amino acid sequence.
      2. Forward pass to get logits.
      3. Causal LM shift: logits[i] predicts token[i+1].
      4. Restrict logits to amino acid token range [5, 29].
      5. Cross-entropy loss (mean over positions).
      6. Perplexity = exp(loss).
    """
    with torch.no_grad():
        input_ids = tokenizer(
            sequence, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(device)

        outputs = model(input_ids)
        logits = outputs.logits[0]   # (seq_len, vocab_size)
        target = input_ids[0]        # (seq_len,)

        # Shift for causal LM
        logits = logits[:-1, :]
        target = target[1:]

        # Restrict to amino acid tokens only
        logits = logits[:, AA_FIRST_TOKEN:(AA_LAST_TOKEN + 1)]
        target = target - AA_FIRST_TOKEN

        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target.view(-1),
        )
        return torch.exp(loss).item()


def safe_score(sequence, model, tokenizer, device):
    """Score a sequence, returning NaN on empty/invalid input."""
    if pd.isna(sequence) or str(sequence).strip() == "":
        return np.nan
    try:
        return compute_perplexity(str(sequence), model, tokenizer, device)
    except Exception:
        return np.nan


# -------------------------
# CSV scoring pipeline
# -------------------------

def score_csv(input_csv, output_csv, model, tokenizer, device, sequence_cols):
    df = pd.read_csv(input_csv)

    if sequence_cols is None:
        sequence_cols = list(df.columns)

    for col in sequence_cols:
        if col not in df.columns:
            print(f"Warning: column '{col}' not found in {input_csv}, skipping.")
            continue

        print(f"Scoring column: {col}")
        scores = []
        seqs = df[col].tolist()
        for i, seq in enumerate(seqs):
            score = safe_score(seq, model, tokenizer, device)
            scores.append(score)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(seqs)} scored")

        df[f"{col}_progen2_oas_perplexity"] = scores

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")


# -------------------------
# CLI
# -------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Score protein sequences by perplexity using the base progen2-oas model."
    )
    parser.add_argument(
        "--input_csv", type=str, required=True,
        help="Path to input CSV containing protein sequences."
    )
    parser.add_argument(
        "--output_csv", type=str, required=True,
        help="Path to output CSV with perplexity scores appended."
    )
    parser.add_argument(
        "--sequence_cols", type=str, nargs="+", default=None,
        help="Column names containing sequences to score. "
             "Defaults to all columns in the CSV."
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device for inference (default: cuda)."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    set_env()
    set_seed(42)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"

    print(f"Loading progen2-oas model from HuggingFace ({PROGEN2_OAS_HF_ID}) ...")
    model, tokenizer = load_model(device)
    print("Model loaded.")

    score_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        model=model,
        tokenizer=tokenizer,
        device=device,
        sequence_cols=args.sequence_cols,
    )


if __name__ == "__main__":
    main()
