import argparse
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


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

def load_model(model_path, device):
    """Load a progen2-oas (or GermRL fine-tuned) model and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(
        "hugohrban/progen2-oas", trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True
    )
    if device == "cuda" and torch.cuda.is_available():
        model = model.half()
    model.to(device)
    model.eval()
    return model, tokenizer


# -------------------------
# Perplexity scoring
# -------------------------

# Amino acid token range in the progen2 vocabulary
AA_FIRST_TOKEN = 5
AA_LAST_TOKEN = 29


def compute_perplexity(sequence, model, tokenizer, device):
    """
    Compute perplexity for a single protein sequence.

    Uses the same methodology as the progen2-oas benchmark scorer:
    causal LM shift, restrict logits to amino acid token range [5, 29],
    compute cross-entropy, and exponentiate.
    """
    with torch.no_grad():
        input_ids = tokenizer(
            sequence, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(device)

        outputs = model(input_ids)
        logits = outputs.logits[0]   # (seq_len, vocab_size)
        target = input_ids[0]        # (seq_len,)

        # Shift for causal LM: logits[i] predicts token[i+1]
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

def clean_sequence(seq, strip_start_stop):
    """Optionally strip progen2 start ('1') and stop ('2') tokens."""
    if pd.isna(seq):
        return seq
    seq = str(seq)
    if strip_start_stop and len(seq) >= 2 and seq[0] == "1" and seq[-1] == "2":
        seq = seq[1:-1]
    return seq


def score_csv(input_csv, output_csv, model, tokenizer, device,
              sequence_cols, strip_start_stop):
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
            cleaned = clean_sequence(seq, strip_start_stop)
            score = safe_score(cleaned, model, tokenizer, device)
            scores.append(score)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(seqs)} scored")

        df[f"{col}_perplexity"] = scores

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")


# -------------------------
# CLI
# -------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Score protein sequences by perplexity using a progen2-oas / GermRL model."
    )
    parser.add_argument(
        "--model_weights", type=str, required=True,
        help="HuggingFace model ID or local path to model weights "
             "(e.g. 'hugohrban/progen2-oas', 'lludwig2/GermRL-LD5', or a local checkpoint directory)."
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
        "--strip_start_stop", action="store_true",
        help="Strip leading '1' (start) and trailing '2' (stop) tokens from sequences "
             "before scoring (use for GermRL-generated CSVs)."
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

    print(f"Loading model from {args.model_weights} ...")
    model, tokenizer = load_model(args.model_weights, device)
    print("Model loaded.")

    score_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        model=model,
        tokenizer=tokenizer,
        device=device,
        sequence_cols=args.sequence_cols,
        strip_start_stop=args.strip_start_stop,
    )


if __name__ == "__main__":
    main()
