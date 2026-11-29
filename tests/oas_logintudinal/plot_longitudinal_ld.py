"""
Plot longitudinal Levenshtein distance from germline for CH505 heavy chain
repertoires across timepoints.

Reads OAS CSV.gz files (with JSON metadata header), computes LD between
sequence and germline alignments (V+J), and produces a box-and-whisker plot.
"""

import json
import os
import pandas as pd
import Levenshtein
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


DATA_DIR = os.path.dirname(os.path.abspath(__file__))
COLS_NEEDED = [
    "v_sequence_alignment_aa",
    "v_germline_alignment_aa",
    "j_sequence_alignment_aa",
    "j_germline_alignment_aa",
]


def read_oas_csv(filepath):
    """Read an OAS CSV.gz, returning (metadata_dict, sequences_df)."""
    raw_header = ",".join(pd.read_csv(filepath, nrows=0).columns)
    metadata = json.loads(raw_header)
    df = pd.read_csv(filepath, header=1, usecols=COLS_NEEDED)
    return metadata, df


def compute_ld(row):
    """Levenshtein distance: V-region + J-region (sequence vs germline)."""
    v_seq = row["v_sequence_alignment_aa"]
    v_gl = row["v_germline_alignment_aa"]
    j_seq = row["j_sequence_alignment_aa"]
    j_gl = row["j_germline_alignment_aa"]

    ld_v = Levenshtein.distance(v_seq, v_gl) if isinstance(v_seq, str) and isinstance(v_gl, str) else None
    ld_j = Levenshtein.distance(j_seq, j_gl) if isinstance(j_seq, str) and isinstance(j_gl, str) else None

    if ld_v is not None and ld_j is not None:
        return ld_v + ld_j
    return None


def main():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv.gz"))

    records = []  # list of (timepoint_week_int, ld_sum)

    for f in files:
        filepath = os.path.join(DATA_DIR, f)
        metadata, df = read_oas_csv(filepath)
        timepoint = metadata["Longitudinal"]  # e.g. "Week-6"
        week_num = int(timepoint.split("-")[1])

        ld_values = df.apply(compute_ld, axis=1)
        for ld in ld_values.dropna():
            records.append({"week": week_num, "ld_sum": ld})

        print(f"  {f}: {timepoint}, {len(ld_values.dropna())}/{len(df)} sequences scored")

    result_df = pd.DataFrame(records)
    print(f"\nTotal sequences scored: {len(result_df)}")

    # Sort timepoints chronologically
    weeks_sorted = sorted(result_df["week"].unique())
    labels = [f"Week {w}" for w in weeks_sorted]

    # Prepare data for boxplot: list of arrays, one per timepoint
    data_by_week = [result_df.loc[result_df["week"] == w, "ld_sum"].values for w in weeks_sorted]

    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    bp = ax.boxplot(
        data_by_week,
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
        medianprops=dict(color="black", linewidth=1.5),
    )

    for patch in bp["boxes"]:
        patch.set_facecolor("#6BAED6")
        patch.set_alpha(0.7)

    ax.set_xlabel("Timepoint", fontsize=12)
    ax.set_ylabel("Levenshtein Distance from Germline (V+J, AA)", fontsize=12)
    ax.set_title("CH505 Heavy Chain — Longitudinal Germline Distance", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    out_path = os.path.join(DATA_DIR, "ch505_longitudinal_ld.png")
    fig.savefig(out_path, dpi=200)
    print(f"\nPlot saved to {out_path}")


if __name__ == "__main__":
    main()
