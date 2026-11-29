"""
Plot longitudinal Levenshtein distance from germline for CH505 heavy chain
repertoires across timepoints.

Reads OAS CSV.gz files (with JSON metadata header), computes LD between
sequence and germline alignments (V+J), and produces a multi-panel figure:
  1. Overall box-and-whisker by timepoint
  2. By timepoint, split by V-gene family (IGHV1–IGHV6)
"""

import json
import os
import pandas as pd
import numpy as np
import Levenshtein
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


DATA_DIR = os.path.dirname(os.path.abspath(__file__))
COLS_NEEDED = [
    "v_call",
    "v_sequence_alignment_aa",
    "v_germline_alignment_aa",
    "j_sequence_alignment_aa",
    "j_germline_alignment_aa",
]

BOXPLOT_KW = dict(
    patch_artist=True,
    showfliers=True,
    flierprops=dict(marker=".", markersize=2, alpha=0.3),
    medianprops=dict(color="black", linewidth=1.5),
)

FAMILY_COLORS = {
    "IGHV1": "#1b9e77",
    "IGHV2": "#d95f02",
    "IGHV3": "#7570b3",
    "IGHV4": "#e7298a",
    "IGHV5": "#66a61e",
    "IGHV6": "#e6ab02",
    "IGHV7": "#a6761d",
}


def read_oas_csv(filepath):
    """Read an OAS CSV.gz, returning (metadata_dict, sequences_df)."""
    raw_header = ",".join(pd.read_csv(filepath, nrows=0).columns)
    metadata = json.loads(raw_header)
    df = pd.read_csv(filepath, header=1, usecols=COLS_NEEDED)
    return metadata, df


def compute_ld_row(row):
    """Levenshtein distance: V-region + J-region (sequence vs germline)."""
    v_seq, v_gl = row["v_sequence_alignment_aa"], row["v_germline_alignment_aa"]
    j_seq, j_gl = row["j_sequence_alignment_aa"], row["j_germline_alignment_aa"]

    ld_v = Levenshtein.distance(v_seq, v_gl) if isinstance(v_seq, str) and isinstance(v_gl, str) else None
    ld_j = Levenshtein.distance(j_seq, j_gl) if isinstance(j_seq, str) and isinstance(j_gl, str) else None

    if ld_v is not None and ld_j is not None:
        return ld_v + ld_j
    return None


def load_all_data():
    """Load all files, return a DataFrame with columns: week, v_family, ld_sum."""
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv.gz"))
    records = []

    for f in files:
        filepath = os.path.join(DATA_DIR, f)
        metadata, df = read_oas_csv(filepath)
        timepoint = metadata["Longitudinal"]
        week_num = int(timepoint.split("-")[1])

        df["ld_sum"] = df.apply(compute_ld_row, axis=1)
        df = df.dropna(subset=["ld_sum", "v_call"])
        df["week"] = week_num
        df["v_family"] = df["v_call"].str.split("-").str[0].str.split("*").str[0].str.split("/").str[0]

        records.append(df[["week", "v_family", "ld_sum"]])
        print(f"  {f}: {timepoint}, {len(df)} sequences scored")

    result = pd.concat(records, ignore_index=True)
    print(f"\nTotal sequences scored: {len(result)}")
    return result


def _fmt_count(n):
    """Format count: 1232 -> '1.2K', 1_500_000 -> '1.5M', 83 -> '83'."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def annotate_boxes(ax, bp, data):
    """Add n= and median= text to the right of each box."""
    for median_line, vals in zip(bp["medians"], data):
        x_right = median_line.get_xdata()[1]
        median_val = median_line.get_ydata()[0]
        n = len(vals)
        if n == 0:
            continue
        label = f"n={_fmt_count(n)}\nmed={median_val:.1f}"
        ax.text(x_right + 0.1, median_val, label,
                va="center", ha="left", fontsize=5, color="black")


def plot_overall(ax, df, weeks_sorted):
    """Row 1: overall box-and-whisker by timepoint."""
    data = [df.loc[df["week"] == w, "ld_sum"].values for w in weeks_sorted]
    labels = [f"Week {w}" for w in weeks_sorted]

    bp = ax.boxplot(data, tick_labels=labels, **BOXPLOT_KW)
    for patch in bp["boxes"]:
        patch.set_facecolor("#6BAED6")
        patch.set_alpha(0.7)
    annotate_boxes(ax, bp, data)

    ax.set_ylabel("LD from Germline (V+J, AA)")
    ax.set_title("CH505 Heavy Chain — Overall Longitudinal Germline Distance", fontsize=13)
    ax.tick_params(axis="x", rotation=45)


def plot_single_family(ax, df, weeks_sorted, family, color):
    """One row: box-and-whisker for a single V-gene family across timepoints."""
    data = []
    labels = []
    for w in weeks_sorted:
        vals = df.loc[(df["week"] == w) & (df["v_family"] == family), "ld_sum"].values
        data.append(vals if len(vals) > 0 else np.array([]))
        labels.append(f"Week {w}")

    bp = ax.boxplot(data, tick_labels=labels, **BOXPLOT_KW)
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    annotate_boxes(ax, bp, data)

    ax.set_ylabel("LD (V+J, AA)")
    ax.set_title(f"{family}", fontsize=12, loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)


def main():
    df = load_all_data()

    weeks_sorted = sorted(df["week"].unique())
    families_sorted = sorted(df["v_family"].unique())

    n_rows = 1 + len(families_sorted)
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 5 * n_rows))

    plot_overall(axes[0], df, weeks_sorted)
    for i, fam in enumerate(families_sorted):
        plot_single_family(axes[1 + i], df, weeks_sorted, fam, FAMILY_COLORS[fam])

    plt.tight_layout()
    out_path = os.path.join(DATA_DIR, "ch505_longitudinal_ld.png")
    fig.savefig(out_path, dpi=200)
    print(f"\nPlot saved to {out_path}")


if __name__ == "__main__":
    main()
