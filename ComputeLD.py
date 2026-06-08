import pandas as pd
import Levenshtein
from abnumber import Chain
from Bio import Align

    
def chopped_prefix_length(full_seq, truncated_seq):
    """
    Calculate the length of the prefix that was chopped from germline to get the truncated sequence.

    Args:
        full_seq (str): The original full sequence, taken from germline.
        truncated_seq (str): The truncated sequence, taken from generated.

    Returns:
        int: The length of the prefix removed.

    Raises:
        ValueError: If the truncated sequence is not found in the full sequence.
    """
    
    start = full_seq.find(truncated_seq)
    
    if start == -1:
        raise ValueError("Truncated sequence not found in full sequence")
    
    return start


def findLDGermV3(sequence):
    """
    Compute the Levenshtein distance (LD) for V and J genes in an antibody sequence.

    Args:
        sequence (str): The antibody amino acid sequence.

    Returns:
        tuple: (summed_ld, v_call, j_call, prefix_distance_v)
               summed_ld is the total LD for V and J, or -10 if no germline found.
    """
    sequence = sequence

    result_v = find_human_gl_v(sequence)
    result_j = find_human_gl_j(sequence)
    ld_v = result_v.aln_v_ld # V gene LD
    ld_j = result_j.aln_j_ld # J gene LD

    v_call = result_v.v_call
    j_call  = result_j.j_call

    prefix_distance_v = result_v.prefix_distance_v

    # Case when no identifiable germline
    if ld_v == None or ld_v == None:
        return -10, "none", "none", 0
    summed_ld = ld_v + ld_j # LD across V and J regions

    return summed_ld, v_call, j_call, prefix_distance_v

def align_truncate(target, query):
    """
    Perform local pairwise alignment between target and query sequences, then truncate to aligned regions.

    Args:
        target (str): The target sequence (e.g., germline gene).
        query (str): The query sequence (e.g., generated antibody sequence).

    Returns:
        tuple: (aligned_target, aligned_query, removed_prefix_length) or (None, None, None) if inputs are None.
    """
    # Check if either input is None
    if target is None or query is None:
        return None, None
    aligner = Align.PairwiseAligner()
    # Modifications to penalize gap generation
    aligner.mode = 'local'
    aligner.open_gap_score = -10  # Higher penalty for opening gaps
    aligner.extend_gap_score = -0.5  # Lower penalty for extending gaps
    alignments = aligner.align(target, query)
    best_alignment = alignments[0]
    tas = best_alignment.aligned[0][0][0] # Target alignment start
    tae = best_alignment.aligned[0][-1][-1] # Target alignment end
    qas = best_alignment.aligned[1][0][0] # query alignment start
    qae = best_alignment.aligned[1][-1][-1] # query alignment end
    aligned_target = target[tas:tae]
    aligned_query = query[qas:qae]

    # find prefix gap length
    removed_prefix_length = chopped_prefix_length(target, aligned_target)

    return aligned_target, aligned_query, removed_prefix_length

def find_human_gl_v(aa_seq):
    """
    Find the best matching human V gene germline for an antibody sequence.

    Args:
        aa_seq (str): The antibody amino acid sequence.

    Returns:
        pd.Series: Series with V gene call, aligned V gene sequence, aligned antibody subsequence,
                   Levenshtein distance for V, and prefix distance from the V germline if available.
                   Values are None if no match is found.
    """

    try:
        chain = Chain(aa_seq, 'imgt')
        vgene = str(chain.find_human_germlines(1)[0][0])
        aln_v, aln_seq_v, prefix_distance_v = align_truncate(vgene, aa_seq)
        aln_v_ld = Levenshtein.distance(aln_seq_v, aln_v)
        return pd.Series({
            'v_call': vgene,
            'aln_v': aln_v,
            'aln_query_v': aln_seq_v,
            'aln_v_ld': aln_v_ld,
            'prefix_distance_v': prefix_distance_v
        })
    except Exception as e:

        return pd.Series({
            'v_call': None,
            'aln_v': None,
            'aln_query_v': None,
            'aln_v_ld': None,
            'prefix_distance_v': None
        })

def find_human_gl_j(aa_seq):
    """
    Find the best matching human J gene germline for an antibody sequence.

    Args:
        aa_seq (str): The antibody amino acid sequence.

    Returns:
        pd.Series: Series with J gene call, aligned J gene sequence, aligned antibody subsequence,
                   Levenshtein distance for J, and prefix distance from the J germline if available.
                   Values are None if no match is found.
    """
    try:
        chain = Chain(aa_seq, 'imgt')
        jgene = str(chain.find_human_germlines(1)[1][0])

        aln_j, aln_seq_j, prefix_distance_j = align_truncate(jgene, aa_seq)
        aln_j_ld = Levenshtein.distance(aln_seq_j, aln_j)
        return pd.Series({
            'j_call': jgene,
            'aln_j': aln_j,
            'aln_query_j': aln_seq_j,
            'aln_j_ld': aln_j_ld
        })
    except Exception as e:

        return pd.Series({
            'j_call': None,
            'aln_j': None,
            'aln_query_j': None,
            'aln_j_ld': None
        })
